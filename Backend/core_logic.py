import pandas as pd
import xarray as xr
import httpx
import io
import re
from dotenv import load_dotenv
# --- Update AI-related imports for Google Gemini ---
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI # Import Google Gemini model
# --- New imports for local file system access ---
import os
import numpy as np

# --- Helper function for robustly opening NetCDF files ---
def open_argo_file(file_path):
    """
    Tries to open an ARGO NetCDF file using different engines.
    This handles variations in the NetCDF format.
    """
    ds = None
    
    # Try netcdf4 engine first (most commonly available)
    try:
        ds = xr.open_dataset(file_path, engine="netcdf4")
        return ds
    except Exception as e1:
        # If netcdf4 fails, try h5netcdf (if available)
        try:
            ds = xr.open_dataset(file_path, engine="h5netcdf")
            return ds
        except Exception as e2:
            # If both fail, try without specifying engine (auto-detect)
            try:
                ds = xr.open_dataset(file_path)
                return ds
            except Exception as e3:
                # All methods failed
                error_msg = str(e3)
                if 'h5py' in error_msg or 'backend not available' in error_msg:
                    print(f"Warning: Could not open {os.path.basename(file_path)} - h5py backend not available. Install h5py and h5netcdf, or use netcdf4.")
                else:
                    print(f"Warning: Could not open file {os.path.basename(file_path)}. Error: {e3}")
                return None

# --- Data Loading (to be called once at startup) ---
async def load_argo_index():
    """
    Scans a local 'data' directory for .nc files and builds an in-memory
    index of the available ARGO float data.
    This should be run once when the application starts.
    """
    print("Scanning for local ARGO .nc files...")
    data_dir = "data"
    metadata_list = []

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"The '{data_dir}' directory was not found. Please create it and add your .nc files.")

    # Walk through the data directory and find all NetCDF files
    for root, _, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.nc'):
                file_path = os.path.join(root, file)
                
                ds = open_argo_file(file_path)
                
                if ds:
                    with ds:
                        # Extract metadata from the local file
                        lat = ds.LATITUDE.values[0]
                        lon = ds.LONGITUDE.values[0]
                        
                        # Handle cases where JULD might be a datetime object already
                        juld_val = ds.JULD.values[0]
                        if np.issubdtype(ds.JULD.dtype, np.datetime64):
                             date = pd.to_datetime(juld_val)
                        else: # Otherwise, it's a Julian day relative to 1950
                             date = pd.to_datetime(juld_val, origin='1950-01-01', unit='D')
                        
                        wmo_id = str(ds.PLATFORM_NUMBER.values.astype(str)[0].strip())
                        
                        metadata_list.append({
                            "file": file, # Store just the filename
                            "date": date,
                            "latitude": lat,
                            "longitude": lon,
                            "ocean": ds.attrs.get('ocean', 'UNKNOWN'),
                            "wmo_id": wmo_id,
                            "date_update": date,
                        })

    if not metadata_list:
        raise ValueError("No valid ARGO .nc files found or processed in the 'data' directory. Check the files in the 'data' folder.")

    df = pd.DataFrame.from_records(metadata_list)
    print(f"✅ Local data index created successfully with {len(df)} entries.")
    return df


# --- Pydantic model for structured LLM output ---
class ArgoQueryResponse(BaseModel):
    """Defines the structured JSON output for the AI model."""
    text_response: str = Field(description="A user-friendly text summary of the findings.")
    wmo_ids: list[str] = Field(description="A list of relevant ARGO float WMO IDs based on the user's query.")
    variables: list[str] = Field(description="A list of variables to plot (e.g., 'TEMP', 'PSAL').")
    visualization_type: str = Field(description="The type of visualization requested. Must be one of: 'plot_profile', 'plot_map', 'bar', 'pie', or 'text_only'.")


def clean_profile_data(pressure_raw, values_raw):
    """
    Removes non-compliant JSON values (NaN, infinity) from profile data.
    """
    # Flatten the arrays in case they are multidimensional
    pressure = np.array(pressure_raw, dtype=float).flatten()
    values = np.array(values_raw, dtype=float).flatten()
    
    # Create a mask for valid, finite numbers in both arrays
    valid_mask = np.isfinite(values) & np.isfinite(pressure)
    
    # Apply the mask to both pressure and values
    pressure_clean = pressure[valid_mask].tolist()
    values_clean = values[valid_mask].tolist()
    
    return pressure_clean, values_clean

# --- AI-Powered Query Processing with Google Gemini ---
async def process_query_realtime(query: str, argo_df: pd.DataFrame):
    """
    Processes a user query using Google Gemini AI to understand natural language
    and extract structured information for visualization or textual response.
    """
    load_dotenv()
    
    # 1. Initialize the Google Gemini model and the JSON output parser
    # Read API key securely from environment (set GOOGLE_API_KEY in a local .env file)
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    if not GOOGLE_API_KEY:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Please create a .env file with "
            "GOOGLE_API_KEY=your_actual_key (do NOT commit this file)."
        )
    llm = ChatGoogleGenerativeAI(
        model="gemini-3-flash-preview",
        temperature=0,
        google_api_key=GOOGLE_API_KEY,
    )
    parser = JsonOutputParser(pydantic_object=ArgoQueryResponse)
    
    # 2. Create a more detailed prompt template to guide the AI
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert oceanographic data assistant. Your task is to analyze a user's query and a provided data sample to extract key information. You must respond ONLY with a valid JSON object based on the format instructions provided.\n{format_instructions}"),
        ("human", """Analyze the user query below to determine the user's intent based on the sample data context.
- **ALWAYS CREATE VISUALIZATIONS**: Your primary goal is to generate visualizations. Always prefer visual responses over text-only responses.
- If the user explicitly asks for a 'map', 'locations', or 'positions', set 'visualization_type' to 'plot_map' and include ALL available float IDs in 'wmo_ids' if no specific IDs are mentioned.
- If the user asks to 'plot', 'graph', 'chart', or 'show a graph' of a variable (like temperature or salinity), set 'visualization_type' to 'plot_profile'. If they ask for a 'bar chart', use 'bar'. If they ask for a 'pie chart', use 'pie'.
- For questions about specific floats (e.g., 'what is the temperature?', 'tell me the salinity', 'temperature for 13857'), set 'visualization_type' to 'plot_profile' to show the data visually, NOT 'text_only'.
- For general questions (e.g., 'how many floats are there?'), set 'visualization_type' to 'plot_map' and include ALL available float IDs in 'wmo_ids' to show all floats on a map.
- For simple greetings (e.g., 'hi', 'hello'), set 'visualization_type' to 'plot_map' and include ALL available float IDs in 'wmo_ids' to show a map of all floats.

- **Data Extraction is Key**:
- If the query contains a specific float ID (e.g., a number like '13857' or '1901345'), extract that ID and place it in the 'wmo_ids' list. This is the most important rule.
- If the query mentions 'temperature', 'temp', or 'heat', include 'TEMP' in the 'variables' list.
- If the query mentions 'salinity' or 'salt', include 'PSAL' in the 'variables' list.

- **Response Generation**:
- For 'text_only' requests that include a variable and a float ID, formulate a response like: "Here is the data for float 13857:". The program will add the specific values.
- If you cannot find the requested float ID in the data context, the text_response should state that, for example: "I couldn't find a float with the ID 12345 in the available data."

User Query: '{query}'

Sample of available data:
{data_context}

Now, provide the structured JSON response.""")
    ])
    
    # 3. Create the processing chain
    chain = prompt | llm | parser
    
    if argo_df.empty:
        return {
            "text_response": "No Argo float data is currently available in the system. Please add .nc files to the 'data' directory and restart.",
            "map_data": {}, "profile_data": {}, "visualization_type": "text_only"
        }
    
    # 4. Invoke the chain with the query and data context
    data_context = argo_df.to_string()
    try:
        response_json = await chain.ainvoke({
            "query": query, "data_context": data_context, "format_instructions": parser.get_format_instructions()
        })
    except Exception as e:
        print(f"Error invoking LLM chain: {e}")
        return { "text_response": "Sorry, I had trouble understanding that. Could you please rephrase?", "map_data": {}, "profile_data": {}, "visualization_type": "text_only" }

    
    # 5. Fetch data based on the AI's structured response
    wmo_ids_to_fetch = response_json.get('wmo_ids', [])
    variables_to_plot = response_json.get('variables', [])
    viz_type = response_json.get('visualization_type', 'plot_map')  # Default to map instead of text_only

    map_data = {'lat': [], 'lon': [], 'wmo_ids': []}
    profile_data = {}
    data_dir = "data"
    
    additional_text = ""
    
    # If no specific floats requested and visualization is map-related, include ALL floats
    if (not wmo_ids_to_fetch or len(wmo_ids_to_fetch) == 0) and (viz_type == 'plot_map' or viz_type == 'text_only'):
        # Include all unique float IDs for map visualization
        wmo_ids_to_fetch = argo_df['wmo_id'].unique().tolist()
        if viz_type == 'text_only':
            viz_type = 'plot_map'  # Convert text_only to map if we're showing all floats

    # Use set to avoid processing same float multiple times
    processed_floats = set()
    
    for wmo_id in wmo_ids_to_fetch:
        try:
            wmo_id_str = str(wmo_id)
            
            # Skip if already processed
            if wmo_id_str in processed_floats:
                continue
            processed_floats.add(wmo_id_str)
            
            # Find the specific entry for the float
            matching_rows = argo_df[argo_df['wmo_id'] == wmo_id_str]
            if matching_rows.empty:
                print(f"Warning: WMO ID {wmo_id_str} requested by AI not in index. Skipping.")
                continue
            
            latest_entry = matching_rows.sort_values('date_update', ascending=False).iloc[0]
            file_name = latest_entry['file']
            
            # Always populate map data for map visualizations
            if viz_type == 'plot_map':
                map_data['lat'].append(latest_entry['latitude'])
                map_data['lon'].append(latest_entry['longitude'])
                map_data['wmo_ids'].append(wmo_id_str)
            # Also populate map data for profile visualizations so map is always available
            elif viz_type == 'plot_profile' and len(map_data['wmo_ids']) == 0:
                map_data['lat'].append(latest_entry['latitude'])
                map_data['lon'].append(latest_entry['longitude'])
                map_data['wmo_ids'].append(wmo_id_str)

            # Always extract comprehensive data for analysis, regardless of variables_to_plot
            profile_path = os.path.join(data_dir, file_name)
            ds = open_argo_file(profile_path)
            
            if ds:
                with ds:
                    float_analysis = {}
                    pressure_base = None
                    
                    # Always extract pressure/depth data
                    if 'PRES' in ds:
                        pressure_base, _ = clean_profile_data(ds['PRES'].values, ds['PRES'].values)
                    
                    # Handle Temperature
                    if 'TEMP' in ds:
                        pressure, temp = clean_profile_data(ds['PRES'].values, ds['TEMP'].values)
                        if temp is not None and len(temp) > 0:
                            float_analysis['temp'] = {
                                'pressure': pressure,
                                'values': temp,
                                'mean': float(np.mean(temp)),
                                'min': float(np.min(temp)),
                                'max': float(np.max(temp)),
                                'std': float(np.std(temp))
                            }
                            if viz_type == 'text_only':
                                additional_text += f"\n- Temperature: {float_analysis['temp']['mean']:.2f}°C (range: {float_analysis['temp']['min']:.2f} - {float_analysis['temp']['max']:.2f}°C)"
                    
                    # Handle Salinity
                    if 'PSAL' in ds:
                        pressure, sal = clean_profile_data(ds['PRES'].values, ds['PSAL'].values)
                        if sal is not None and len(sal) > 0:
                            float_analysis['sal'] = {
                                'pressure': pressure,
                                'values': sal,
                                'mean': float(np.mean(sal)),
                                'min': float(np.min(sal)),
                                'max': float(np.max(sal)),
                                'std': float(np.std(sal))
                            }
                            if viz_type == 'text_only':
                                additional_text += f"\n- Salinity: {float_analysis['sal']['mean']:.2f} PSU (range: {float_analysis['sal']['min']:.2f} - {float_analysis['sal']['max']:.2f} PSU)"
                    
                    # Handle Dissolved Oxygen (DOXY) - Marine Biology Indicator
                    if 'DOXY' in ds:
                        pressure, doxy = clean_profile_data(ds['PRES'].values, ds['DOXY'].values)
                        if doxy is not None and len(doxy) > 0:
                            float_analysis['doxy'] = {
                                'pressure': pressure,
                                'values': doxy,
                                'mean': float(np.mean(doxy)),
                                'min': float(np.min(doxy)),
                                'max': float(np.max(doxy))
                            }
                    
                    # Handle Chlorophyll (CHLA) - Marine Biology Indicator
                    if 'CHLA' in ds:
                        pressure, chla = clean_profile_data(ds['PRES'].values, ds['CHLA'].values)
                        if chla is not None and len(chla) > 0:
                            float_analysis['chla'] = {
                                'pressure': pressure,
                                'values': chla,
                                'mean': float(np.mean(chla)),
                                'max': float(np.max(chla))
                            }
                    
                    # Handle Nitrate (NITRATE) - Chemical Parameter
                    if 'NITRATE' in ds:
                        pressure, nitrate = clean_profile_data(ds['PRES'].values, ds['NITRATE'].values)
                        if nitrate is not None and len(nitrate) > 0:
                            float_analysis['nitrate'] = {
                                'pressure': pressure,
                                'values': nitrate,
                                'mean': float(np.mean(nitrate)),
                                'max': float(np.max(nitrate))
                            }
                    
                    # Handle pH (PH_IN_SITU_TOTAL or similar)
                    ph_vars = [v for v in ds.data_vars if 'PH' in v.upper() or 'PH_IN_SITU' in v.upper()]
                    if ph_vars:
                        ph_var = ph_vars[0]
                        pressure, ph = clean_profile_data(ds['PRES'].values, ds[ph_var].values)
                        if ph is not None and len(ph) > 0:
                            float_analysis['ph'] = {
                                'pressure': pressure,
                                'values': ph,
                                'mean': float(np.mean(ph)),
                                'min': float(np.min(ph)),
                                'max': float(np.max(ph))
                            }
                    
                    # Calculate anomalies if we have temperature and salinity
                    if 'temp' in float_analysis and 'sal' in float_analysis:
                        # Temperature anomaly (deviation from mean)
                        temp_mean = float_analysis['temp']['mean']
                        temp_anomaly = [t - temp_mean for t in float_analysis['temp']['values']]
                        float_analysis['temp_anomaly'] = {
                            'pressure': float_analysis['temp']['pressure'],
                            'values': temp_anomaly,
                            'max_positive': float(max(temp_anomaly)),
                            'max_negative': float(min(temp_anomaly))
                        }
                        
                        # Salinity anomaly
                        sal_mean = float_analysis['sal']['mean']
                        sal_anomaly = [s - sal_mean for s in float_analysis['sal']['values']]
                        float_analysis['sal_anomaly'] = {
                            'pressure': float_analysis['sal']['pressure'],
                            'values': sal_anomaly,
                            'max_positive': float(max(sal_anomaly)),
                            'max_negative': float(min(sal_anomaly))
                        }
                    
                    # Store comprehensive analysis
                    if float_analysis:
                        profile_data[wmo_id_str] = float_analysis
        except Exception as e:
            print(f"Could not fetch or process profile for {wmo_id}: {e}")

    final_text_response = (response_json.get('text_response') or "") + additional_text

    # Ensure map_data always has data - if empty, populate with all floats
    if len(map_data['wmo_ids']) == 0 and not argo_df.empty:
        # Fallback: include all floats on the map
        for _, row in argo_df.iterrows():
            map_data['lat'].append(row['latitude'])
            map_data['lon'].append(row['longitude'])
            map_data['wmo_ids'].append(str(row['wmo_id']))
        if viz_type == 'text_only':
            viz_type = 'plot_map'

    data_files_loaded = len([f for f in os.listdir(data_dir) if f.endswith(".nc")])
    fleet_status = {
        "total_floats": argo_df['wmo_id'].nunique(),  # unique floats = active floats
        "files_loaded": data_files_loaded
    }

            
    # 6. Return the final structured response for the frontend
    return {
        "text_response": final_text_response,
        "map_data": map_data,
        "profile_data": profile_data,
        "visualization_type": viz_type,
        "fleet_status": fleet_status
    }

