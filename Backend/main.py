from fastapi import FastAPI, Request
from pydantic import BaseModel
from core_logic import process_query_realtime, load_argo_index, open_argo_file, clean_profile_data
from fastapi.middleware.cors import CORSMiddleware
import os
import numpy as np


app = FastAPI()

# --- CORS Middleware Configuration ---
origins = ["*"]  # For development, allow all origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"], 
    allow_headers=["*"],
)

# --- Application Startup Event ---
@app.on_event("startup")
async def startup_event():
    """
    On startup, load the ARGO index data into the app's state.
    """
    app.state.argo_df = await load_argo_index()


class QueryRequest(BaseModel):
    query: str

@app.get("/initial-data")
async def get_initial_data(request: Request):
    """
    Returns initial data including map of all floats and analysis for a sample of floats.
    """
    argo_df = request.app.state.argo_df
    
    # Get map data for all floats
    map_data = {
        'lat': argo_df['latitude'].tolist(),
        'lon': argo_df['longitude'].tolist(),
        'wmo_ids': argo_df['wmo_id'].astype(str).tolist()
    }
    
    # Get analysis data for first 5 floats (to avoid too much data on initial load)
    profile_data = {}
    data_dir = "data"
    from core_logic import open_argo_file, clean_profile_data
    
    sample_floats = argo_df.head(5)  # Get first 5 floats for initial display
    
    for _, row in sample_floats.iterrows():
        wmo_id_str = str(row['wmo_id'])
        file_name = row['file']
        profile_path = os.path.join(data_dir, file_name)
        ds = open_argo_file(profile_path)
        
        if ds:
            with ds:
                float_analysis = {}
                
                # Extract all available data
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
                
                # Calculate anomalies
                if 'temp' in float_analysis and 'sal' in float_analysis:
                    temp_mean = float_analysis['temp']['mean']
                    temp_anomaly = [t - temp_mean for t in float_analysis['temp']['values']]
                    float_analysis['temp_anomaly'] = {
                        'pressure': float_analysis['temp']['pressure'],
                        'values': temp_anomaly,
                        'max_positive': float(max(temp_anomaly)),
                        'max_negative': float(min(temp_anomaly))
                    }
                    
                    sal_mean = float_analysis['sal']['mean']
                    sal_anomaly = [s - sal_mean for s in float_analysis['sal']['values']]
                    float_analysis['sal_anomaly'] = {
                        'pressure': float_analysis['sal']['pressure'],
                        'values': sal_anomaly,
                        'max_positive': float(max(sal_anomaly)),
                        'max_negative': float(min(sal_anomaly))
                    }
                
                if float_analysis:
                    profile_data[wmo_id_str] = float_analysis
    
    return {
        "map_data": map_data,
        "profile_data": profile_data,
        "visualization_type": "plot_map",
        "fleet_status": {
            "total_floats": argo_df['wmo_id'].nunique(),
            "files_loaded": len([f for f in os.listdir(data_dir) if f.endswith(".nc")])
        }
    }

from fastapi.staticfiles import StaticFiles

@app.post("/query")
async def handle_query(request: Request, query_request: QueryRequest):
    """
    Handles the natural language query from the frontend.
    It now uses the cached dataframe from the application state.
    """
    # Access the cached dataframe from the app state
    argo_df = request.app.state.argo_df
    
    # Pass both the user's query and the dataframe to the processing function
    response_data = await process_query_realtime(query_request.query, argo_df)
    return response_data

# Mount the static files at the root
# Ensure this is after all other routes so it doesn't override them
# Resolve the path to the Frontend directory relative to this file
import os
frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Frontend"))
app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")

