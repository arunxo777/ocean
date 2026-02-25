@echo off
echo Starting Backend...
cd Backend
start cmd /k "uvicorn main:app --reload --host 0.0.0.0"
echo Backend started! Waiting for it to initialize...
timeout /t 3 /nobreak >nul

cd ..
echo Starting Frontend...
:: Get the local network IP address to display to the user
echo.
echo ===================================================
echo     To access FloatChat from other devices on your WiFi:
for /f "delims=" %%i in ('python -c "import socket; print(socket.gethostbyname(socket.gethostname()))"') do set LOCAL_IP=%%i
echo     http://%LOCAL_IP%:8000/Index.html
echo ===================================================
echo.

echo Starting Frontend...
:: Start index.html via the local web server instead of file system
start "" "http://localhost:8000/Index.html"

echo Frontend started!
exit
