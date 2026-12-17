@echo off
cd /d "%~dp0"
start "CareerGPT server" cmd /k "call venv\Scripts\activate.bat && python server.py"
start "CareerGPT web UI" cmd /k "cd frontend && npm install && npm run dev"
timeout /t 20 >nul
start http://localhost:5173
