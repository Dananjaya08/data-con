@echo off
setlocal
cd /d "%~dp0"
set "USERPROFILE=%~dp0.local-profile"
set "APPDATA=%USERPROFILE%\AppData\Roaming"
set "LOCALAPPDATA=%USERPROFILE%\AppData\Local"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
if not exist "%USERPROFILE%" mkdir "%USERPROFILE%"
if not exist ".venv\Scripts\python.exe" (
  where py >nul 2>nul
  if not errorlevel 1 (
    py -3 -m venv --system-site-packages .venv
  ) else (
    python -m venv --system-site-packages .venv
  )
  if errorlevel 1 goto :error
)
if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  echo [general]>"%USERPROFILE%\.streamlit\credentials.toml"
  echo email = "">>"%USERPROFILE%\.streamlit\credentials.toml"
)
".venv\Scripts\python.exe" -c "import streamlit" >nul 2>nul
if errorlevel 1 (
  echo Installing Data Con requirements. This runs only during first setup...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto :error
)
echo Keep this window open while using the app.
for /f %%P in ('".venv\Scripts\python.exe" choose_port.py') do set "PORT=%%P"
if not defined PORT (
  echo Could not find an available localhost port.
  goto :error
)
echo Opening http://127.0.0.1:%PORT%
".venv\Scripts\python.exe" -m streamlit run app.py --server.address=127.0.0.1 --server.port=%PORT% --server.headless=false
set "RESULT=%ERRORLEVEL%"
echo.
if not "%RESULT%"=="0" echo Data Con stopped with error code %RESULT%. Read the messages above.
pause
exit /b %RESULT%
:error
echo.
echo Could not set up Data Con. Check that Python 3.11+ is installed and internet is available for first-time setup.
pause
exit /b 1
