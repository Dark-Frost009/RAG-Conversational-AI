@echo off
REM Double-click this file to open the chat app with a FREE model that runs on your own computer.
REM Needs the Ollama app (https://ollama.com). The first run downloads the model (about 2 GB).
cd /d "%~dp0"
set USE_TF=0
set LLM_PROVIDER=ollama
if "%OLLAMA_MODEL%"=="" set OLLAMA_MODEL=llama3.2
where ollama >nul 2>nul
if errorlevel 1 if not exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" (
    echo Ollama is not installed. Get it from https://ollama.com/download, then run this again.
    pause
    exit /b 1
)
if exist "%LOCALAPPDATA%\Programs\Ollama" set "PATH=%LOCALAPPDATA%\Programs\Ollama;%PATH%"
echo Making sure the %OLLAMA_MODEL% model is downloaded (only slow the first time)...
ollama pull %OLLAMA_MODEL%
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" call "%USERPROFILE%\anaconda3\Scripts\activate.bat"
echo Checking that everything is installed (the first time can take a few minutes)...
python -m pip install -q -r requirements.txt
echo Starting the app. Your browser will open. Close this window to stop it.
python -m streamlit run app.py
pause
