@echo off
REM Double-click this file to open the chat app in your web browser.
cd /d "%~dp0"
set USE_TF=0
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" call "%USERPROFILE%\anaconda3\Scripts\activate.bat"
echo Checking that everything is installed (the first time can take a few minutes)...
python -m pip install -q -r requirements.txt
echo Starting the app. Your browser will open. Close this window to stop it.
python -m streamlit run app.py
pause
