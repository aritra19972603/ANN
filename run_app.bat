@echo off
REM Run the churn app with the project environment (tfenv), whatever terminal you use.
cd /d "%~dp0"
"%~dp0tfenv\Scripts\python.exe" -m streamlit run app.py %*
