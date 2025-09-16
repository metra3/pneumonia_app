@echo off
setlocal
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python pneumonia_detect_app.py
pause
