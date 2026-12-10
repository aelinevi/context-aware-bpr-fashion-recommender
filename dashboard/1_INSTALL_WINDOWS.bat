@echo off
cd /d "%~dp0"
py -3 -m venv .venv
if errorlevel 1 (
 echo ERROR: Python tidak ditemukan. Install Python 3.10+ dan aktifkan PATH.
 pause
 exit /b 1
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
 echo Gagal install library.
 pause
 exit /b 1
)
echo INSTALL SELESAI
pause
