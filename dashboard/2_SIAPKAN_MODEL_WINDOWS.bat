@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Jalankan 1_INSTALL_WINDOWS.bat terlebih dahulu.
 pause
 exit /b 1
)
.venv\Scripts\python.exe prepare_assets.py --root "E:\TA"
if errorlevel 1 (
 echo.
 echo Export model GAGAL. Lihat nama file yang belum ada di atas.
 pause
 exit /b 1
)
echo Export model BERHASIL.
pause
