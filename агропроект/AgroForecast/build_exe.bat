@echo off
rem Build AgroForecast.exe with PyInstaller (run from AgroForecast folder)
pyinstaller --noconfirm --clean --onefile --windowed --name AgroForecast ^
  --add-data "..\data\yield_df.csv;data" app.py
echo.
echo Result: dist\AgroForecast.exe
pause
