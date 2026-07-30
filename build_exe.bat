@echo off
REM Image2DXFDWG uygulamasini tek bir .exe olarak paketler.

echo === Bagimliliklar kuruluyor ===
python -m pip install -r requirements-dev.txt
if errorlevel 1 goto :error

echo.
echo === EXE olusturuluyor (birkac dakika surebilir) ===
python -m PyInstaller --noconfirm --clean ^
    --workpath "build-release" ^
    --distpath "dist-release" ^
    Image2DXFDWG.spec
if errorlevel 1 goto :error

echo.
echo === TAMAM ===
echo Olusan dosya: dist-release\Image2DXFDWG.exe
pause
exit /b 0

:error
echo.
echo HATA: islem basarisiz oldu. Yukaridaki mesaji kontrol edin.
pause
exit /b 1
