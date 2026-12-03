@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
title Encuestas del Laboratorio de Física - UNTREF
color 0B

REM Cambia este número (1-4) para modificar la opción al presionar Enter.
REM 1 = HTML local, 2 = HTML web, 3 = Python local, 4 = Python web.
set "OPCION_PREDETERMINADA=1"

set "URL_HTML_LOCAL=http://localhost:8000/"
set "URL_HTML_WEB=https://snapt.io/encuestalabofisicaweb"
set "URL_PYTHON_LOCAL=http://localhost:8501/"
set "URL_PYTHON_WEB=https://snapt.io/encuestaslabofisica"
set "ENV_NAME=JIP_env"
set "SCRIPT_PATH=%~dp0Dashboard_encuestas.py"
set "DOCS_PATH=%~dp0docs"

:MENU
cls
echo.
echo  ==============================================================
echo       ENCUESTAS DEL LABORATORIO DE FÍSICA - UNTREF
echo  ==============================================================
echo.
echo  VERSION HTML / JAVASCRIPT
echo    [1] LOCAL   %URL_HTML_LOCAL%
echo    [2] WEB     %URL_HTML_WEB%
echo.
echo  VERSION PYTHON / STREAMLIT
echo    [3] LOCAL   %URL_PYTHON_LOCAL%
echo    [4] WEB     %URL_PYTHON_WEB%
echo.
echo  Enter ejecuta la opción predeterminada: %OPCION_PREDETERMINADA%
echo  Para cambiarla, editá OPCION_PREDETERMINADA al inicio de este .bat.
echo.
echo  Autor: Juan Ignacio Peralta
echo  Generado con asistencia de ChatGPT - 3 de diciembre de 2026
echo  ==============================================================
echo.
set "OPCION="
set /p "OPCION=Elegí una opción [Enter=%OPCION_PREDETERMINADA%]: "
if not defined OPCION set "OPCION=%OPCION_PREDETERMINADA%"

if "%OPCION%"=="1" goto HTML_LOCAL
if "%OPCION%"=="2" goto HTML_WEB
if "%OPCION%"=="3" goto PYTHON_LOCAL
if "%OPCION%"=="4" goto PYTHON_WEB

echo.
echo Opción no valida. Escribe un número del 1 al 4.
timeout /t 2 /nobreak >nul
goto MENU

:HTML_LOCAL
cls
echo Iniciando la versión HTML local...
echo.
python --version >nul 2>&1
if errorlevel 1 (
    call :ACTIVAR_CONDA
    if errorlevel 1 goto ERROR_PYTHON
)
start "Servidor HTML local - cerrar esta ventana para detenerlo" cmd /k python -m http.server 8000 --directory "%DOCS_PATH%"
timeout /t 2 /nobreak >nul
start "" "%URL_HTML_LOCAL%"
echo Abrí %URL_HTML_LOCAL%
echo Dejá abierta la ventana del servidor mientras usas el tablero.
echo Cerrá esa ventana para detenerlo.
echo.
pause
goto MENU

:HTML_WEB
start "" "%URL_HTML_WEB%"
goto MENU

:PYTHON_LOCAL
cls
echo Iniciando Streamlit en %URL_PYTHON_LOCAL%...
call :ACTIVAR_CONDA
if errorlevel 1 goto ERROR_CONDA
pushd "%~dp0"
streamlit run "%SCRIPT_PATH%"
popd
echo.
echo Streamlit se detuvo.
pause
goto MENU

:PYTHON_WEB
start "" "%URL_PYTHON_WEB%"
goto MENU

:ERROR_PYTHON
echo No encontré Python ni Conda para iniciar el servidor HTML local.
pause
goto MENU

:ERROR_CONDA
echo No encontré Conda o no pude activar el entorno %ENV_NAME%.
pause
goto MENU

:ACTIVAR_CONDA
set "ACTIVATE_BAT="
for /f "delims=" %%C in ('where conda 2^>nul') do (
    set "CONDA_DIR=%%~dpC"
    if exist "!CONDA_DIR!activate.bat" (
        set "ACTIVATE_BAT=!CONDA_DIR!activate.bat"
        goto CONDA_ENCONTRADO
    )
)
if exist "%USERPROFILE%\Anaconda3\Scripts\activate.bat" set "ACTIVATE_BAT=%USERPROFILE%\Anaconda3\Scripts\activate.bat"
if exist "%USERPROFILE%\Miniconda3\Scripts\activate.bat" set "ACTIVATE_BAT=%USERPROFILE%\Miniconda3\Scripts\activate.bat"
if exist "C:\ProgramData\Anaconda3\Scripts\activate.bat" set "ACTIVATE_BAT=C:\ProgramData\Anaconda3\Scripts\activate.bat"
if exist "C:\ProgramData\Miniconda3\Scripts\activate.bat" set "ACTIVATE_BAT=C:\ProgramData\Miniconda3\Scripts\activate.bat"
if not defined ACTIVATE_BAT exit /b 1

:CONDA_ENCONTRADO
call "%ACTIVATE_BAT%" %ENV_NAME%
if errorlevel 1 exit /b 1
exit /b 0
