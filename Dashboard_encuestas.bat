@echo off
chcp 65001 >nul
setlocal EnableExtensions EnableDelayedExpansion
title Encuestas del Laboratorio de Fisica - UNTREF
color 0B

REM Cambia este numero (1-4) para modificar la opcion al presionar Enter.
REM 1 = HTML local, 2 = HTML web, 3 = Python local, 4 = Python web.
set "OPCION_PREDETERMINADA=1"

REM Puertos iniciales (cambian solos si estan ocupados o al abrir otra instancia)
set "PUERTO_HTML_BASE=8000"
set "PUERTO_PYTHON_BASE=8501"

set "URL_HTML_WEB=https://snapt.io/encuestalabofisicaweb"
set "URL_PYTHON_WEB=https://snapt.io/encuestaslabofisica"
set "ENV_NAME=JIP_env"
set "SCRIPT_PATH=%~dp0Dashboard_encuestas.py"
set "DOCS_PATH=%~dp0docs"
set "CONDA_ACTIVO=0"

:MENU
call :BUSCAR_PUERTO_LIBRE %PUERTO_HTML_BASE% PUERTO_HTML_DISP
call :BUSCAR_PUERTO_LIBRE %PUERTO_PYTHON_BASE% PUERTO_PYTHON_DISP

cls
echo.
echo  ================================================================
echo       🔬 ENCUESTAS DEL LABORATORIO DE FÍSICA - UNTREF 📊
echo  ================================================================
echo.
echo  🌐 VERSIÓN HTML / JAVASCRIPT
echo    [1] 💻 LOCAL   http://localhost:%PUERTO_HTML_DISP%/
echo    [2] ☁️  WEB     %URL_HTML_WEB%
echo.
echo  🐍 VERSIÓN PYTHON / STREAMLIT
echo    [3] 💻 LOCAL   http://localhost:%PUERTO_PYTHON_DISP%/
echo    [4] ☁️  WEB     %URL_PYTHON_WEB%
echo.
echo    [0] 🚪 SALIR
echo.
echo  ⚡ Enter ejecuta la opción predeterminada: [%OPCION_PREDETERMINADA%]
echo  ✏️  Para cambiarla, editá OPCION_PREDETERMINADA al inicio del .bat.
echo.
echo  👤 Autor: Juan Ignacio Peralta
echo  🤖 Generado con asistencia de IA - 3 de diciembre de 2026
echo  ================================================================
echo.
set "OPCION="
set /p "OPCION=👉 Elegí una opción [Enter=%OPCION_PREDETERMINADA%]: "
if not defined OPCION set "OPCION=%OPCION_PREDETERMINADA%"

if "%OPCION%"=="1" goto HTML_LOCAL
if "%OPCION%"=="2" goto HTML_WEB
if "%OPCION%"=="3" goto PYTHON_LOCAL
if "%OPCION%"=="4" goto PYTHON_WEB
if "%OPCION%"=="0" goto SALIR

echo.
echo ❌ Opción no válida. Escribí un número del 0 al 4.
timeout /t 2 /nobreak >nul
goto MENU

:HTML_LOCAL
cls
echo 🚀 Iniciando nueva instancia HTML local...
echo.
python --version >nul 2>&1
if errorlevel 1 (
    call :ACTIVAR_CONDA
    if errorlevel 1 goto ERROR_PYTHON
)
call :BUSCAR_PUERTO_LIBRE %PUERTO_HTML_BASE% PUERTO_ACTUAL
set "URL_ACTUAL=http://localhost:%PUERTO_ACTUAL%/"
set /a PUERTO_HTML_BASE=PUERTO_ACTUAL+1

start "Servidor HTML - Puerto %PUERTO_ACTUAL%" cmd /k python -m http.server %PUERTO_ACTUAL% --directory "%DOCS_PATH%"
timeout /t 2 /nobreak >nul
start "" "%URL_ACTUAL%"

echo ✅ Instancia iniciada en %URL_ACTUAL%
echo 📌 Dejá abierta la ventana del servidor mientras usás el tablero.
echo 🛑 Cerrá esa ventana para detener esta instancia.
echo.
pause
goto MENU

:HTML_WEB
echo 🌐 Abriendo versión HTML web...
start "" "%URL_HTML_WEB%"
goto MENU

:PYTHON_LOCAL
cls
echo 🐍 Iniciando nueva instancia de Streamlit...
echo.
call :ACTIVAR_CONDA
if errorlevel 1 goto ERROR_CONDA

call :BUSCAR_PUERTO_LIBRE %PUERTO_PYTHON_BASE% PUERTO_ACTUAL
set "URL_ACTUAL=http://localhost:%PUERTO_ACTUAL%/"
set /a PUERTO_PYTHON_BASE=PUERTO_ACTUAL+1

pushd "%~dp0"
start "Servidor Streamlit - Puerto %PUERTO_ACTUAL%" cmd /k streamlit run "%SCRIPT_PATH%" --server.port %PUERTO_ACTUAL%
popd

echo ✅ Nueva instancia de Streamlit lanzada en %URL_ACTUAL%
echo 🌐 El navegador se abrirá automáticamente en unos segundos.
echo 📌 Dejá abierta la ventana del servidor mientras usás el tablero.
echo 🛑 Cerrá esa ventana para detener esta instancia.
echo.
pause
goto MENU

:PYTHON_WEB
echo ☁️  Abriendo versión Python / Streamlit web...
start "" "%URL_PYTHON_WEB%"
goto MENU

:ERROR_PYTHON
echo.
echo ❌ No encontré Python ni Conda para iniciar el servidor HTML local.
pause
goto MENU

:ERROR_CONDA
echo.
echo ❌ No encontré Conda o no pude activar el entorno %ENV_NAME%.
pause
goto MENU

:SALIR
echo.
echo 👋 Hasta luego.
timeout /t 1 /nobreak >nul
exit /b 0

REM ====================================================================
REM SUBRUTINA: Busca el primer puerto TCP libre a partir del indicado
REM ====================================================================
:BUSCAR_PUERTO_LIBRE
set "P_TEMP=%~1"
:LOOP_PUERTO
netstat -ano -p TCP 2>nul | findstr /C:":%P_TEMP% " >nul
if not errorlevel 1 (
    set /a P_TEMP+=1
    goto LOOP_PUERTO
)
set "%~2=%P_TEMP%"
exit /b 0

REM ====================================================================
REM SUBRUTINA: Busca y activa el entorno de Conda una sola vez
REM ====================================================================
:ACTIVAR_CONDA
if "%CONDA_ACTIVO%"=="1" exit /b 0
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
set "CONDA_ACTIVO=1"
exit /b 0