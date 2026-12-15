@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONHOME="
set "PYTHONPATH="
set "QT_PLUGIN_PATH="
set "QT_QPA_PLATFORM_PLUGIN_PATH="
set "QT_API=pyside6"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "MPLBACKEND=QtAgg"
if "%~1"=="" (
    start "" "Aplicativo\Python\pythonw.exe" -B -m pcgui "%CD%\Bancos\AlCoCrFeMnMoNbNiTaTiVWZr_thermo_v0.13.0z30.tdb"
) else (
    start "" "Aplicativo\Python\pythonw.exe" -B -m pcgui "%~f1"
)
popd
