@echo off
setlocal enabledelayedexpansion
set "BASALT_ROOT=%~dp0..\.."
for %%I in ("%BASALT_ROOT%") do set "BASALT_ROOT=%%~fI"

if not defined VS_ROOT (
    for /f "usebackq tokens=*" %%P in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2^>nul`) do set "VS_ROOT=%%P"
)
if not defined VS_ROOT (
    for /f "usebackq tokens=*" %%P in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -prerelease -products * -property installationPath 2^>nul`) do set "VS_ROOT=%%P"
)
if not exist "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" (
    echo [ERROR] Could not locate vcvars64.bat. Set VS_ROOT to your Visual Studio installation path and retry.
    exit /b 1
)

call "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=%VS_ROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VS_ROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"

set "CLEAN_HDR=0"
set "TARGETS="
for %%A in (%*) do (
    if /i "%%A"=="clean-hdr" (
        set "CLEAN_HDR=1"
    ) else (
        set "TARGETS=!TARGETS! %%A"
    )
)
if "%TARGETS%"=="" set "TARGETS=ptq1_0_parity basalt"

if "%CLEAN_HDR%"=="1" (
    echo [build] Cleaning Bonsai/dense .obj files to work around localized MSVC+Ninja header tracking...
    del /q /s "%BASALT_ROOT%\build\CMakeFiles\kernels.dir\src\kernels\cuda\ptq1_0.cu.obj" 2>nul
    del /q /s "%BASALT_ROOT%\build\CMakeFiles\kernels.dir\src\kernels\cuda\gqa_attn.cu.obj" 2>nul
    del /q /s "%BASALT_ROOT%\build\CMakeFiles\kernels.dir\src\kernels\cuda\dense_ops.cu.obj" 2>nul
    del /q /s "%BASALT_ROOT%\build\CMakeFiles\dense.dir\src\dense\*.obj" 2>nul
    del /q /s "%BASALT_ROOT%\build\CMakeFiles\models.dir\src\models\qwen35\*.obj" 2>nul
)

echo [build] Building targets: %TARGETS%
cmake --build "%BASALT_ROOT%\build" --target %TARGETS% -j
exit /b %ERRORLEVEL%
