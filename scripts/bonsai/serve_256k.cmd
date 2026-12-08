@echo off
setlocal
set "BASALT_ROOT=%~dp0..\.."
for %%I in ("%BASALT_ROOT%") do set "BASALT_ROOT=%%~fI"
"%BASALT_ROOT%\bin\basalt.exe" serve --config "%BASALT_ROOT%\configs\bonsai\256k_agent.json" %*
