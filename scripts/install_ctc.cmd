@echo off
rem Puts a `ctc` command on PATH: a one-line shim in %USERPROFILE%\.local\bin that calls scripts\ctc.cmd.
setlocal
for %%I in ("%~dp0..") do set "REPO=%%~fI"
set "BIN=%USERPROFILE%\.local\bin"
if not exist "%BIN%" mkdir "%BIN%"
> "%BIN%\ctc.cmd" echo @call "%REPO%\scripts\ctc.cmd" %%*
echo Installed %BIN%\ctc.cmd
echo %PATH% | find /i "%BIN%" >nul || echo NOTE: add %BIN% to your PATH, then open a new terminal.
endlocal
