@echo off
rem Chase the Cloud shortcuts (works from any folder once a copy of the shim is on PATH):
rem   ctc demo     start the Gradio demo (opens the browser)
rem   ctc paper    rebuild the paper PDF  -> results\paper\chase_the_cloud_paper.pdf
rem   ctc ieee     IEEE Transactions LaTeX version -> results\paper\ieee + Overleaf zip
rem   ctc test     run the test suite
rem Install the shim:  scripts\install_ctc.cmd   (writes ctc.cmd into %USERPROFILE%\.local\bin)
setlocal
for %%I in ("%~dp0..") do set "REPO=%%~fI"
set "PY=%REPO%\.venv\python.exe"
set "PYTHONPATH=%REPO%\src"
set "PYTHONIOENCODING=utf-8"
pushd "%REPO%"
if /i "%~1"=="demo"  ( "%PY%" -W ignore scripts\demo.py %2 %3 %4 %5 %6 %7 %8 %9 & goto :end )
if /i "%~1"=="paper" ( "%PY%" scripts\build_paper.py %2 %3 %4 %5 %6 %7 %8 %9 & goto :end )
if /i "%~1"=="ieee"  ( "%PY%" scripts\build_ieee.py %2 %3 %4 %5 %6 %7 %8 %9 & goto :end )
if /i "%~1"=="test"  ( "%PY%" -m pytest -q %2 %3 %4 %5 %6 %7 %8 %9 & goto :end )
echo Chase the Cloud
echo   ctc demo     start the demo in your browser
echo   ctc paper    rebuild the paper PDF
echo   ctc ieee     build the IEEE Transactions version (LaTeX + Overleaf zip)
echo   ctc test     run the tests
:end
popd
endlocal
