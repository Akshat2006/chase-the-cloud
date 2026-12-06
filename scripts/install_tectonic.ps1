# Installs Tectonic (a self-contained LaTeX compiler, https://tectonic-typesetting.github.io) into
# %USERPROFILE%\.local\bin so that `ctc ieee` can build the IEEE PDF locally. Run it yourself:
#   powershell -ExecutionPolicy Bypass -File scripts\install_tectonic.ps1
$ErrorActionPreference = "Stop"
$rel = Invoke-RestMethod https://api.github.com/repos/tectonic-typesetting/tectonic/releases/latest
$asset = $rel.assets | Where-Object name -like '*x86_64-pc-windows-msvc.zip' | Select-Object -First 1
Write-Host "Downloading Tectonic $($rel.tag_name) ($([math]::Round($asset.size / 1MB, 1)) MB) from GitHub..."
$tmp = Join-Path $env:TEMP "tectonic_install"
New-Item -ItemType Directory -Force $tmp | Out-Null
Invoke-WebRequest $asset.browser_download_url -OutFile "$tmp\tectonic.zip"
Expand-Archive "$tmp\tectonic.zip" -DestinationPath "$tmp\x" -Force
$bin = Join-Path $env:USERPROFILE ".local\bin"
New-Item -ItemType Directory -Force $bin | Out-Null
Copy-Item "$tmp\x\tectonic.exe" "$bin\tectonic.exe" -Force
& "$bin\tectonic.exe" --version
Write-Host "Installed $bin\tectonic.exe. Now run: ctc ieee"
