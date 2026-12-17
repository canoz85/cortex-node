# From this folder, use a Windows x64 Python with pip.
param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$dir = Join-Path $PSScriptRoot '.runtime'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$url = 'https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.15.2/python-3.15.2-wasi_sdk-33.zip'
$sha = 'b8a63559c56760bbdc310dedb74fd69d10bcbafae26b705bea0ad353ad256888'
if (!(Test-Path "$dir/python.zip")) {
    curl.exe --fail --location --show-error --silent --remove-on-error $url -o "$dir/python.zip"
    if ($LASTEXITCODE) { throw 'Download failed' }
}
if ((Get-FileHash "$dir/python.zip" -Algorithm SHA256).Hash -ne $sha) { throw 'Archive checksum mismatch' }
& $Python -m zipfile -e "$dir/python.zip" "$dir/guest"
if ($LASTEXITCODE) { throw 'Extraction failed' }
if (!(Test-Path "$dir/host/wasmtime-51.0.0.dist-info")) {
    & $Python -m pip install --disable-pip-version-check --only-binary=:all: --target "$dir/host" wasmtime==51.0.0
    if ($LASTEXITCODE) { throw 'Windows wheel installation failed' }
}
