# Creates the desktop shortcuts for the Music-M live package.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File mkshortcut.ps1 -Here <package dir>
param(
    [Parameter(Mandatory = $true)][string]$Here
)

$ErrorActionPreference = 'Stop'
$repo = 'https://github.com/superalp1985/Music-M.rs'
$desktop = [Environment]::GetFolderPath('Desktop')
$shell = New-Object -ComObject WScript.Shell

$lnk = $shell.CreateShortcut((Join-Path $desktop 'Music-M Live.lnk'))
$lnk.TargetPath = Join-Path $Here 'start_all.bat'
$lnk.WorkingDirectory = $Here
$lnk.IconLocation = (Join-Path $Here 'music-m.exe') + ',0'
$lnk.Description = 'Music-M real-time accompaniment'
$lnk.Save()

$url = Join-Path $desktop 'Music-M GitHub.url'
Set-Content -Path $url -Value '[InternetShortcut]' -Encoding Ascii
Add-Content -Path $url -Value ('URL=' + $repo) -Encoding Ascii

Write-Output ('Created: ' + (Join-Path $desktop 'Music-M Live.lnk'))
Write-Output ('Created: ' + $url)
Write-Output ('Repository: ' + $repo)
