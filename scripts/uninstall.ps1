# BromideLab Windows (x64) uninstaller.
# Usage:
#   .\uninstall.ps1          # keeps edits/cache in %LOCALAPPDATA%\BromideLab
#   .\uninstall.ps1 -Purge   # removes edits/cache too

param(
    [switch]$Purge
)

$ErrorActionPreference = "Stop"

$LocalAppData = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { Join-Path $env:USERPROFILE "AppData\Local" }
$InstallRoot = Join-Path $LocalAppData "Programs\BromideLab"
$CacheDir = Join-Path $LocalAppData "BromideLab"
$StartMenuDir = Join-Path ([Environment]::GetFolderPath("StartMenu")) "Programs"
$ShortcutPath = Join-Path $StartMenuDir "BromideLab.lnk"
$UninstallKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\BromideLab"

# Stop running instances from the install directory? Ask user to close cleanly.
$running = Get-Process -ErrorAction SilentlyContinue | Where-Object {
    try { $_.Path -and $_.Path.StartsWith($InstallRoot, [System.StringComparison]::OrdinalIgnoreCase) } catch { $false }
}
if ($running) {
    throw "BromideLab is currently running. Please quit BromideLab and re-run uninstall.ps1."
}

if (Test-Path -LiteralPath $ShortcutPath) {
    Remove-Item -LiteralPath $ShortcutPath -Force
    Write-Host "Removed Start Menu shortcut."
}

# Remove install dir from user PATH
$envKey = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey("Environment", $true)
if ($null -ne $envKey.GetValue("Path")) {
    $rawPath = $envKey.GetValue("Path", "", [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
    $filtered = ($rawPath -split ";") | Where-Object {
        $_ -and ([Environment]::ExpandEnvironmentVariables($_).TrimEnd("\") -ine $InstallRoot.TrimEnd("\"))
    }
    $envKey.SetValue("Path", ($filtered -join ";"), [Microsoft.Win32.RegistryValueKind]::ExpandString)
    Write-Host "Removed $InstallRoot from user PATH."
}
$envKey.Close()

if (Test-Path -LiteralPath $UninstallKey) {
    Remove-Item -Path $UninstallKey -Force
    Write-Host "Removed Installed Apps registry entry."
}

if (Test-Path -LiteralPath $InstallRoot) {
    Remove-Item -LiteralPath $InstallRoot -Recurse -Force
    Write-Host "Removed $InstallRoot."
}

if ($Purge -and (Test-Path -LiteralPath $CacheDir)) {
    Remove-Item -LiteralPath $CacheDir -Recurse -Force
    Write-Host "Purged edits/cache at $CacheDir."
} else {
    Write-Host "Kept edits/cache at $CacheDir (pass -Purge to remove)."
}

Write-Host "BromideLab uninstalled." -ForegroundColor Green
