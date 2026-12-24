# BromideLab Windows (x64) installer.
# Works both:
#   1) From inside an unzipped release folder:   .\install.ps1  (or double-click "Install BromideLab.cmd")
#   2) As a 1-line remote installer:             irm https://raw.githubusercontent.com/yattew/bromidelab/main/scripts/install.ps1 | iex

$ErrorActionPreference = "Stop"

$Repo = "yattew/bromidelab"
$DefaultVersion = "v0.1-beta"
$LocalAppData = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { Join-Path $env:USERPROFILE "AppData\Local" }
$InstallRoot = Join-Path $LocalAppData "Programs\BromideLab"
$CacheDir = Join-Path $LocalAppData "BromideLab"
$StartMenuDir = Join-Path ([Environment]::GetFolderPath("StartMenu")) "Programs"
$ShortcutPath = Join-Path $StartMenuDir "BromideLab.lnk"
$UninstallKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\BromideLab"

# Prevent overwriting while BromideLab is running from the install dir.
$running = Get-Process -ErrorAction SilentlyContinue | Where-Object {
    try { $_.Path -and $_.Path.StartsWith($InstallRoot, [System.StringComparison]::OrdinalIgnoreCase) } catch { $false }
}
if ($running) {
    throw "BromideLab is currently running. Please quit BromideLab and re-run install.ps1."
}

# Detect local unzipped bundle vs remote irm|iex mode.
$LocalSrc = $null
if ($PSScriptRoot) {
    $candidateExe = Join-Path $PSScriptRoot "BromideLab.exe"
    $candidatePy = Join-Path $PSScriptRoot "runtime\python\python.exe"
    if ((Test-Path -LiteralPath $candidateExe) -and (Test-Path -LiteralPath $candidatePy)) {
        $LocalSrc = $PSScriptRoot
    }
}

$TmpDir = $null
try {
    if ($LocalSrc) {
        $SrcDir = $LocalSrc
        $verFile = Join-Path $SrcDir "VERSION"
        $Version = if (Test-Path -LiteralPath $verFile) { (Get-Content -LiteralPath $verFile -Raw).Trim() } else { $DefaultVersion }
        Write-Host "==> Installing local BromideLab $Version bundle..." -ForegroundColor Cyan
    } else {
        $Version = if ($env:BROMIDELAB_VERSION_OVERRIDE) { $env:BROMIDELAB_VERSION_OVERRIDE } else { $DefaultVersion }
        $ZipName = "bromidelab-$Version-windows-x64.zip"
        $ZipUrl = "https://github.com/$Repo/releases/download/$Version/$ZipName"
        $TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("bromidelab-install-" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
        New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
        $ZipPath = Join-Path $TmpDir $ZipName

        if ($PSVersionTable.PSVersion.Major -eq 5 -and $PSVersionTable.PSVersion.Minor -eq 1) {
            [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        }

        Write-Host "==> Downloading BromideLab $Version (Windows x64)..." -ForegroundColor Cyan
        $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
        if ($curl) {
            & $curl.Source -fL --progress-bar $ZipUrl -o $ZipPath
            if ($LASTEXITCODE -ne 0) {
                throw "Download failed (curl exit $LASTEXITCODE)."
            }
        } else {
            $prevProgress = $ProgressPreference
            try {
                $ProgressPreference = "SilentlyContinue"
                Invoke-WebRequest -Uri $ZipUrl -OutFile $ZipPath -UseBasicParsing
            } finally {
                $ProgressPreference = $prevProgress
            }
        }
        Write-Host "==> Extracting..." -ForegroundColor Cyan
        Expand-Archive -LiteralPath $ZipPath -DestinationPath $TmpDir -Force
        $SrcDir = Join-Path $TmpDir "bromidelab"
        if (-not (Test-Path -LiteralPath (Join-Path $SrcDir "BromideLab.exe"))) {
            throw "Downloaded archive does not contain BromideLab.exe."
        }
    }

    Write-Host "==> Installing to $InstallRoot..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $InstallRoot) | Out-Null
    New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
    if (Test-Path -LiteralPath $InstallRoot) {
        Remove-Item -LiteralPath $InstallRoot -Recurse -Force
    }
    Copy-Item -LiteralPath $SrcDir -Destination $InstallRoot -Recurse -Force

    # Create Start Menu shortcut
    $ExePath = Join-Path $InstallRoot "BromideLab.exe"
    $IconPath = Join-Path $InstallRoot "app\electron\assets\icon.ico"
    New-Item -ItemType Directory -Force -Path $StartMenuDir | Out-Null
    $ws = New-Object -ComObject WScript.Shell
    $sc = $ws.CreateShortcut($ShortcutPath)
    $sc.TargetPath = $ExePath
    $sc.WorkingDirectory = $InstallRoot
    $sc.Description = "BromideLab — Photochemical RAW & Film Simulation Darkroom"
    if (Test-Path -LiteralPath $IconPath) {
        $sc.IconLocation = "$IconPath,0"
    }
    $sc.Save()

    # Register user PATH entry for `bromidelab` CLI
    $envKey = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey("Environment", $true)
    $userPath = ""
    if ($null -ne $envKey.GetValue("Path")) {
        $userPath = $envKey.GetValue("Path", "", [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
    }
    $parts = ($userPath -split ";") | Where-Object { $_ } | ForEach-Object { [Environment]::ExpandEnvironmentVariables($_).TrimEnd("\") }
    if ($parts -notcontains $InstallRoot.TrimEnd("\")) {
        $newPath = if ($userPath) { "$InstallRoot;$userPath" } else { $InstallRoot }
        $envKey.SetValue("Path", $newPath, [Microsoft.Win32.RegistryValueKind]::ExpandString)
        $env:Path = "$InstallRoot;$env:Path"
    }
    $envKey.Close()

    # Register HKCU Uninstall entry (Settings -> Apps)
    $DisplayVer = $Version.TrimStart("v")
    New-Item -Path $UninstallKey -Force | Out-Null
    Set-ItemProperty -Path $UninstallKey -Name "DisplayName" -Value "BromideLab"
    Set-ItemProperty -Path $UninstallKey -Name "DisplayVersion" -Value $DisplayVer
    Set-ItemProperty -Path $UninstallKey -Name "Publisher" -Value "BromideLab"
    Set-ItemProperty -Path $UninstallKey -Name "InstallLocation" -Value $InstallRoot
    if (Test-Path -LiteralPath $IconPath) {
        Set-ItemProperty -Path $UninstallKey -Name "DisplayIcon" -Value $IconPath
    }
    $UninstallScript = Join-Path $InstallRoot "uninstall.ps1"
    Set-ItemProperty -Path $UninstallKey -Name "UninstallString" -Value "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$UninstallScript`""
    Set-ItemProperty -Path $UninstallKey -Name "NoModify" -Value 1 -Type DWord
    Set-ItemProperty -Path $UninstallKey -Name "NoRepair" -Value 1 -Type DWord

    Write-Host ""
    Write-Host "Done! BromideLab $Version installed." -ForegroundColor Green
    Write-Host "  App:   $ExePath (also in Start Menu)"
    Write-Host "  CLI:   bromidelab (open a new terminal if not yet recognized)"
    Write-Host "  Data:  $CacheDir"
    Write-Host "  Uninstall: powershell -ExecutionPolicy Bypass -File `"$UninstallScript`"  (-Purge to remove edits/cache)"
} finally {
    if ($TmpDir -and (Test-Path -LiteralPath $TmpDir)) {
        Remove-Item -LiteralPath $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
