param(
    [Parameter(Mandatory = $true)]
    [string]$RuntimeDir,
    [Parameter(Mandatory = $true)]
    [string]$ProjectRoot,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$RuntimeDir = $RuntimeDir.TrimEnd('\', '/')
$ProjectRoot = $ProjectRoot.TrimEnd('\', '/')
$PyDir = Join-Path $RuntimeDir "python"
$PyExe = Join-Path $PyDir "python.exe"
$TmpDir = Join-Path $RuntimeDir "_tmp_python"
$PipCache = Join-Path $RuntimeDir "pip_cache"

# Isolate portable Python from any host Python installation or AppData packages
$env:PYTHONHOME = ""
$env:PYTHONPATH = ""
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONUTF8 = "1"
$env:PIP_CACHE_DIR = $PipCache

New-Item -ItemType Directory -Force -Path $RuntimeDir, $PipCache | Out-Null

function Test-PortablePython {
    param([string]$ExePath, [switch]$RequirePip)
    if (-not (Test-Path -LiteralPath $ExePath)) {
        return $false
    }
    $code = if ($RequirePip) {
        "import sys, ssl, sqlite3, pip; print(sys.version.split()[0])"
    } else {
        "import sys; print(sys.version.split()[0])"
    }
    try {
        $ver = & $ExePath -c $code 2>$null
        return ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($ver))
    } catch {
        return $false
    }
}

function Invoke-DownloadFile {
    param([string]$Url, [string]$DestPath)
    if (Test-Path -LiteralPath $DestPath) {
        Remove-Item -LiteralPath $DestPath -Force -ErrorAction SilentlyContinue
    }
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & $curl.Source -fL --retry 3 --retry-delay 2 --progress-bar -o $DestPath $Url
            $curlCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevEap
        }
        if ($curlCode -eq 0 -and (Test-Path -LiteralPath $DestPath) -and ((Get-Item -LiteralPath $DestPath).Length -gt 10240)) {
            return $true
        }
        Remove-Item -LiteralPath $DestPath -Force -ErrorAction SilentlyContinue
    }
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    } catch {
    }
    $oldProgress = $ProgressPreference
    $ProgressPreference = "SilentlyContinue"
    try {
        Invoke-WebRequest -Uri $Url -OutFile $DestPath -UseBasicParsing
    } finally {
        $ProgressPreference = $oldProgress
    }
    return ((Test-Path -LiteralPath $DestPath) -and ((Get-Item -LiteralPath $DestPath).Length -gt 10240))
}

function Sync-PortablePth {
    param([string]$ExePath)
    $pathsScript = Join-Path $ProjectRoot "src\subgen\utils\paths.py"
    if (Test-Path -LiteralPath $pathsScript) {
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & $ExePath $pathsScript --sync-portable-pth | Out-Null
        } finally {
            $ErrorActionPreference = $prevEap
        }
    }
}

function Patch-EmbedPth {
    param([string]$TargetPyDir)
    $pthFiles = Get-ChildItem -LiteralPath $TargetPyDir -Filter "python*._pth" -ErrorAction SilentlyContinue
    foreach ($f in $pthFiles) {
        $lines = @()
        foreach ($raw in (Get-Content -LiteralPath $f.FullName)) {
            $ln = $raw.Trim()
            if (-not $ln) { continue }
            if ($ln -replace '\s+', '' -eq '#importsite') {
                $lines += 'import site'
            } else {
                $lines += $ln
            }
        }
        $needed = @('.', 'Lib\site-packages', '..\..\src')
        $out = New-Object System.Collections.Generic.List[string]
        foreach ($ln in $lines) {
            if ($ln -eq 'import site') { continue }
            if (-not $out.Contains($ln)) { $out.Add($ln) }
        }
        foreach ($n in $needed) {
            if (-not $out.Contains($n)) { $out.Add($n) }
        }
        $out.Add('import site')
        Set-Content -LiteralPath $f.FullName -Value $out -Encoding Ascii
    }
}

if (-not $Force -and (Test-PortablePython -ExePath $PyExe -RequirePip)) {
    $existingVer = & $PyExe -c "import sys; print(sys.version.split()[0])" 2>$null
    Write-Host "[OK] Self-contained portable Python $existingVer already ready in $PyDir"
    Sync-PortablePth -ExePath $PyExe
    exit 0
}

# Detect Windows CPU architecture
$arch = ($env:PROCESSOR_ARCHITECTURE + "").ToUpperInvariant()
$archWow = ($env:PROCESSOR_ARCHITEW6432 + "").ToUpperInvariant()
if ($arch -eq "ARM64" -or $archWow -eq "ARM64") {
    $triple = "aarch64-pc-windows-msvc"
    $expectedSha256 = "64477f2573a4acc1c61310ea50e5d02320da04c0529a61e1f93bc52325b53fcc"
    $embedArch = "arm64"
} elseif ($arch -eq "X86" -and -not $archWow) {
    $triple = "i686-pc-windows-msvc"
    $expectedSha256 = "166743f5891442984e7f75b00c7ff16672cece4de6290629bb2587a273a36007"
    $embedArch = "win32"
} else {
    $triple = "x86_64-pc-windows-msvc"
    $expectedSha256 = "51ce1061f62891598a63d3adefd55d4e6381ac82f2d2dbc7fe352511789831da"
    $embedArch = "amd64"
}

$standaloneTag = "20261215"
$standaloneVer = "3.12.16"
$standaloneUrl = "https://github.com/astral-sh/python-build-standalone/releases/download/$standaloneTag/cpython-$standaloneVer%2B$standaloneTag-$triple-install_only_stripped.tar.gz"
$embedVer = "3.12.10"
$embedUrl = "https://www.python.org/ftp/python/$embedVer/python-$embedVer-embed-$embedArch.zip"
$getPipUrl = "https://bootstrap.pypa.io/get-pip.py"

$installed = $false

try {
    if (Test-Path -LiteralPath $TmpDir) {
        Remove-Item -LiteralPath $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

    # Primary: Astral python-build-standalone (full relocatable CPython with pip + tkinter + MSVC runtime)
    $tarExe = Get-Command tar.exe -ErrorAction SilentlyContinue
    if ($tarExe) {
        Write-Host "Downloading standalone portable Python $standaloneVer ($triple)..."
        $archivePath = Join-Path $TmpDir "python-standalone.tar.gz"
        $stageDir = Join-Path $TmpDir "stage"
        New-Item -ItemType Directory -Force -Path $stageDir | Out-Null

        try {
            if (-not (Invoke-DownloadFile -Url $standaloneUrl -DestPath $archivePath)) {
                throw "Download failed or returned an incomplete archive from $standaloneUrl"
            }
            $actualSha256 = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actualSha256 -ne $expectedSha256) {
                throw "SHA256 mismatch for standalone Python archive (expected $expectedSha256, got $actualSha256)"
            }
            Write-Host "Extracting portable Python into $PyDir ..."
            $prevEap = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                & $tarExe.Source -xzf $archivePath -C $stageDir
                $tarCode = $LASTEXITCODE
            } finally {
                $ErrorActionPreference = $prevEap
            }
            if ($tarCode -ne 0) {
                throw "tar.exe extraction failed with exit code $tarCode"
            }
            $stagedPyDir = Join-Path $stageDir "python"
            $stagedPyExe = Join-Path $stagedPyDir "python.exe"
            if (-not (Test-Path -LiteralPath $stagedPyExe)) {
                throw "Extracted archive did not contain python\python.exe"
            }
            if (Test-Path -LiteralPath $PyDir) {
                Remove-Item -LiteralPath $PyDir -Recurse -Force
            }
            Move-Item -LiteralPath $stagedPyDir -Destination $PyDir
            if (-not (Test-PortablePython -ExePath $PyExe -RequirePip)) {
                Write-Host "Bootstrapping pip via ensurepip..."
                $prevEap = $ErrorActionPreference
                $ErrorActionPreference = "Continue"
                try {
                    & $PyExe -m ensurepip --upgrade
                } finally {
                    $ErrorActionPreference = $prevEap
                }
            }
            if (Test-PortablePython -ExePath $PyExe -RequirePip) {
                $installed = $true
            }
        } catch {
            Write-Host "[Warn] Standalone Python download failed: $($_.Exception.Message)"
            Write-Host "       Falling back to official python.org embeddable package..."
        }
    }

    # Fallback: official python.org Windows embeddable zip + get-pip.py
    if (-not $installed) {
        Write-Host "Downloading official python.org embeddable Python $embedVer ($embedArch)..."
        $zipPath = Join-Path $TmpDir "python-embed.zip"
        $embedStage = Join-Path $TmpDir "embed_python"
        New-Item -ItemType Directory -Force -Path $embedStage | Out-Null

        if (-not (Invoke-DownloadFile -Url $embedUrl -DestPath $zipPath)) {
            throw "Failed to download embeddable Python from $embedUrl"
        }
        Write-Host "Extracting embeddable Python..."
        Expand-Archive -LiteralPath $zipPath -DestinationPath $embedStage -Force
        New-Item -ItemType Directory -Force -Path (Join-Path $embedStage "Lib\site-packages") | Out-Null
        Patch-EmbedPth -TargetPyDir $embedStage

        $getPipPath = Join-Path $TmpDir "get-pip.py"
        Write-Host "Downloading get-pip.py..."
        if (-not (Invoke-DownloadFile -Url $getPipUrl -DestPath $getPipPath)) {
            throw "Failed to download get-pip.py from $getPipUrl"
        }
        $stageExe = Join-Path $embedStage "python.exe"
        Write-Host "Installing pip into portable Python..."
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & $stageExe $getPipPath --no-warn-script-location
            $pipCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevEap
        }
        if ($pipCode -ne 0) {
            throw "get-pip.py failed with exit code $pipCode"
        }

        if (Test-Path -LiteralPath $PyDir) {
            Remove-Item -LiteralPath $PyDir -Recurse -Force
        }
        Move-Item -LiteralPath $embedStage -Destination $PyDir
        if (Test-PortablePython -ExePath $PyExe -RequirePip) {
            $installed = $true
        }
    }

    if (-not $installed) {
        throw "Portable Python installation did not produce a working python.exe at $PyExe"
    }

    Sync-PortablePth -ExePath $PyExe
    $finalVer = & $PyExe -c "import sys; print(sys.version.split()[0])" 2>$null
    Write-Host "[OK] Installed self-contained portable Python $finalVer at $PyExe"
} finally {
    if (Test-Path -LiteralPath $TmpDir) {
        Remove-Item -LiteralPath $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
