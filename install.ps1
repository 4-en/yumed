# Installs or updates yumed: irm https://yume.host/install.ps1 | iex
#
# To turn off automatic updates, run this first: $env:YUMED_NO_AUTO_UPDATE = 1
# It goes into %LOCALAPPDATA%\yumed, or into YUMED_INSTALL_DIR. No administrator rights are needed.

# A function, so that its variables do not stay in the terminal
function Install-Yumed {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue' # Much faster in Windows PowerShell
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    if (-not [Environment]::Is64BitOperatingSystem) { throw 'yumed needs a 64-bit Windows.' }
    $releases = if ($env:YUMED_RELEASES) { $env:YUMED_RELEASES } else { 'https://github.com/4-en/yumed/releases' }
    $dir = if ($env:YUMED_INSTALL_DIR) { $env:YUMED_INSTALL_DIR } else { "$env:LOCALAPPDATA\yumed" }
    $file = 'yumed-x86_64-pc-windows-msvc.zip'
    $temp = Join-Path $dir 'install'
    if (Test-Path $temp) { Remove-Item -Recurse -Force $temp }
    New-Item -ItemType Directory -Force $temp | Out-Null
    try {
        Write-Host 'Downloading yumed...'
        Invoke-WebRequest -UseBasicParsing "$releases/latest/download/SHA256SUMS" -OutFile "$temp\SHA256SUMS"
        Invoke-WebRequest -UseBasicParsing "$releases/latest/download/$file" -OutFile "$temp\$file"
        $hash = (Get-FileHash -Algorithm SHA256 "$temp\$file").Hash.ToLower()
        if ((Get-Content "$temp\SHA256SUMS") -notcontains "$hash  $file") { throw 'The download is damaged. Please try again.' }
        Expand-Archive -Force "$temp\$file" "$temp\files"
        $installed = & "$temp\files\yumed.exe" --version
        if ($LASTEXITCODE -ne 0) { throw 'yumed does not run on this system.' }

        # A running program can be renamed, but not replaced. yumed deletes the old one when it starts.
        if (Test-Path "$dir\yumed.exe") {
            if (Test-Path "$dir\yumed.old.exe") { Remove-Item -Force "$dir\yumed.old.exe" }
            Rename-Item "$dir\yumed.exe" 'yumed.old.exe'
        }
        Move-Item -Force "$temp\files\*" $dir
    } finally {
        Remove-Item -Recurse -Force $temp
    }
    Write-Host "$installed is installed in $dir."
    $options = @('--installed')
    if ($env:YUMED_NO_AUTO_UPDATE) { $options += '--auto-update', 'off' }
    & "$dir\yumed.exe" @options
    if ($LASTEXITCODE -ne 0) { throw 'yumed was installed, but could not be set up.' }
    Write-Host "`nStart it with: & `"$dir\yumed.exe`""
}

Install-Yumed
