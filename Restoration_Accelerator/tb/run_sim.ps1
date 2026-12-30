$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$rtlDir    = Join-Path $scriptDir "..\rtl"
$simDir    = Join-Path $scriptDir "sim_work"
New-Item -ItemType Directory -Force -Path $simDir | Out-Null
Push-Location $simDir

$rtlFiles = @(
    "ra_skid.v",
    "ra_add_unit.v",
    "ra_blend_unit.v",
    "ra_warp_unit.v",
    "ra_decide_unit.v",
    "ra_mac_engine.v",
    "ra_csc_unit.v",
    "ra_spi_cfg.v",
    "restoration_accelerator.v"
) | ForEach-Object { Join-Path $rtlDir $_ }

$tbFile = Join-Path $scriptDir "tb_restoration_accelerator.v"
$vivadoBin = if ($env:VIVADO_BIN) { $env:VIVADO_BIN } else { "C:\Xilinx\Vivado\2023.2\bin" }

if (Test-Path (Join-Path $vivadoBin "xvlog.bat")) {
    $xvlog = Join-Path $vivadoBin "xvlog.bat"
    $xelab = Join-Path $vivadoBin "xelab.bat"
    $xsim  = Join-Path $vivadoBin "xsim.bat"
} else {
    $xvlog = "xvlog"
    $xelab = "xelab"
    $xsim  = "xsim"
}

& $xvlog @rtlFiles $tbFile
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }

& $xelab -debug typical tb_restoration_accelerator -s sim_restoration_accelerator
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }

& $xsim sim_restoration_accelerator -R
$rc = $LASTEXITCODE
Pop-Location
exit $rc
