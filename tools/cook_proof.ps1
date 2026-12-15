# The cook check on Windows, for Direct3D 12 (RFC 0004 step 4c; until then it compared against the
# old cooker, which 4c removed after the packs were the same bytes): one folder of recorded shader
# requests is cooked twice by `bloom-cook shaders --target d3d12`. Every request must cook
# (bloom-cook fails on a refused module) and the two packs must be the same bytes
# (tools/pack_compare.py): the cooker is deterministic. Run from the repository's root, in a
# "Developer PowerShell for VS 2022", with DXC's dxcompiler.dll and dxil.dll where the backend finds
# them (BLOOM_DXC_DIR, passed on as --dxc-folder):
#
#   powershell -ExecutionPolicy Bypass -File tools\cook_proof.ps1 <requests-folder> <out-folder>
#
# The request folder: a run on Bloom's Direct3D 12 with BLOOM_COOK_RECORD=<folder>, for example in
# native\shared: cargo test --release --test golden_render -- golden_shapes_2d
# tools\gpu_kit_windows.ps1 d3d12 <folder> -CookProof records one and runs this.
param(
    [Parameter(Mandatory = $true)][string]$Requests,
    [Parameter(Mandatory = $true)][string]$Out
)
# Not "Stop": under Windows PowerShell 5.1 a native tool's stderr line ("Compiling ...") is an error
# record when the output is redirected. Every native command's exit code is checked instead.
$ErrorActionPreference = "Continue"
function Fail([string]$why) { Write-Output "cook check failed: $why"; exit 1 }
if (-not (Test-Path $Requests)) { Fail "no folder $Requests" }
$Requests = (Resolve-Path $Requests).Path
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path
$dxc = @()
if ($env:BLOOM_DXC_DIR) { $dxc = @("--dxc-folder", $env:BLOOM_DXC_DIR) }
foreach ($run in @("first", "second")) {
    Write-Output "== bloom-cook shaders, the $run time"
    $pack = Join-Path $Out "$run.pack"
    & cargo run --release --manifest-path tools\bloom-cook\Cargo.toml --features d3d12-backend -- shaders --target d3d12 --requests $Requests --out $pack --about "cook check" @dxc
    if ($LASTEXITCODE -ne 0) { Fail "bloom-cook shaders, the $run time ($LASTEXITCODE)" }
}
& python tools\pack_compare.py (Join-Path $Out "first.pack") (Join-Path $Out "second.pack")
exit $LASTEXITCODE
