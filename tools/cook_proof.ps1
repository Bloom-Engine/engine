# RFC 0004 step 4a's proof on Windows, for Direct3D 12: one folder of recorded shader requests, cooked
# by main's ignored test (d3d12::cooked::tests::pack_requests, in a worktree of origin/main) and by
# this checkout's `bloom-cook shaders --target d3d12`, gives the same pack, byte for byte, compared in
# the same run (tools/pack_compare.py). Run from the repository's root, in a "Developer PowerShell for
# VS 2022", with DXC's dxcompiler.dll and dxil.dll where the backend finds them (BLOOM_DXC_DIR):
#
#   powershell -ExecutionPolicy Bypass -File tools\cook_proof.ps1 <requests-folder> <out-folder>
#
# The request folder: a run on Bloom's Direct3D 12 with BLOOM_COOK_RECORD=<folder>, for example in
# native\shared: cargo test --release --test golden_render -- golden_shapes_2d
param(
    [Parameter(Mandatory = $true)][string]$Requests,
    [Parameter(Mandatory = $true)][string]$Out
)
$ErrorActionPreference = "Stop"
$Requests = (Resolve-Path $Requests).Path
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path
$root = (Get-Location).Path
$main = Join-Path $Out "main-worktree"
git fetch -q origin main
git worktree add -q --detach $main origin/main
try {
    Write-Output "== main's ignored test"
    $env:BLOOM_COOK_REQUESTS = $Requests
    $env:BLOOM_COOK_PACK = Join-Path $Out "main.pack"
    $env:BLOOM_COOK_ABOUT = "cook proof"
    Push-Location (Join-Path $main "native\bgpu")
    & cargo test --release --lib d3d12::cooked::tests::pack_requests -- --ignored --nocapture
    $tested = $LASTEXITCODE
    Pop-Location
    if ($tested -ne 0) { throw "main's ignored test failed ($tested)" }
    Write-Output "== this checkout's bloom-cook shaders"
    $pack = Join-Path $Out "bloom-cook.pack"
    & cargo run --release --manifest-path tools\bloom-cook\Cargo.toml -- shaders --target d3d12 --requests $Requests --out $pack --about "cook proof"
    if ($LASTEXITCODE -ne 0) { throw "bloom-cook shaders failed ($LASTEXITCODE)" }
    & python tools\pack_compare.py (Join-Path $Out "main.pack") $pack
    exit $LASTEXITCODE
} finally {
    Set-Location $root
    git worktree remove --force $main
}
