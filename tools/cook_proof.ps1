# RFC 0004 step 4a's proof on Windows, for Direct3D 12: one folder of recorded shader requests, cooked
# by the old cooker (the ignored test d3d12::cooked::tests::pack_requests at 64e47b40, the last commit
# before gpu::cook; -Base <commit> names another), in a worktree, and by
# this checkout's `bloom-cook shaders --target d3d12`, gives the same pack, byte for byte, compared in
# the same run (tools/pack_compare.py). Run from the repository's root, in a "Developer PowerShell for
# VS 2022", with DXC's dxcompiler.dll and dxil.dll where the backend finds them (BLOOM_DXC_DIR):
#
#   powershell -ExecutionPolicy Bypass -File tools\cook_proof.ps1 <requests-folder> <out-folder>
#
# The request folder: a run on Bloom's Direct3D 12 with BLOOM_COOK_RECORD=<folder>, for example in
# native\shared: cargo test --release --test golden_render -- golden_shapes_2d
# tools\gpu_kit_windows.ps1 d3d12 <folder> -CookProof records one and runs this.
param(
    [Parameter(Mandatory = $true)][string]$Requests,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Base = "64e47b40aa0bcb462248c165010ae95ccc269578"
)
# Not "Stop": under Windows PowerShell 5.1 a native tool's stderr line ("Compiling ...") is an error
# record when the output is redirected. Every native command's exit code is checked instead. Commands
# with a path go to the tool directly (a path in a cmd /c string breaks on a space); cargo test, which
# has none, runs through cmd so its stderr is plain text.
$ErrorActionPreference = "Continue"
# Exits even inside the try below: PowerShell runs the finally on exit, so the worktree and the
# variables are cleaned up. Keep it an exit, not a return.
function Fail([string]$why) { Write-Output "cook proof failed: $why"; exit 1 }
if (-not (Test-Path $Requests)) { Fail "no folder $Requests" }
$Requests = (Resolve-Path $Requests).Path
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path
$root = (Get-Location).Path
$main = Join-Path $Out "base-worktree"
# A shallow CI checkout has only its own commit: fetch the base by its full hash (a shallow
# fetch takes no abbreviation).
git cat-file -e "$Base^{commit}" 2>$null
if ($LASTEXITCODE -ne 0) {
    git fetch -q --depth 1 origin $Base
    if ($LASTEXITCODE -ne 0) { Fail "git fetch $Base ($LASTEXITCODE)" }
}
if (Test-Path $main) { git worktree remove --force $main }
git worktree add -q --detach $main $Base
if ($LASTEXITCODE -ne 0) { Fail "git worktree add ($LASTEXITCODE)" }
$code = 1
try {
    Write-Output "== the old cooker's ignored test, at $Base"
    $env:BLOOM_COOK_REQUESTS = $Requests
    $env:BLOOM_COOK_PACK = Join-Path $Out "base.pack"
    $env:BLOOM_COOK_ABOUT = "cook proof"
    Set-Location (Join-Path $main "native\bgpu")
    & cmd /c "cargo test --release --features d3d12-backend --lib d3d12::cooked::tests::pack_requests -- --ignored --nocapture 2>&1"
    $tested = $LASTEXITCODE
    Set-Location $root
    if ($tested -ne 0) { Fail "the old cooker's ignored test ($tested)" }
    Write-Output "== this checkout's bloom-cook shaders"
    $pack = Join-Path $Out "bloom-cook.pack"
    # The old cooker reads BLOOM_DXC_DIR itself; bloom-cook is told (--dxc-folder).
    $dxc = @()
    if ($env:BLOOM_DXC_DIR) { $dxc = @("--dxc-folder", $env:BLOOM_DXC_DIR) }
    & cargo run --release --manifest-path tools\bloom-cook\Cargo.toml --features d3d12-backend -- shaders --target d3d12 --requests $Requests --out $pack --about "cook proof" @dxc
    if ($LASTEXITCODE -ne 0) { Fail "bloom-cook shaders ($LASTEXITCODE)" }
    & python tools\pack_compare.py (Join-Path $Out "base.pack") $pack
    $code = $LASTEXITCODE
} finally {
    Set-Location $root
    foreach ($name in @("BLOOM_COOK_REQUESTS", "BLOOM_COOK_PACK", "BLOOM_COOK_ABOUT")) {
        Remove-Item "Env:$name" -ErrorAction SilentlyContinue
    }
    git worktree remove --force $main
}
exit $code
