# The GPU test kit for a Windows PC: the library suite and the golden suite on one backend, written to
# one folder. Anyone can run it on any Windows machine with a GPU and send the folder back; it says by
# itself when it proved nothing. docs/gpu-interface.md, "Test kits". The same shape as
# tools/gpu_kit_apple.sh: the same result line, the same exit codes.
#
#   powershell -ExecutionPolicy Bypass -File tools\gpu_kit_windows.ps1 <d3d12|vulkan> <folder> [-Validation]
#
#   d3d12    Bloom's Direct3D 12 (feature d3d12-backend). Only in a checkout that has the feature
#            (PR 284 and after); in one without it, the kit says it proved nothing.
#   vulkan   Bloom's Vulkan (feature vulkan-backend). Needs a Vulkan 1.1 driver (every current
#            AMD, Intel and NVIDIA driver has one).
#   wgpu, the former reference, has no mode since issue 402 (step 2): a run is judged by the golden
#   suite against the stored pictures.
#
#   -CookProof  d3d12 only: the suites record their shader requests (BLOOM_COOK_RECORD) into
#            <folder>\requests, and tools\cook_proof.ps1 then cooks them both with main's ignored test
#            and with bloom-cook, and compares the packs (RFC 0004 step 4a). Needs DXC (BLOOM_DXC_DIR).
#   -Validation  asks the backend for its validation layer (BGPU_VALIDATION=1, which Bloom's backends
#            read too). For D3D12 with GPU-based validation, install "Graphics Tools" first
#            (Settings, System, Optional features; needs an administrator once). For Vulkan, the
#            Vulkan SDK, or the Khronos layer's nightly build in a folder named by VK_ADD_LAYER_PATH.
#
# Needs: Windows 10 or 11, Visual Studio 2022 Build Tools with "Desktop development with C++", CMake,
# Rust stable (rustup), Git, the repository cloned with --recurse-submodules, about 15 GB free. Run it
# from a "Developer PowerShell for VS 2022" so the C++ compiler is found. Writes into <folder>:
#   kit.log      the machine (Windows, GPUs and drivers), the build, both suites
#   frames\      every frame the golden suite captured (tools/compare_frames.py compares two runs)
#   differs\     the golden tests whose frames differ from the repository's, with their pictures
#   result.txt   one line: what the run proved, or "KIT PROVED NOTHING: <why>"
# Exit code: 0 when everything ran, 1 when tests failed (the run still counts), 2 when it proved nothing.
param(
    [Parameter(Position = 0)][string]$Backend = "",
    [Parameter(Position = 1)][string]$Out = "",
    [switch]$Validation,
    [switch]$CookProof
)
$ErrorActionPreference = "Continue"
$usage = "usage: tools\gpu_kit_windows.ps1 <d3d12|vulkan> <folder> [-Validation] [-CookProof]"
switch ($Backend) {
    "d3d12" { $features = "d3d12-backend"; $cfg = "bloom_d3d12" }
    "vulkan" { $features = "vulkan-backend"; $cfg = "bloom_vulkan" }
    default { [Console]::Error.WriteLine($usage); exit 2 }
}
if (-not $Out) { [Console]::Error.WriteLine($usage); exit 2 }
if ($CookProof -and $Backend -ne "d3d12") { [Console]::Error.WriteLine("-CookProof is for d3d12"); exit 2 }

$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path
$log = Join-Path $Out "kit.log"
$resultFile = Join-Path $Out "result.txt"
Set-Content -Path $log -Value "" -Encoding utf8

function Log([string]$text) { Add-Content -Path $log -Value $text -Encoding utf8 }
function Nothing([string]$why) {
    $line = "KIT PROVED NOTHING: $why"
    Write-Host $line
    Log $line
    Set-Content -Path $resultFile -Value $line -Encoding utf8
    exit 2
}

Log "=== gpu kit, backend $Backend$(if ($Validation) { ' with validation' }), $((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'))"
Log "--- system"
$os = Get-CimInstance Win32_OperatingSystem
Log "$($os.Caption) $($os.Version) build $($os.BuildNumber), $env:PROCESSOR_ARCHITECTURE"
Log (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
Log "--- engine"
Log ((git -C $root log --oneline -1) -join "`n")
Log ((git -C $root status --short | Select-Object -First 20) -join "`n")
Log "--- toolchain"
Log ((rustc -V) -join "`n")
Log ((cargo -V) -join "`n")
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    Log "cl.exe not on PATH"
}

# Every display adapter with its driver: on a laptop with two GPUs the backend may pick either, and
# the golden suite's "golden adapter:" line says which it took.
Log "--- gpus"
$gpus = @(Get-CimInstance Win32_VideoController)
foreach ($g in $gpus) {
    Log "gpu: $($g.Name), driver $($g.DriverVersion) ($($g.DriverDate)), $($g.VideoProcessor)"
}
$real = @($gpus | Where-Object { $_.Name -notmatch "Basic Display|Basic Render|Remote|Hyper-V|Parsec|Virtual" })
if ($real.Count -eq 0) {
    Nothing "no GPU on this machine besides Microsoft's software adapters (a virtual machine or a CI runner?)"
}
if ($Backend -eq "vulkan") {
    if (Get-Command vulkaninfo -ErrorAction SilentlyContinue) {
        Log ((vulkaninfo --summary 2>&1 | Select-Object -First 60) -join "`n")
    } elseif (-not (Test-Path "$env:SystemRoot\System32\vulkan-1.dll")) {
        Nothing "no Vulkan loader (vulkan-1.dll) on this machine: install the GPU maker's current driver"
    } else {
        Log "vulkaninfo not installed (the Vulkan SDK has it); the loader is there"
    }
}

$crate = Join-Path $root "native\shared"
if (-not (Test-Path (Join-Path $crate "Cargo.toml"))) {
    Nothing "no native\shared in $root (clone the repository with --recurse-submodules)"
}
# The d3d12 arm is ready before the backend is on main: a checkout without the feature says so.
if (-not (Select-String -Path (Join-Path $crate "Cargo.toml") -Pattern "^$features\s*=" -Quiet)) {
    Nothing "this checkout has no feature $features (for d3d12: PR 284 is not in it)"
}

Set-Location $crate
$env:CARGO_TARGET_DIR = Join-Path $root "target\gpu-kit-$Backend"
$env:BLOOM_FRAME_DUMP_DIR = Join-Path $Out "frames"
if ($Validation) { $env:BGPU_VALIDATION = "1" }
$requests = Join-Path $Out "requests"
if ($CookProof -and (Test-Path $requests)) { Remove-Item -Recurse -Force $requests }
foreach ($old in @("target\golden-artifacts", (Join-Path $Out "frames"), (Join-Path $Out "differs"))) {
    if (Test-Path $old) { Remove-Item -Recurse -Force $old }
}
New-Item -ItemType Directory -Force -Path $env:BLOOM_FRAME_DUMP_DIR | Out-Null
Log "--- build and suites (cargo test --release --no-fail-fast --features $features)"
# Through cmd, so the output is the tools' own bytes (PowerShell 5's redirection would write UTF-16).
$cargoLog = Join-Path $Out "cargo.txt"
# -CookProof: the suites record their shader requests, for this command only (an early exit below
# must not leave later runs in the session recording).
if ($CookProof) { $env:BLOOM_COOK_RECORD = $requests }
& cmd /c "cargo test --release --no-fail-fast --features $features -- --test-threads=2 > `"$cargoLog`" 2>&1"
$status = $LASTEXITCODE
if ($CookProof) { Remove-Item Env:BLOOM_COOK_RECORD }
Get-Content -Path $cargoLog -Encoding utf8 | Add-Content -Path $log -Encoding utf8
Remove-Item $cargoLog

# The golden suite writes what differs into the crate's own target folder, whatever CARGO_TARGET_DIR is.
if (Test-Path "target\golden-artifacts") {
    Move-Item "target\golden-artifacts" (Join-Path $Out "differs")
}

# What the build selected: bloom-shared's build script names Bloom's backend.
$outputs = Get-ChildItem -Path (Join-Path $env:CARGO_TARGET_DIR "release\build") -Filter output -Recurse -ErrorAction SilentlyContinue |
    Where-Object { $_.DirectoryName -match "bloom-shared-" }
$selected = @($outputs | Select-String -Pattern "rustc-cfg=(bloom_[a-z0-9]+)" -AllMatches |
    ForEach-Object { $_.Matches } | ForEach-Object { $_.Groups[1].Value } |
    Where-Object { $_ -ne "bloom_native" } | Sort-Object -Unique)
$selectedText = if ($selected.Count -gt 0) { $selected -join " " } else { "" }
Log "--- selected backend cfg: $(if ($selectedText) { $selectedText } else { 'none' })"
if ($selectedText -ne $cfg) { Nothing "built for '$(if ($selectedText) { $selectedText } else { 'none' })', not $cfg" }

$text = Get-Content -Path $log
# A build that failed ran no test: say that, not what the missing tests did not print.
if (-not ($text | Where-Object { $_ -match "Running tests[\\/]golden_render\.rs" })) {
    if ($text | Where-Object { $_ -like "error: could not compile*" }) {
        $first = $text | Where-Object { $_ -match "^error(\[|:)" } | Select-Object -First 1
        Nothing "the build failed ($(if ($first) { $first } else { 'see kit.log' })); kit.log has the rest"
    }
}
$adapterLine = $text | Where-Object { $_ -like "golden adapter: *" } | Select-Object -First 1
if (-not $adapterLine) { Nothing "the golden suite found no GPU adapter (no 'golden adapter:' line)" }
$skipped = @($text | Where-Object { $_ -like "skip: no GPU adapter*" }).Count
if ($skipped -gt 0) { Nothing "$skipped golden tests were skipped for want of a GPU adapter" }
$golden = ""
$on = $false
# The suite's own result is the last line of its section: tests that run a child process of
# the same binary print the child's result line first ("1 passed; 105 filtered out").
foreach ($line in $text) {
    # A "Doc-tests" header also starts a new section: its result line is not the suite's.
    if ($line -cmatch "^\s*(Running|Doc-tests) ") { $on = $line -match "Running tests[\\/]golden_render\.rs" }
    if ($on -and $line -like "test result:*") { $golden = $line }
}
if (-not $golden) { Nothing "the golden suite did not run (no result line: a build error? see kit.log)" }
$passed = if ($golden -match " (\d+) passed") { [int]$Matches[1] } else { 0 }
if ($passed -eq 0) { Nothing "no golden test passed: $golden" }
$frames = @(Get-ChildItem -Path $env:BLOOM_FRAME_DUMP_DIR -File -Recurse -ErrorAction SilentlyContinue).Count
if ($frames -eq 0) { Nothing "no frames were captured" }
if ($Validation) {
    # Zero messages mean nothing without the layer. Bloom's Vulkan says once whether it found it.
    # Bloom's Direct3D 12 says "gpu validation: no Direct3D 12 debug layer on this computer" without
    # Graphics Tools: a line that starts like a message, so it must be caught before they are counted.
    if ($text | Where-Object { $_ -match "validation layer.*asked for and not found|asked for and not found|no Direct3D 12 debug layer" }) {
        Nothing "validation was asked for and the layer is not installed (the Vulkan SDK, or Graphics Tools for D3D12)"
    }
    # Look for the layer itself too, for the API the golden suite's adapter is on, in case a backend
    # says nothing when the layer it was asked for is missing.
    if ($adapterLine -match "\(Vulkan,") {
        $layer = $false
        # A layer loaded from a folder (VK_ADD_LAYER_PATH, VK_LAYER_PATH), as the Khronos nightly
        # build is without the SDK: the loader reads its JSON there.
        foreach ($folder in (@($env:VK_ADD_LAYER_PATH, $env:VK_LAYER_PATH) -join ";").Split(";")) {
            if ($folder -and (Test-Path (Join-Path $folder "VkLayer_khronos_validation.json"))) { $layer = $true }
        }
        if ($layer) {
            # found in a folder
        } elseif (Get-Command vulkaninfo -ErrorAction SilentlyContinue) {
            $layer = [bool](vulkaninfo --summary 2>&1 | Select-String -SimpleMatch "VK_LAYER_KHRONOS_validation" -Quiet)
        } else {
            foreach ($key in @("HKLM:\SOFTWARE\Khronos\Vulkan\ExplicitLayers", "HKCU:\SOFTWARE\Khronos\Vulkan\ExplicitLayers")) {
                $names = (Get-Item -Path $key -ErrorAction SilentlyContinue).Property
                if ($names | Where-Object { $_ -match "khronos_validation" }) { $layer = $true }
            }
        }
        if (-not $layer) { Nothing "validation was asked for and there is no Vulkan validation layer (VK_LAYER_KHRONOS_validation, from the Vulkan SDK)" }
    } elseif ($adapterLine -match "\(Dx12,") {
        if (-not (Test-Path "$env:SystemRoot\System32\d3d12SDKLayers.dll")) {
            Nothing "validation was asked for and there is no Direct3D 12 debug layer (Graphics Tools)"
        }
    }
    # Bloom's backends hold back one known message (naga's SPIR-V, wgpu issue 7696) and say how
    # many they held back: those lines are not messages of this run's own.
    $known = @($text | Where-Object { $_ -like "gpu validation: * were not shown (naga*" }).Count
    # Direct3D 12's report, as a process ends, of the objects still alive: not a message about what
    # the run did. The golden suite keeps one ray-query device for the whole process on purpose
    # (RT_DEVICE), so it is in every run with rays. Counted apart: each device still alive is one
    # "Live Producer" (its address), and the lines that list its objects are not messages.
    $exit = @($text | Where-Object { $_ -match "^gpu validation: warning \d+: (Process is terminating|\s*Live (Object|Producer) at |\s*Live +Object +:)" })
    $alive = @($exit | ForEach-Object { if ($_ -match "Live Producer at (0x[0-9A-Fa-f]+)") { $Matches[1] } } | Sort-Object -Unique).Count
    $said = @($text | Where-Object { $_ -like "gpu validation: *" }).Count - $known - $exit.Count
    Log "--- validation messages: $said ($known lines on the held-back naga message; $alive device(s) alive at the end, $($exit.Count) lines of that report)"
}

$adapter = $adapterLine.Substring("golden adapter: ".Length)
# Cargo's own list of the suites that failed: a suite that crashed prints no result line, and one with
# its own harness may print none when it passes, so counting result lines says neither.
$started = @($text | Where-Object { $_ -match "^\s+(Running|Doc-tests) " }).Count
$failed = @()
$on = $false
foreach ($line in $text) {
    if ($line -match "^error: \d+ targets? failed:") { $on = $true; continue }
    if ($on -and $line -match "^\s+``(.+)``") { $failed += $Matches[1]; continue }
    if ($on) { $on = $false }
}
$suites = if ($failed.Count -gt 0) {
    "$($failed.Count) of $started suites failed: $($failed -join ' ') (kit.log says why)"
} else {
    "none of $started suites failed"
}
$result = "backend $Backend ($selectedText) on $adapter; golden: $golden; $frames frames; $suites"
if ($Validation) {
    $result += "; $said validation messages" + $(if ($known) { " ($known lines on the held-back naga message)" } else { "" })
    if ($alive) { $result += "; $alive device(s) alive at the end (the golden suite keeps its ray-query device)" }
}
if ($CookProof) {
    Set-Location $root
    $proof = & powershell -ExecutionPolicy Bypass -File (Join-Path $root "tools\cook_proof.ps1") $requests (Join-Path $Out "cook-proof") 2>&1
    $proofStatus = $LASTEXITCODE
    $proof | ForEach-Object { Log "$_" }
    $line = @($proof | Where-Object { "$_" -match "^packs" }) | Select-Object -Last 1
    $result += "; cook proof: " + $(if ($line) { "$line" } else { "no comparison (kit.log says why)" })
    if ($proofStatus -ne 0) { $status = 1 }
}
Write-Host $result
Log $result
Set-Content -Path $resultFile -Value $result -Encoding utf8
if ($status -eq 0) { exit 0 } else { exit 1 }
