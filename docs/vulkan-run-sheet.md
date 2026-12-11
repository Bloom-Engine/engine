# Vulkan backend: run sheet for a Windows and a Linux computer

One command compares Bloom's own Vulkan backend (`vulkan-backend`, no wgpu device) with wgpu's Vulkan backend on
the same computer, and packs the results into one file to send back. About 40 minutes per computer, most of it
building. Nothing is drawn to a window: frames go to textures and are read back.

**Why it matters:** on the Mac the backend runs over MoltenVK, which ignores image layouts and barriers. One real
driver has run it so far, a phone's (Adreno 618): no desktop driver has, and a real driver is the only thing that
can show whether Bloom's layouts and barriers are right.

**If you have never seen this project:** you need nothing but the steps below. You do not need to know Rust or
the engine. The first command tells you in one line whether it worked, and every mode ends by naming one file to
send back.

## Before

- The repository, on the branch you were given the name of, with one submodule:
  `git clone <address>`, `cd` into it, `git checkout <branch>`,
  `git submodule update --init native/third_party/JoltPhysics`.
- Rust stable from <https://rustup.rs> (the Mac ran 1.97.1), git, a C++ compiler and cmake (the physics library
  is built from source).
  - Windows: "Build Tools for Visual Studio" with the workload "Desktop development with C++" (it brings cmake),
    and run the commands from the "x64 Native Tools Command Prompt".
  - Linux: the distribution's packages for a C++ compiler, cmake and pkg-config (Debian and Ubuntu:
    `build-essential cmake pkg-config`). If the build stops and names a missing library, install that library's
    development package and run the command again; if that does not settle it, send the message.
- Python 3. With `numpy` and `Pillow` (`pip install numpy Pillow`) a frame that differs is also measured;
  without them the frames are compared as files and the output says so. Either is enough.
- The Vulkan SDK, for the validation layer: <https://vulkan.lunarg.com>, or the distribution's packages (Debian
  and Ubuntu: `vulkan-tools vulkan-validationlayers`; Fedora: `vulkan-tools vulkan-validation-layers`).
  `vulkaninfo --summary` must list the GPU and `VK_LAYER_KHRONOS_validation`.
- About 8 GB of free disk. Nothing else using the GPU while it runs.

## Run

From the top folder of the checkout:

```sh
python3 tools/vulkan_run.py --first     # Bloom's backend alone: one golden test, three frames of render-perf
python3 tools/vulkan_run.py --quick     # 5 to 10 minutes: two golden tests and short timings on both backends
python3 tools/vulkan_run.py             # everything
```

**Start with `--first`.** It builds (10 to 20 minutes the first time, and that is nearly all of it: on the Mac
the two runs took 6 seconds once built), then runs one golden test with the validation layer and three frames of
`bloom-render-perf`, on Bloom's backend only. It ends with `Both ran.` or with `*** first error` and the lines
that say why. Either way it writes `vulkan-results-<system>-first.zip`: send it if there was an error, and do not
go on to `--quick`. A golden test that drew its picture and found it unlike the stored one is said as such and
is not an error here: the stored pictures come from another GPU, and the later modes compare with wgpu on the
same computer instead.

(Windows: `python` instead of `python3`. The script sets `WGPU_BACKEND=vulkan`, so wgpu does not pick DirectX 12,
and `INTERPROCEDURAL_OPTIMIZATION=OFF` for the Jolt build.)

It prints what it runs, one line per result, and at the end the file to send back:
`vulkan-results-<system>.zip` in the top folder (`-quick` or `-first` in the name for those modes). Send that one file. It holds the logs, the comparison, the
validation counts, the timings, `vulkaninfo --summary`, and only those frames that differ.

**What the result files hold, since they may be attached to a public issue:** the GPU's name, the driver and
system versions, the Rust version, the commit, the build and test output, the timings, and the frames that
differ. Before packing, and in what it prints, the script replaces the checkout's path with `<checkout>`, the home
folder with `<home>`, and the user's and the computer's names with `<user>` and `<computer>`. It writes no
environment variables. `vulkaninfo --summary` is included as the tool prints it, with the same replacements.

**Stop after `--quick` and send its file if** the line `golden adapter:` does not name the GPU meant, or does not
say `Vulkan`, or the native run does not say `2 passed`. The full run would measure the wrong thing.

**A computer with two GPUs:** Bloom's backend is told to draw on the GPU wgpu took (`BLOOM_VULKAN_ADAPTER`, set
by the script from wgpu's `golden adapter:` line), and the script says in capitals if the two still differ. To
choose the GPU yourself, make it the one wgpu takes (the system's preferred GPU for the terminal's program).

**The script has run on a Mac** (`--first` and `--quick`, over MoltenVK) **and on Linux** (all three modes, Fedora
43, RADV). The `.exe` suffix and the name `vulkaninfoSDK` on Windows are written from knowledge, not from a run. All files are read and written as
UTF-8. If it stops with a Python error, send the error text.

## What it does

1. **Golden frames.** The golden tests on wgpu's Vulkan twice (`wgpu-a`, `wgpu-b`) and on Bloom's Vulkan once
   (`native`), every frame saved; then `native` against `wgpu-a`, with `wgpu-b` telling which frames differ
   between two runs of wgpu itself.
2. **Validation.** The golden tests once more on each backend with the validation layer on, synchronization
   validation included (a missing barrier is a hazard, which the layer's default checks do not report), one test
   at a time, and a count of the messages of each kind. Hazards are counted as `SYNC-HAZARD-<kind>`.
3. **Frame times.** `bloom-render-perf` built for each backend, three workloads, three rounds, the builds in turn:
   wgpu on the tier Bloom's backend runs (`BLOOM_FORCE_RENDER_TIER=modern`), Bloom's, and wgpu as it picks.

## What to expect, from the Mac

- Golden tests on Bloom's backend: 14 tests fail saying the backend has no ray queries (it has none yet), and
  `golden_many_point_lights_clustered_scene` fails on every backend. On the Mac, through this script: 83 passed, 15 failed, 6 ignored
  (measurements that are not run), and of 1,667 frames 0 differed from wgpu's beyond the 10 that differ between two runs of wgpu. On a GPU with ray
  queries wgpu runs those 14 tests and Bloom's backend does not: their frames are listed as missing on one side.
- Validation on Bloom's backend on the Mac: only `vertexAttributeAccessBeyondStride`, a rule for MoltenVK. **On a
  real driver the count for `native-validation` should be empty**, but for `VUID-StandaloneSpirv-None-10684`,
  which is naga's (wgpu hides the same message) and is counted on its own line.
- Frame times: milliseconds, which mean something only between the builds on one computer in one sitting. The
  Mac's gates count instructions instead, which only macOS offers here. Each line names the tier the engine
  picked. Bloom's backend and `wgpu-as-picked` should name the same one (on a desktop GPU, `high-end`): compare
  those two. `wgpu-modern` is wgpu held to the lower tier, to compare with if Bloom's backend names `modern`
  (a GPU without `VK_EXT_descriptor_indexing`).

## What the answers settle

- Whether Bloom's layouts and barriers are right: any validation message about a layout, a barrier, an access or
  a usage on `native-validation` is a bug of the backend, and so is any frame that differs. Second suspect after
  the barriers: arrays of textures (update-after-bind descriptor pools and the descriptor indexing features),
  which only MoltenVK has seen.
- Whether Bloom's backend is slower on a real driver. If its GPU time is worse, the first suspect is the barrier
  for all memory before every render pass, dispatch and copy (`docs/vulkan-backend-known-issues.md`).
- Which frames differ between two runs of wgpu on a real driver (on the Mac: 10).
- Whether the driver accepts the two shaders in which naga puts a stride on a workgroup array (`probe_temporal`,
  `card_light_hw`), and whether `probe_temporal_pipeline` compiles with naga's zeroing of workgroup memory, which
  MoltenVK could not translate.

## Not in this run

- No window. The backend can draw to one (run on the Mac only); this run does not open any.
- GPU times. The backend has timestamps and `bloom-render-perf --profile-passes` reports them; the script does
  not ask for them yet.
- Shaders are translated by naga while the program runs. Loading what `bloom-cook` made offline comes later and
  will need this sheet run again.
