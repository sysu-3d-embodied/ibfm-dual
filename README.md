# I-BFM Dual: Paper-v26 Shared-Context Carrying

Two Unitree G1 robots carry one physical box using frozen I-BFM policies and a shared real-time context. This is the **PyTorch inference version**: PyTorch executes the original I-BFM checkpoint; MuJoCo advances the rigid-body/contact dynamics. This release preserves the **paper-v26 controller**, corresponding to **57.67% ± 5.13 percentage points (173/300)** on the archived nominal evaluation. It is not the later hand-deployment or speed-demonstration branch.

The repository includes the controller, MuJoCo simulation, exact 300 scene definitions, an installation script, and a video renderer. The pretrained checkpoint and runtime state banks are distributed as [Release assets](https://github.com/sysu-3d-embodied/ibfm-dual/releases/tag/v26-pytorch-20261130), with SHA-256 checksums. Inference does not require the original training dataset.

## Install

Validated target: Linux x86-64, Python 3.10, NVIDIA CUDA GPU, PyTorch 2.8.0/cu128, MuJoCo 3.8.1. Use an NVIDIA driver compatible with CUDA 12.8. Headless video rendering uses EGL. Native Windows and CPU-only execution are not validated.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --recurse-submodules https://github.com/sysu-3d-embodied/ibfm-dual.git
cd ibfm-dual
bash setup.sh
```

`setup.sh` creates `.venv`, installs the pinned runtime dependencies, downloads approximately **3.73 GB** of assets, reconstructs the 3.40 GB checkpoint, and checks the files. Allow at least **20 GB of free disk space**, including the environment, downloaded parts and reconstructed checkpoint. Python 3.10 and Git must already be installed; set `PYTHON=/path/to/python3.10` if needed. The setup uses the official PyPI and PyTorch indexes.

Do not run a blanket `git lfs pull`: the upstream repository also references training resources that are unnecessary for this simulation. The supplied downloader fetches only the runtime assets. If downloads are interrupted, rerun `python tools/download_assets.py` inside the environment; partial downloads resume when the server supports ranges.

The package indexes can be overridden with `IBFM_PYPI_INDEX_URL` and `IBFM_TORCH_INDEX_URL` when the default servers are slow in your region. Use an index containing the same pinned versions. These options change package download sources only.

## Run a full carry-and-place episode

```bash
GPU_ID=0 bash run.sh --case run0_013 --render --output outputs/run0_013
```

The default episode runs **60 seconds of simulation**, including the period after the task finishes. `GPU_ID` selects a physical CUDA GPU; use a GPU available on your machine. Alternatively set `CUDA_VISIBLE_DEVICES` yourself and omit `GPU_ID`.

Outputs are written to `outputs/run0_013/run0_013_ours/`:

- `carry.mp4`: rendered complete episode.
- `result.json`: terminal box error, success, timings, phase transitions and contact statistics.
- `trajectory.npz`: recorded simulation times and full MuJoCo `qpos` states.
- `diagnostics.json`: sampled coordination and contact diagnostics.
- `case.json`, `config.json`, `model.mjb`, `model_overrides.npz`: scene and physics needed to inspect/re-render the rollout.

Choose a new output directory for another run; existing trials are not overwritten. Each saved trial includes a compiled MuJoCo model of about 364 MB (hard-linked to the common model on the same filesystem).

For a different archived scene:

```bash
GPU_ID=0 bash run.sh --case run1_024 --render --output outputs/run1_024
```

For a custom horizontal goal (meters, world frame):

```bash
GPU_ID=0 bash run.sh --case run0_013 --goal 5 0 --render --output outputs/custom_goal
```

The custom goal changes the scene and is not an archived benchmark result. A two-second `--seconds 2` run is useful for installation checks but is not a complete task or a valid 60-second benchmark. `--width`, `--height`, and `--fps` control video rendering only.

Release validation in an isolated environment completed the full `run0_013` episode and video export. The final 3D error was **0.0103704 m**, and the recorded trajectory matched the archived v26 rollout exactly. `pip check` passed. The validation record and resolved package versions are in `provenance/`.

## Controller and evaluation

The shared context contains the two robots, the object and measured contacts. At 10 Hz, the coordinator updates compatible goals and rewards and infers separate latent commands from the fixed state bank and cached backward features. The frozen policy runs at 50 Hz; MuJoCo and low-level actuation run at 200 Hz. The released configuration retains the v26 support feedback, direction/speed coordination, placement logic and grounded-object recovery. It uses Revo2 geometry, open fingers, and no hand IK.

The phase sequence is settling, approach, acquire, lift, transport, lower, release, complete; recovery can return a grounded dropped box to a new approach. Both robots act in the same dynamical world. Contact and lifting are simulated, not attached motion playback.

The published nominal score is **only** the final-time criterion:

\[
\mathrm{success}=\mathbf{1}\left[\lVert p_{\mathrm{box}}(60)-p_{\mathrm{goal}}\rVert_2<0.20\;\mathrm{m}\right].
\]

The error is **3D**, evaluated at 60 seconds. An earlier visit to the target does not count. There is no four-hand contact-duration requirement in this score. An incomplete or numerically invalid rollout is unsuccessful. Three batches contain 100 scenes each: 59%, 52%, 62%; their mean is 57.67%, and their sample standard deviation (`ddof=1`) is 5.13 percentage points. Historical success is not a claim that every scene succeeds or that all hardware produces bit-identical trajectories.

The default task uses a 0.6701064 × 0.3377126 × 0.3600858 m box of mass 2.5 kg. Effective settings come from `sim/base_config.json` plus the chosen `sim/cases.json` scene. The target transport speed is the archived value, 0.125 m/s. No control retuning is included in this publication.

To run and summarize all archived scenes sequentially:

```bash
GPU_ID=0 .venv/bin/python tools/evaluate.py --output outputs/nominal
```

Completed result files are reused when resuming this command. The evaluator uses a separate process for each scene, matching the isolated archived trial setup; it is not an optimized large-scale training/evaluation service.

## Repository layout

| Path | Purpose |
|---|---|
| `sim/trial_control.py`, `sim/base202_recovery.py` | Exact v26 coordination and recovery entry points |
| `sim/controller/` | Reward inference, support feedback, navigation, placement, robot environment |
| `sim/cases.json` | The original 3 × 100 scene definitions |
| `sim/simulate.py`, `sim/render.py` | Portable execution, scoring and rendering |
| `repo/` | Pinned upstream I-BFM submodule (`61992a0`) |
| `assets.json` | Runtime asset sizes and SHA-256 hashes |
| `provenance/` | Frozen-source hashes and release validation information |

Large experiment outputs, development branches, original training replay data, machine-specific environments and credentials are excluded. The small runtime banks remain necessary and are included in the Release assets. Cache/output directories are ignored by Git.

## Attribution and license

Based on [Roboparty/I-BFM-Code](https://github.com/Roboparty/I-BFM-Code), pinned at `61992a090f9f5425424d11d9cb562a04b7bbd054`. Preserve upstream attribution and the **CC BY-NC 4.0** license in `LICENSE`. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for checkpoint and robot-asset provenance. This package is for simulation research; it does not include a real-robot deployment or safety-validation stack.
