# Final demo: reproduction and included models

This branch contains the full existing `booster_mjlab` project plus the final
presentation/report assets, trained fast-shot checkpoints, exported actors,
YOLO weights, source footage, and scripts needed to rebuild the demo.

**Watch:** [MP4](artifacts/final_report/demo.mp4) or
[WebM](artifacts/final_report/demo.webm) (download the raw file if GitHub does not
preview it). The submitted sequence is approximately 2 min 13 s, 1280 × 720,
30 FPS. [Final report PDF](artifacts/final_report/Final_Project_Report.pdf).

## Quick start (Linux)

```bash
git clone --branch demo/final-report-reproducible https://github.com/Ian-White-hz/Vision-Based-Goalkeeping-for-the-Booster-K1.git
cd Vision-Based-Goalkeeping-for-the-Booster-K1
uv sync --frozen
uv pip install -r requirements-demo.txt
# System packages on Ubuntu/Debian (install if missing):
# sudo apt-get install ffmpeg libegl1 libegl-mesa0 libgl1-mesa-dri fonts-dejavu-core
uv run --no-sync python scripts/reproduce_demo.py check
uv run --no-sync python scripts/reproduce_demo.py smoke
uv run --no-sync python scripts/reproduce_demo.py render
```

The project requires Python >= 3.13. `uv.lock` and the mjlab git revision in
`pyproject.toml` pin the core environment. The original demo used torch 2.11.0,
MuJoCo 3.11.0, NumPy 2.4.4, Pillow 12.2.0 and Ultralytics 8.4.215.
The rendering scripts use CPU MuJoCo and Mesa software EGL, so generating this
video does not require a functioning NVIDIA driver. Training/GPU evaluation has
additional CUDA requirements described in the project documentation.

If a Conda Python loads an older libstdc++ and Mesa reports a `GLIBCXX` error,
run with `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6` on x86-64 Linux.
GStreamer's `gst-launch-1.0` adds a WebM playback check when installed; ffmpeg
performs the required final MP4 decode check.

## Rebuild modes

| Command argument | Behavior |
| --- | --- |
| `check` | Verify the checked-in inputs and model files against `demo_manifest.json` using SHA-256. Standard library only. |
| `smoke` | Check the manifest, compare the exported actor with the original checkpoint on 32 inputs, load all 12 trajectories, and render a scene frame. |
| `assemble` | Reassemble the title/workflow/YOLO cards and checked-in success/failure videos into the final MP4 and WebM. |
| `render` | Rebuild teammate footage from the original clip, render all six successes and six failures from saved physical trajectories, then assemble the final video. |
| `simulate` | Run the saved policy in CPU MuJoCo, search for new verified successes/failures using the recorded seed schedules, then render and assemble. |

Run each as `uv run --no-sync python scripts/reproduce_demo.py MODE` from the
repository root. `render` and `simulate` overwrite generated videos. `simulate`
also overwrites trajectories and provenance, which may change across numerical
platforms and therefore no longer match the archived manifest. Use a separate
checkout when comparing fresh rollouts against the original archive. Saved
trajectories preserve the demonstrated physical motion; re-encoded video bytes
can differ between ffmpeg versions.

## Models and data included

| Asset | Path / purpose |
| --- | --- |
| Fast-shot baseline | `logs/rsl_rl/k1_goalkeeper_source/2026-11-17_11-28-20_source_k1_upstream_like_cont/model_12000.pt` and saved `params/` |
| Baseline continuation parent | `logs/rsl_rl/k1_goalkeeper_source/2026-11-16_15-50-14_source_k1_upstream_like/model_6000.pt` and saved `params/` |
| Deployable actor | `deploy/goalkeeper/models/k1_goalkeeper.pt` (TorchScript) and `.onnx` |
| YOLO detector | `logs/yolo_ball/k1_head/weights/best.pt`, with saved training arguments, metrics and validation predictions |
| Other retained project checkpoints | Existing continuation, vision-finetuned and high-reach checkpoints under `logs/rsl_rl/k1_goalkeeper_source/` |
| Motion priors | Six clips each in `artifacts/goalkeeper_k1/serial/` and `serial_flatfoot/` |
| Robot/scene assets | Tracked MJCF, meshes and configuration under `src/booster_mjlab/` |
| Selected successful trajectories | `artifacts/presentation_success_20261208/selected_region_*.npz`, provenance and search audit |
| Selected failure trajectories | `artifacts/presentation_failures_20261208/failure_region_*.npz`, provenance and search audit |
| Teammate's original video | `artifacts/poster/3bb73c249af6d929452717bd3abfa2f7.mp4` |
| Workflow / detector images | `artifacts/poster/pipeline.png`, `logs/yolo_ball/k1_head/val_batch0_pred.jpg` |
| Report sources and evidence | `artifacts/final_report/`, including the team poster and editable report |

The TorchScript actor accepts a `[batch, 750]` observation history (10 × 75) and
returns `[batch, 22]` actions. Control is 50 Hz, physics/PD is 200 Hz. Export again:

```bash
uv run --no-sync python -m booster_mjlab.tasks.goalkeeper.source.export_policy \
  --checkpoint logs/rsl_rl/k1_goalkeeper_source/2026-11-17_11-28-20_source_k1_upstream_like_cont/model_12000.pt \
  --out deploy/goalkeeper/models
```

## What the demo establishes

The fast-shot clips use **ground-truth ball input**, the trained actor, and new
CPU physics rollouts. The six colored goal panels are visual guides and do not
collide with the ball. Each middle/high/low chapter compares left/right shots
and includes normal speed followed by a 0.5× replay. Successes were selected
from 39 candidates: the robot contacts the ball, prevents a goal, stays upright,
and the same unblocked shot would score. Failures show actual goal crossings.
These selected examples are not a random evaluation or a success-rate estimate.

The YOLO card shows archived synthetic validation predictions, not live YOLO
control. YOLO weights and the complete project perception implementation are
included for separate vision evaluation. Training-image generation and evaluation
commands are in [REPRODUCE.txt](artifacts/final_report/REPRODUCE.txt); the entire
YOLO image dataset is not needed to rebuild the demo and is not bundled.

**Rolling-skill limitation:** the teammate's original footage is included and can
be recomposed into the final video, but their rolling-policy checkpoint and
training implementation were not available in this workspace. This branch cannot
re-run that policy's simulation from weights. Final aggregate evaluation numbers
come from the archived team poster, not newly generated demo trials. No successful
real-robot goalkeeper deployment is claimed.

## Report and attribution

`artifacts/final_report/build_report.py` rebuilds the PDF/HTML with ReportLab.
Supply legally installed Times New Roman font files (`times.ttf`, `timesbd.ttf`,
`timesi.ttf`, `timesbi.ttf`) via `TIMES_NEW_ROMAN_DIR`; raw font binaries are not
included. The rendered PDF and all demo assets are already provided. Fonts are
not needed for video generation beyond the system DejaVu fonts.

Original upstream/vendor code, robot assets and motion data retain their existing
licenses and attribution. See the project/vendor READMEs and LICENSE files.
The bundled YOLO checkpoint is fine-tuned from Ultralytics YOLO11n; its upstream
license terms still apply. Source footage and project poster are credited to the
project team. No blanket relicensing of third-party material is implied.

Environment directories, caches, temporary video frames, redundant intermediate
exports and TensorBoard event archives are excluded. Their exclusion does not
remove any input required for the archived demo rebuild. `demo_manifest.json`
lists immutable reproduction inputs with their hashes; generated videos and
report outputs are tracked separately.
