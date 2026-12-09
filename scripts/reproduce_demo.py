"""Rebuild the final K1 demo from archived physical trajectories or fresh rollouts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts'
SUCCESS = ART / 'presentation_success_20261208'
FAILURE = ART / 'presentation_failures_20261208'
REGIONS = ART / 'presentation_six_regions_20261208'
FINAL = ART / 'final_report'
CHECKPOINT = ROOT / 'logs/rsl_rl/k1_goalkeeper_source/2026-11-17_11-28-20_source_k1_upstream_like_cont/model_12000.pt'


def environment():
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    env['MUJOCO_GL'] = 'egl'
    env['LIBGL_ALWAYS_SOFTWARE'] = '1'
    mesa = Path('/usr/share/glvnd/egl_vendor.d/50_mesa.json')
    if mesa.exists():
        env['__EGL_VENDOR_LIBRARY_FILENAMES'] = str(mesa)
    tmp = ART / 'demo_reproduction_tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    env['TMPDIR'] = str(tmp)
    return env


def run_script(path, **extra_env):
    print(f'Running {path.relative_to(ROOT)}', flush=True)
    subprocess.run([sys.executable, str(path)], cwd=ROOT,
                   env=environment() | extra_env, check=True)


def check():
    manifest = json.loads((ROOT / 'demo_manifest.json').read_text())
    errors = []
    for name, record in manifest['files'].items():
        path = ROOT / name
        if not path.is_file():
            errors.append(f'Missing: {name}')
            continue
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if path.stat().st_size != record['bytes'] or digest != record['sha256']:
            errors.append(f'Changed: {name}')
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f"Verified {len(manifest['files'])} archived inputs/checkpoints by SHA-256.")


def smoke():
    # Only import the project after selecting this checkout and software EGL.
    os.environ.update(environment())
    sys.path.insert(0, str(ROOT / 'src'))
    import numpy as np
    import torch
    import mujoco
    import booster_mjlab
    from PIL import Image
    from mjlab.scene import Scene
    from booster_mjlab.tasks.goalkeeper.source.config import env_cfg
    from booster_mjlab.tasks.goalkeeper.source.export_policy import load_actor_critic

    assert Path(booster_mjlab.__file__).resolve().is_relative_to(ROOT)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    actor = torch.jit.load(str(ROOT / 'deploy/goalkeeper/models/k1_goalkeeper.pt'), map_location='cpu').eval()
    original = load_actor_critic(str(CHECKPOINT))
    obs = torch.randn(32, 750)
    with torch.inference_mode():
        expected, actual = original.act_inference(obs), actor(obs)
    assert actual.shape == (32, 22) and torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    print(f'Actor/checkpoint max error: {(actual-expected).abs().max().item():.3g}')
    scene = Scene(env_cfg(num_envs=1, play=True, randomize=False).scene, 'cpu')
    model = scene.spec.compile()
    data = mujoco.MjData(model)
    for folder, prefix, success in [(SUCCESS, 'selected', True), (FAILURE, 'failure', False)]:
        shots = json.loads((folder / 'provenance.json').read_text())['shots']
        assert [shot['region'] for shot in shots] == list(range(6))
        for i, shot in enumerate(shots):
            trace = np.load(folder / f'{prefix}_region_{i}.npz')['qpos']
            assert trace.shape == (801, model.nq) and np.isfinite(trace).all()
            assert shot['verified_save'] if success else shot['goal'] and shot['goal_time'] is not None
    data.qpos[:] = np.load(SUCCESS / 'selected_region_0.npz')['qpos'][160]
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 175, -12, 3.3
    cam.lookat[:] = [.1, 0, .65]
    with mujoco.Renderer(model, height=360, width=640) as renderer:
        renderer.update_scene(data, camera=cam)
        pixels = renderer.render().copy()
    assert pixels.std() > 5
    path = ART / 'demo_reproduction_tmp/smoke.png'
    Image.fromarray(pixels).save(path)
    print(f'Scene, 12 trajectories and rendering OK: {path}')


def prepare_team():
    """Rebuild normal-speed + half-speed teammate footage from its source."""
    folder = ART / 'presentation_demos_20261208'
    folder.mkdir(parents=True, exist_ok=True)
    source = ART / 'poster/3bb73c249af6d929452717bd3abfa2f7.mp4'
    base = 'scale=1280:638:force_original_aspect_ratio=decrease,pad=1280:638:(ow-iw)/2:(oh-ih)/2:color=0x111b2b,pad=1280:720:0:82:color=0x111b2b,setsar=1'
    filters = f'[0:v]split=2[a][b];[a]setpts=PTS-STARTPTS,{base},fps=30[n];[b]setpts=2*(PTS-STARTPTS),{base},fps=30[s];[n][s]concat=n=2:v=1:a=0[out]'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(source),
                    '-filter_complex', filters, '-map', '[out]', '-an',
                    '-c:v', 'libx264', '-preset', 'fast', '-crf', '18',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                    str(folder / '03_single_environment.mp4')], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['check', 'smoke', 'assemble', 'render', 'simulate'])
    args = parser.parse_args()
    if args.mode == 'check':
        check()
        return
    if args.mode == 'smoke':
        check()
        smoke()
        return
    if not shutil.which('ffmpeg'):
        raise SystemExit('Install ffmpeg with libx264 and libvpx support first.')
    if args.mode == 'simulate':
        run_script(SUCCESS / 'record_success.py', K1_DEMO_SAMPLE_ONLY='1')
        run_script(FAILURE / 'record_failures.py', K1_DEMO_SAMPLE_ONLY='1', K1_DEMO_USE_CACHED='0')
    if args.mode in ('render', 'simulate'):
        prepare_team()
        run_script(REGIONS / 'render_six_regions.py')
        run_script(FAILURE / 'record_failures.py', K1_DEMO_USE_CACHED='1', K1_DEMO_SAMPLE_ONLY='0')
    run_script(FINAL / 'build_demo.py')
    print(f'Final videos: {FINAL / "demo.mp4"} and {FINAL / "demo.webm"}')


if __name__ == '__main__':
    main()
