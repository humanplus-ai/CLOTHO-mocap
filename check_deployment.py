"""Check unpacked assets, entry imports, and optionally both real inference paths."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
BUNDLES = ('onnx_s1', 'onnx_cano_s_ep120_fast')


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def run_entry(entry, arguments, env):
    result = subprocess.run([sys.executable, '-B', str(ROOT / entry), *arguments],
                            cwd=str(ROOT), env=env, text=True, encoding='utf-8', errors='replace',
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=240)
    if result.returncode:
        raise RuntimeError(f'{entry} failed ({result.returncode}):\n{result.stdout}')
    return result.stdout


def smoke(env, frames=90):
    import numpy as np
    import torch
    from make_example import make_example

    torch.set_num_threads(1)
    os.environ['STAGE_TRAN_GP_PHYSICS_PYTHON'] = env['STAGE_TRAN_GP_PHYSICS_PYTHON']
    spec = importlib.util.spec_from_file_location('fgp_deployment_realtime', ROOT / 'online_fgp+LIP_realtime_onnx.py')
    realtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(realtime)
    report = {}
    with tempfile.TemporaryDirectory(prefix='fgp_deploy_') as folder:
        folder = Path(folder)
        acc, rot = make_example(folder / 'input', frames)
        for name in BUNDLES:
            output = folder / (name + '.npz')
            log = run_entry('online_fgp+LIP_debug_onnx.py', [
                '--onnx-dir', str(ROOT / 'models' / name), '--onnx-threads', '1',
                '--offline-dir', str(folder / 'input'), '--headless', '--fast',
                '--max-frames', str(frames), '--save-predictions', str(output)], env)
            with np.load(output, allow_pickle=False) as saved:
                debug_frames = len(saved['translation'])
                if debug_frames == 0 or not np.isfinite(saved['translation']).all() or not np.isfinite(saved['pose']).all():
                    raise RuntimeError('Debug path returned empty/nonfinite output: ' + name)
                if saved['source_frame_ids'][-1] != frames - 1:
                    raise RuntimeError('Debug replay did not finish: ' + name)
            args = realtime.parse_args(['--onnx-dir', str(ROOT / 'models' / name), '--onnx-threads', '1'])
            pipeline = realtime.RealtimePipeline(args)
            calibrator = SimpleNamespace(calibrate=lambda raw, acc_scale: raw)
            displayed = tracking = 0
            try:
                for acceleration, rotation in zip(acc, rot):
                    raw = torch.cat((acceleration.flatten() / 30, rotation.flatten())).tolist()
                    result = pipeline.step(raw, calibrator, measured=True)
                    if result is not None:
                        if not all(torch.isfinite(value).all() for value in result):
                            raise RuntimeError('Realtime path returned nonfinite output: ' + name)
                        displayed += 1
                        tracking += pipeline.status == 'tracking'
                    pipeline.perf.commit(pipeline.status)
            finally:
                pipeline.close()
            if not displayed or not tracking:
                raise RuntimeError('Realtime path did not reach tracking: ' + name)
            report[name] = dict(input_frames=frames, debug_predictions=debug_frames,
                                realtime_predictions=displayed, realtime_tracking=tracking)
            print('[PASS] ' + name + ': ' + json.dumps(report[name]), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Run both entries, two bundles and native physics on synthetic input')
    parser.add_argument('--viewers', action='store_true', help='Also require all four bundled Unity players')
    args = parser.parse_args()
    inventory = json.loads((ROOT / 'deployment_assets.json').read_text(encoding='utf-8'))['files']
    for relative, expected in inventory.items():
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f'Missing {relative}; unpack fgp_realtime_weights.zip into the repository root')
        if path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            raise ValueError('Asset checksum mismatch: ' + relative)
    print(f'[PASS] {len(inventory)} asset SHA256 checks', flush=True)
    if args.viewers:
        for folder, executable, player in (
                ('single_studio_exe', 'FGPSingle', 'UnityPlayer.dll'),
                ('global_exe', 'global1', 'UnityPlayer.dll'),
                ('michelle_exe', 'FGPMichelle', 'TuanjiePlayer.dll'),
                ('ybot_exe', 'FGPYBot', 'TuanjiePlayer.dll')):
            for suffix in (executable + '.exe', executable + '_Data', player, 'MonoBleedingEdge'):
                path = ROOT / 'Unity_exe' / folder / suffix
                if not path.exists():
                    raise FileNotFoundError(f'Missing {path}; unpack fgp_realtime_viewers.zip')
        viewers = json.loads((ROOT / 'deployment_viewers.json').read_text(encoding='utf-8'))['files']
        for relative, expected in viewers.items():
            path = ROOT / relative
            if not path.is_file() or path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
                raise ValueError('Unity file missing or checksum mismatch: ' + relative)
        print(f'[PASS] {len(viewers)} Unity file SHA256 checks', flush=True)
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    for entry in ('online_fgp+LIP_debug_onnx.py', 'online_fgp+LIP_realtime_onnx.py'):
        run_entry(entry, ['--help'], env)
        print('[PASS] ' + entry + ' --help', flush=True)
    if args.smoke:
        physics = Path(env.get('STAGE_TRAN_GP_PHYSICS_PYTHON', str(ROOT / '.venv-physics/python.exe'))).resolve()
        if not physics.is_file():
            raise FileNotFoundError('Physics interpreter missing; run install_windows.cmd or set STAGE_TRAN_GP_PHYSICS_PYTHON')
        env['STAGE_TRAN_GP_PHYSICS_PYTHON'] = str(physics)
        result = dict(physics_python=str(physics), bundles=smoke(env),
                      limitations='Synthetic inputs; physical serial device and Unity rendering not exercised.')
        directory = ROOT / 'smoke_results'
        directory.mkdir(exist_ok=True)
        (directory / 'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print('[PASS] Deployment smoke test complete. See smoke_results/report.json', flush=True)


if __name__ == '__main__':
    main()
