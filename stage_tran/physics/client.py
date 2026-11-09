"""Ordered requests to the c129 Python 3.8 native physics process."""

from collections import deque
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

import torch


def find_physics_python():
    for parent in (Path(sys.executable).resolve().parent, *Path(__file__).resolve().parents):
        for path in (parent / '.env-py38/python.exe', parent / '.env-py38/Scripts/python.exe'):
            if path.is_file():
                return path
    raise FileNotFoundError('Python 3.8 physics runtime not found; pass --physics-python PATH')


class PhysicsClient:
    def __init__(self, smpl_path, python=None, timeout=10.0, startup_timeout=240.0):
        self.python = Path(python).resolve() if python else find_physics_python()
        self.smpl_path = Path(smpl_path).resolve()
        self.timeout, self.startup_timeout = timeout, startup_timeout
        self.proc = None
        self.worker_config = None
        self.reset()

    def reset(self):
        self.pending_reset = True
        self.has_frame = False
        self.translation = torch.zeros(3)
        self.floor_y = None

    def start(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        self.close()
        if not self.python.is_file():
            raise FileNotFoundError(f'Physics Python not found: {self.python}')
        self.responses, self.errors = queue.Queue(), deque(maxlen=30)
        self.proc = subprocess.Popen(
            [str(self.python), '-u', str(Path(__file__).with_name('worker.py')),
             '--smpl', str(self.smpl_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8'),
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        process = self.proc

        def read_output():
            for line in process.stdout:
                self.responses.put(line)
            self.responses.put(None)

        def read_errors():
            for line in process.stderr:
                self.errors.append(line.decode('utf-8', errors='replace').rstrip())

        self.readers = [threading.Thread(target=read_output, daemon=True),
                        threading.Thread(target=read_errors, daemon=True)]
        for reader in self.readers:
            reader.start()
        try:
            response = self._receive(self.startup_timeout)
            if not (response.get('ready') and response.get('method') == 'c129'
                    and response.get('python', '').startswith('3.8.')
                    and response.get('physics_fps') == 60):
                raise RuntimeError(f'Unexpected c129 worker: {response}')
            self.worker_config = response
        except BaseException:
            self.close()
            raise

    def _receive(self, timeout):
        try:
            line = self.responses.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError('c129 physics worker timed out') from None
        if line is None:
            raise RuntimeError('c129 physics worker exited: ' + '\n'.join(self.errors))
        response = json.loads(line)
        if not response.get('ok'):
            raise RuntimeError(response.get('error', 'c129 request failed'))
        return response

    def step(self, pose, velocity, probability, imu_rotation):
        pose, velocity, probability, rotation = [
            torch.as_tensor(value, dtype=torch.float32).detach().cpu()
            for value in (pose, velocity, probability, imu_rotation)]
        for value, shape in ((pose, (24, 3, 3)), (velocity, (3,)),
                             (probability, (5,)), (rotation, (10, 3, 3))):
            if tuple(value.shape) != shape or not torch.isfinite(value).all():
                raise ValueError(f'c129 requires finite input of shape {shape}')
        if (probability < 0).any() or (probability > 1).any():
            raise ValueError('Stationary probabilities must be in [0,1]')
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError('c129 physics worker unavailable')
        seed = self.translation + velocity / 30 if self.has_frame else self.translation
        request = dict(op='step', reset=self.pending_reset, new_sequence=self.pending_reset,
                       floor_y=self.floor_y, translation=seed.tolist(), pose=pose.tolist(),
                       velocity=velocity.tolist(), contact_prob=probability.tolist(),
                       imu_rotation=rotation.tolist())
        try:
            self.proc.stdin.write(json.dumps(request, allow_nan=False).encode('utf-8') + b'\n')
            self.proc.stdin.flush()
            result = self._receive(self.timeout)
            refined = torch.tensor(result['pose'], dtype=torch.float32).reshape(24, 3, 3)
            displayed = torch.tensor(result['translation'], dtype=torch.float32).reshape(3)
            native = torch.tensor(result['native_translation'], dtype=torch.float32).reshape(3)
            if not all(torch.isfinite(v).all() for v in (refined, displayed, native)):
                raise RuntimeError('Nonfinite c129 output')
            if not torch.allclose(refined.transpose(1, 2) @ refined, torch.eye(3).expand(24, 3, 3), atol=2e-3):
                raise RuntimeError('Invalid c129 rotation matrices')
            if (torch.linalg.det(refined) <= 0).any() or result.get('status') != 'tracking':
                raise RuntimeError('c129 tracking failed')
            if self.has_frame and float((displayed - self.translation).norm()) > 1.0:
                raise RuntimeError('c129 translation discontinuity exceeds 1 metre per frame')
            # The native solver must receive its own unfiltered feedback state.
            self.translation = native
            self.floor_y = float(result['floor_y'])
            self.has_frame, self.pending_reset = True, False
            return refined, displayed, dict(status='tracking', physics_method='c129',
                physics_fps=60, contact=result['contact'], plane_y_m=self.floor_y,
                stationary_prob=result['stationary_prob'])
        except BaseException:
            self.close()
            raise

    def close(self):
        process, self.proc = self.proc, None
        if process is None:
            return
        try:
            process.stdin.close()
            process.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
            process.wait(timeout=5)
        finally:
            for reader in getattr(self, 'readers', []):
                reader.join(timeout=1)
            process.stdout.close()
            process.stderr.close()
