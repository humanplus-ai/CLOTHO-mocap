"""Use native dynamics in-process or in a persistent compatible interpreter."""
from collections import deque
import json
import os
from pathlib import Path
import queue
import subprocess
import threading

from .common import PROJECT, local_path, windows_path


class WorkerPhysics:
    def __init__(self, smpl_path, python=None, timeout=30):
        python = local_path(python or os.environ.get("STAGE_TRAN_GP_PHYSICS_PYTHON", str(PROJECT / ".venv-physics/python.exe")))
        if not python.is_file():
            raise FileNotFoundError(f"Compatible carticulate Python missing: {python}; run install_windows.cmd or set STAGE_TRAN_GP_PHYSICS_PYTHON")
        self.timeout = timeout
        self.responses = queue.Queue()
        self.errors = deque(maxlen=30)
        self.closed = False
        smpl = windows_path(smpl_path) if str(python).lower().endswith(".exe") else str(smpl_path)
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        self.process = subprocess.Popen([str(python), "-u", "-B", "-m", "stage_tran_gp.worker", "--smpl", smpl],
                                        cwd=str(PROJECT), env=env, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                        encoding="utf-8", errors="replace", bufsize=1)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.error_reader = threading.Thread(target=self._read_errors, daemon=True)
        self.reader.start()
        self.error_reader.start()
        try:
            if not self._receive(timeout=180).get("ready"):
                raise RuntimeError("Physics worker did not initialize")
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            for line in self.process.stdout:
                self.responses.put(json.loads(line))
        except Exception as error:
            self.responses.put({"error": str(error)})
        finally:
            self.responses.put({"error": "Physics worker exited"})

    def _read_errors(self):
        for line in self.process.stderr:
            self.errors.append(line.rstrip())

    def _receive(self, timeout=None):
        try:
            result = self.responses.get(timeout=timeout or self.timeout)
        except queue.Empty:
            self.close()
            raise TimeoutError("Physics worker timeout: " + "\n".join(self.errors))
        if "error" in result:
            self.close()
            raise RuntimeError(result["error"] + "\n" + "\n".join(self.errors))
        return result

    def _request(self, value):
        if self.closed:
            raise RuntimeError("Physics worker is closed")
        self.process.stdin.write(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")
        self.process.stdin.flush()
        return self._receive()

    def update(self, pose, velocity, points, probability):
        return self._request(dict(command="update", frame=dict(pose=pose.tolist(), velocity=velocity.tolist(),
                                                               points=points.tolist(), probability=probability.tolist())))

    def resume(self, pose):
        return self._request(dict(command="resume", pose=pose.tolist()))

    def reset(self):
        self._request({"command": "reset"})

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.process.poll() is None:
                try:
                    self.process.stdin.write('{"command":"close"}\n')
                    self.process.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
        finally:
            for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                stream.close()


class NativePhysics:
    def __init__(self, smpl_path):
        from .physics import DoubleTrackingPhysics
        self.physics = DoubleTrackingPhysics(smpl_path)

    def update(self, *args):
        return self.physics.update(*args)

    def resume(self, pose):
        return self.physics.resume(pose)

    def reset(self):
        self.physics.reset()

    def close(self):
        pass


def create_physics(smpl_path, mode="auto", python=None):
    if mode not in ("auto", "native", "worker"):
        raise ValueError("Physics mode must be auto, native, or worker")
    if mode in ("auto", "native"):
        try:
            import carticulate  # ABI availability, not a substituted dynamics model.
        except ImportError:
            if mode == "native":
                raise
        else:
            return NativePhysics(smpl_path)
    return WorkerPhysics(smpl_path, python=python)
