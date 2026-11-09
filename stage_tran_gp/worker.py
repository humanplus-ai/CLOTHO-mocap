"""Persistent native-physics worker (Python 3.8 for the supplied Windows DLL)."""
import argparse
import contextlib
import json
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smpl", required=True)
    args = parser.parse_args()
    protocol = sys.stdout

    def send(value):
        protocol.write(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")
        protocol.flush()

    try:
        with contextlib.redirect_stdout(sys.stderr):
            import torch
            torch.set_num_threads(1)
            from .physics import DoubleTrackingPhysics
            physics = DoubleTrackingPhysics(args.smpl)
        send({"ready": True})
        for line in sys.stdin:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if request["command"] == "close":
                    return
                if request["command"] == "reset":
                    physics.reset()
                    result = {"reset": True}
                elif request["command"] == "update":
                    result = physics.update(**request["frame"])
                elif request["command"] == "resume":
                    result = physics.resume(request["pose"])
                else:
                    raise ValueError("Unknown physics command")
            send(result)
    except Exception:
        send({"error": traceback.format_exc()})
        raise SystemExit(1)


if __name__ == "__main__":
    main()
