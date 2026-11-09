"""FGP/LIP adapter for GlobalPose's learned stationary points and dynamics.

Importing this package does not load weights or start a physics worker.
"""

__all__ = ["GlobalPoseTracker"]


def __getattr__(name):
    if name == "GlobalPoseTracker":
        from .tracker import GlobalPoseTracker
        return GlobalPoseTracker
    raise AttributeError(name)
