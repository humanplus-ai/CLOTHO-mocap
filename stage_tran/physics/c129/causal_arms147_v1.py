"""One-past-frame upper-limb SO3 midpoint, leaving root and legs exactly intact."""
import numpy as np
from scipy.spatial.transform import Rotation
ARMS=np.array([13,14,16,17,18,19,20,21,22,23],dtype=int)
class CausalArms147:
    def __init__(self,enabled=True):self.enabled=bool(enabled);self.reset()
    def reset(self):self.previous=None
    def step(self,pose,reset=False):
        if reset:self.reset()
        src=np.asarray(pose);out=src.copy();current=src[ARMS].copy()
        if self.enabled and self.previous is not None:
            previous=Rotation.from_matrix(self.previous).as_matrix();now=Rotation.from_matrix(current).as_matrix()
            delta=Rotation.from_matrix(previous.swapaxes(-1,-2)@now).as_rotvec()
            out[ARMS]=(previous@Rotation.from_rotvec(delta*.5).as_matrix()).astype(src.dtype)
        self.previous=current
        return out
