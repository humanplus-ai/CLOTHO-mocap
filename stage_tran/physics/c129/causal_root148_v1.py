"""Shortest causal root translation midpoint, no future samples."""
import numpy as np
class CausalRoot148:
    def __init__(self,enabled=True):self.enabled=bool(enabled);self.reset()
    def reset(self):self.previous=None
    def step(self,translation,reset=False):
        if reset:self.reset()
        src=np.asarray(translation);out=src.copy()
        if self.enabled and self.previous is not None:out=((src.astype(float)+self.previous.astype(float))*.5).astype(src.dtype)
        self.previous=src.copy()
        return out
