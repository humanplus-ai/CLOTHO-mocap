import numpy as np
from causal_root148_v1 import CausalRoot148
from causal_foot_ik144_v1 import solve_leg
class CausalCompensation149:
    def __init__(self,rest,parents,root_enabled=True,compensation_enabled=True):
        self.rest=np.asarray(rest,dtype=float);self.parents=np.asarray(parents,dtype=int);self.root=CausalRoot148(root_enabled);self.compensation_enabled=bool(compensation_enabled)
    def reset(self):self.root.reset()
    def step(self,pose,translation,reset=False):
        src=np.asarray(pose);tr=np.asarray(translation);filtered=self.root.step(tr,reset=reset);out=src.astype(float).copy();shift=tr.astype(float)-filtered.astype(float)
        info=dict(root_delta=shift,reach_limited=np.zeros(2,dtype=bool),degenerate=np.zeros(2,dtype=bool))
        if self.compensation_enabled and np.linalg.norm(shift)>1e-12:
            for side in range(2):
                out,detail=solve_leg(out,self.rest,self.parents,side,shift);info['reach_limited'][side]=detail['reach_limited'];info['degenerate'][side]=detail['degenerate']
        return out.astype(src.dtype),filtered,info
