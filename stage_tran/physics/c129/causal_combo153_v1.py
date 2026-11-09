"""Composition of two previously tested causal operators; no inference labels."""
from causal_compensation149_v1 import CausalCompensation149
from causal_arms147_v1 import CausalArms147
class CausalCombo153:
    def __init__(self,rest,parents,root_enabled=True,compensation_enabled=True,arms_enabled=True):
        self.compensation=CausalCompensation149(rest,parents,root_enabled,compensation_enabled)
        self.arms=CausalArms147(arms_enabled)
    def reset(self):
        self.compensation.reset();self.arms.reset()
    def step(self,pose,translation,reset=False):
        p,t,info=self.compensation.step(pose,translation,reset=reset)
        return self.arms.step(p,reset=reset),t,info
