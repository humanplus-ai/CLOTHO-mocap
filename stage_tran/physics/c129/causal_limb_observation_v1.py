"""Causal physics observation geometry; no changes to neural predictions."""
import numpy as np
from scipy.spatial.transform import Rotation

class CausalLimbObservation:
    joints=(4,5)
    sensors=(5,6)
    def __init__(self,parents,weight=.5,tau=.1):
        self.parents=list(parents);self.weight=float(weight);self.gain=1-np.exp(-(1/30)/tau)
        assert len(self.parents)==24 and 0<=weight<=1 and tau>0
        assert all(0<=self.parents[j]<j for j in range(1,24))
        self.filtered=None
    def reset(self):self.filtered=None
    def step(self,pose,sensors):
        pose=np.asarray(pose,dtype=np.float32);sensors=np.asarray(sensors,dtype=float)
        assert pose.shape==(24,3,3) and sensors.shape==(10,3,3)
        if not self.weight:return pose.copy()
        baseline=np.empty((24,3,3),dtype=float);baseline[0]=pose[0]
        for j in range(1,24):baseline[j]=baseline[self.parents[j]]@pose[j]
        residual=Rotation.from_matrix(np.stack([baseline[j].T@sensors[s] for j,s in zip(self.joints,self.sensors)])).as_rotvec()
        if self.filtered is None:self.filtered=residual.copy()
        else:self.filtered+=self.gain*(residual-self.filtered)
        rotation=Rotation.from_rotvec(self.weight*self.filtered).as_matrix()
        target={j:baseline[j]@r for j,r in zip(self.joints,rotation)}
        out=pose.copy();realized=np.empty_like(baseline);realized[0]=out[0]
        for j in range(1,24):
            if j in target:out[j]=realized[self.parents[j]].T@target[j]
            realized[j]=realized[self.parents[j]]@out[j]
        assert np.isfinite(out).all()
        return out

def verify_synthetic():
    parents=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21]
    pose=np.tile(np.eye(3),(24,1,1)).astype(np.float32);sensor=np.tile(np.eye(3),(10,1,1))
    for i,s in enumerate(CausalLimbObservation.sensors):sensor[s]=Rotation.from_rotvec(np.array([.1,.03,-.04])*(i+1)).as_matrix()
    p0=pose.copy();s0=sensor.copy();f=CausalLimbObservation(parents)
    out=f.step(pose,sensor);g=np.empty((24,3,3));g[0]=out[0]
    for j in range(1,24):g[j]=g[parents[j]]@out[j]
    for j,s in zip(f.joints,f.sensors):
        expected=Rotation.from_rotvec(.5*Rotation.from_matrix(sensor[s]).as_rotvec()).as_matrix();assert np.allclose(g[j],expected,atol=1e-7)
    assert np.array_equal(pose,p0) and np.array_equal(sensor,s0)
    assert np.array_equal(CausalLimbObservation(parents,0).step(pose,sensor),pose)
    assert all(np.array_equal(out[j],pose[j]) for j in range(24) if j not in f.joints)
    f.reset();assert np.array_equal(f.step(pose,sensor),out)
    f=CausalLimbObservation(parents);full=[f.step(pose,sensor) for _ in range(8)]
    f=CausalLimbObservation(parents);prefix=[f.step(pose,sensor) for _ in range(3)]
    assert all(np.array_equal(a,b) for a,b in zip(prefix,full))
    return {'passed':True,'zero_identity':True,'global_targets':True,'root_and_other_local_rotations_unchanged':True,'reset_identity':True,'causal_prefix_identity':True,'inputs_unchanged':True}
