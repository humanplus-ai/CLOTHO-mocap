"""Convert a fixed initial sole reference to toe target heights using frozen SMPL."""
import numpy as np
import torch
from surface_geometry105.smpl import FootGeometry
class SoleTarget105:
 def __init__(self,model_path):
  self.model=FootGeometry(model_path,device='cpu');self.floor=None;self.offset0=None
 def geometry(self,pose):
  x=torch.tensor(np.asarray(pose,dtype=np.float32),dtype=torch.float32).reshape(1,24,3,3)
  with torch.no_grad():j,v=self.model.forward(x)
  return j[0,[10,11],1].numpy().astype(float),v[0,:,:,1].amin(dim=1).numpy().astype(float)
 def reset(self,pose,floor,translation):
  _,sole=self.geometry(pose);self.floor=float(floor);self.offset0=self.floor-(float(sole.min())+float(translation[1]))
 def floors(self,pose):
  assert self.floor is not None and self.offset0 is not None
  toe,sole=self.geometry(pose);return self.floor-self.offset0+toe-sole
def verify_geometry(model_path):
 from scipy.spatial.transform import Rotation
 x=np.tile(np.eye(3),(24,1,1)).astype(np.float32);x[4]=Rotation.from_euler('x',.25).as_matrix();x[5]=Rotation.from_euler('x',.35).as_matrix();f=SoleTarget105(model_path);toe,sole=f.geometry(x);floor=float(toe.min());t=np.array([.3,0.,-.2]);initial=x.copy()
 f.reset(x,floor,t);off=f.offset0;desired=f.floors(x);assert np.allclose(desired-(toe-sole),sole.min()+t[1],atol=1e-12)
 y=x.copy();y[7]=Rotation.from_euler('x',.3).as_matrix();y[8]=Rotation.from_euler('x',-.2).as_matrix();ty,sy=f.geometry(y);fy=f.floors(y);assert np.allclose(fy-(ty-sy),floor-off,atol=1e-12)
 yaw=Rotation.from_euler('y',.8).as_matrix();z=y.copy();z[0]=yaw@z[0];assert np.allclose(f.floors(z),fy,atol=2e-6)
 shifted=SoleTarget105(model_path);shifted.reset(x,floor+.3,t+np.array([0.,.3,0.]));assert np.allclose(shifted.floors(y),fy+.3,atol=1e-12)
 f.reset(x,floor,t);assert f.floor==floor and f.offset0==off and np.array_equal(x,initial)
 return dict(passed=True,fixed_ground=True,geometric_height_identity=True,world_yaw_equivariance=True,vertical_translation_equivariance=True,reset_identity=True,inputs_unchanged=True)
