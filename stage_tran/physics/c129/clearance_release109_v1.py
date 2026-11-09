"""Release only the added vertical clearance offset, at inherited anchor decay."""
import numpy as np
from persistent_clearance108_v1 import PersistentClearance108
class ReleasedClearance109(PersistentClearance108):
 def __init__(self,enabled=True):
  self.enabled=enabled;super().__init__()
 def reset(self):
  super().reset();self.offset=np.zeros(2,dtype=float)
 def update(self,target,floors,grounded):
  out=super().update(target,floors,grounded)
  if not self.enabled:return out
  active=np.asarray(grounded,dtype=bool)[1:3]
  base=target[1:3,1].copy();base[active]=base[active]*(1-.1)+floors[1:3][active]*.1
  self.offset[active]=(out[1:3,1]-base)[active]
  self.offset[~active]*=.75
  out[1:3,1]+=np.where(active,0.,self.offset)
  return out
def verify_synthetic():
 t=np.zeros((5,3));t[:,1]=.1;f=np.zeros(5);g=np.ones(5,bool);off=np.zeros(5,bool)
 a=PersistentClearance108();b=ReleasedClearance109(False);c=ReleasedClearance109(True)
 rng=np.random.default_rng(109)
 for _ in range(50):
  x=rng.normal(size=(5,3));floor=rng.normal(size=5);mask=rng.random(5)>.5
  assert np.array_equal(a.update(x,floor,mask),b.update(x,floor,mask))
 c.reset();a.reset()
 for _ in range(7):assert np.array_equal(a.update(t,f,g),c.update(t,f,g))
 delta=c.offset.copy();original=t.copy()
 for n in range(1,6):
  out=c.update(t,f,off);assert np.allclose(out[1:3,1],t[1:3,1]+delta*.75**n);assert np.array_equal(out[:,[0,2]],t[:,[0,2]]) and np.array_equal(out[[0,3,4]],t[[0,3,4]])
 c.reset();fresh=ReleasedClearance109();assert np.array_equal(c.update(t,f,g),fresh.update(t,f,g))
 assert np.array_equal(t,original) and np.array_equal(f,np.zeros(5))
 z=ReleasedClearance109();zero=np.zeros((5,3))
 for mask in [g,g,off,off,g]:assert np.array_equal(z.update(zero,f,mask),zero)
 return dict(passed=True,disabled_parent_bitwise=True,active_unchanged=True,release_decay=True,zero_offset_identity=True,reset=True,nonfoot_horizontal_unchanged=True,inputs_unchanged=True)
