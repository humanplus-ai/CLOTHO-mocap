"""Causal sole-clearance target memory; original contact selection and gain."""
import numpy as np
class PersistentClearance108:
 def __init__(self):self.reset()
 def reset(self):
  self.active=np.zeros(2,dtype=bool);self.clearance=np.zeros(2,dtype=float);self.steps=0
 def update(self,target,floors,grounded):
  out=target.copy();active=np.asarray(grounded,dtype=bool)[1:3];h=np.maximum(target[1:3,1]-floors[1:3],0.)
  entered=active&~self.active
  self.clearance[entered]=h[entered]
  self.clearance[active]*=.9
  self.clearance[~active]=0.
  for j in [0,3,4]:
   if grounded[j]:out[j,1]=target[j,1]*(1-.1)+floors[j]*.1
  out[1:3,1]=np.where(active,floors[1:3]+self.clearance,target[1:3,1])
  self.active=active.copy();self.steps+=1
  return out
def verify_synthetic():
 t=np.zeros((5,3));t[:,1]=.1;f=np.zeros(5);g=np.ones(5,dtype=bool);s=PersistentClearance108();original=t.copy()
 a=s.update(t,f,g);assert np.allclose(a[:,1],.09)
 for n in range(2,7):
  b=s.update(t,f,g);assert np.allclose(b[1:3,1],.1*.9**n)
 f2=f.copy();f2[1:3]=[.03,.04];b=s.update(t,f2,g);assert np.allclose(b[1:3,1]-f2[1:3],.1*.9**7)
 off=np.zeros(5,dtype=bool);assert np.array_equal(s.update(t,f,off),t)
 assert np.array_equal(s.update(t,f,g),a)
 s.reset();assert np.array_equal(s.update(t,f,g),a) and s.steps==1
 assert np.array_equal(t,original) and np.array_equal(f,np.zeros(5))
 x=PersistentClearance108();y=PersistentClearance108()
 for n in range(8):assert np.array_equal(x.update(t,f,g),y.update(t,f,g))
 y.update(t+1,f,off);assert x.steps==8 and y.steps==9
 return dict(passed=True,entry_parent_identity=True,clearance_decay=True,changing_geometry_identity=True,release_reentry=True,reset=True,inputs_unchanged=True,prefix_causal=True)
