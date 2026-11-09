"""Physics target motion from frozen predictions, not closed-loop target differences."""
import numpy as np
def nominal_velocity104(current,previous,root_velocity,stationary_weight,dt):
 assert dt>0
 relative=np.zeros_like(current) if previous is None else (current-previous)/dt
 return (1-stationary_weight[:,None])*(root_velocity[None,:]+relative)
def anticipate_nominal104(target,velocity,dt,*,anchor=None,ground_contact=None,floor=None):
 v=velocity.copy()
 if anchor is not None:
  v[anchor,0]=0;v[anchor,2]=0
 if ground_contact is not None:v[ground_contact,1]=0
 out=target+dt*v
 if floor is not None:out[:,1]=np.maximum(out[:,1],floor)
 return out
def verify_synthetic():
 dt=1/60;p=np.arange(15,dtype=float).reshape(5,3)/10;old=p.copy();root=np.array([.4,.1,-.2]);w=np.array([0.,1.,.5,0.,.8]);rel=np.array([.02,0.,-.01])
 v=nominal_velocity104(p,p-rel*dt,root,w,dt);assert np.allclose(v,(1-w[:,None])*(root+rel))
 assert np.array_equal(nominal_velocity104(p,p,np.zeros(3),w,dt),np.zeros_like(p))
 assert np.allclose(nominal_velocity104(p,p,root,np.zeros(5),dt),np.tile(root,(5,1)))
 assert np.array_equal(v[1],np.zeros(3));assert np.array_equal(p,old)
 a=np.array([False,True,False,False,False]);g=np.array([False,False,True,False,False]);input_v=v.copy();out=anticipate_nominal104(p,v,dt,anchor=a,ground_contact=g,floor=0.)
 assert np.array_equal(out[1,[0,2]],p[1,[0,2]]) and out[2,1]==p[2,1] and np.array_equal(v,input_v)
 low=p.copy();low[:,1]=.001;down=np.zeros_like(v);down[:,1]=-1.;assert np.array_equal(anticipate_nominal104(low,down,dt,floor=0.)[:,1],np.zeros(5))
 assert np.array_equal(anticipate_nominal104(p,np.zeros_like(v),dt),p)
 return dict(passed=True,static_identity=True,constant_root_velocity=True,relative_velocity=True,stationary_zero_velocity=True,anchor_preserved=True,floor_boundary=True,inputs_unchanged=True)
