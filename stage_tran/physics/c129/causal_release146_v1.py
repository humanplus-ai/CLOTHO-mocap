"""Causal output foot correction. No labels, future frames, or neural inference."""
import numpy as np
def joints(pose,rest,parent):
    g=np.empty((24,3,3));x=np.zeros((24,3));g[0]=pose[0]
    for j in range(1,24):
        p=int(parent[j]);g[j]=g[p]@pose[j];x[j]=x[p]+g[p]@(rest[j]-rest[p])
    return g,x
def align(a,b):
    a=a/np.linalg.norm(a);b=b/np.linalg.norm(b);v=np.cross(a,b);c=float(np.clip(a@b,-1,1));s=float(np.linalg.norm(v))
    if s<1e-12:
        if c>0:return np.eye(3)
        axis=np.eye(3)[np.argmin(abs(a))];axis=np.cross(a,axis);axis/=np.linalg.norm(axis);return 2*np.outer(axis,axis)-np.eye(3)
    v/=s;K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
    return np.eye(3)+s*K+(1-c)*(K@K)
def solve_leg(pose,rest,parent,side,offset):
    out=pose.copy();hip,knee,ankle=(1,4,7) if side==0 else (2,5,8);g,x=joints(pose,rest,parent);h=x[hip];k=x[knee];a=x[ankle];target=a+offset
    dvec=target-h;d=float(np.linalg.norm(dvec));l1=float(np.linalg.norm(k-h));l2=float(np.linalg.norm(a-k));degenerate=d<1e-10
    if degenerate:dvec=a-h;d=float(np.linalg.norm(dvec))
    if d<1e-10:dvec=np.array([0.,-1.,0.]);d=1.
    u=dvec/d;clamped=float(np.clip(d,abs(l1-l2)+1e-6,l1+l2-1e-6));limited=abs(clamped-d)>1e-12;target=h+clamped*u
    pole=(k-h)-u*float((k-h)@u);pn=float(np.linalg.norm(pole))
    if pn<1e-10:
        axis=np.eye(3)[np.argmin(abs(u))];pole=axis-u*(axis@u);pn=float(np.linalg.norm(pole));degenerate=True
    pole/=pn;along=(l1*l1-l2*l2+clamped*clamped)/(2*clamped);height=np.sqrt(max(l1*l1-along*along,0));newk=h+along*u+height*pole
    r1=align(k-h,newk-h);newhip=r1@g[hip];r2=align(r1@(a-k),target-newk);newknee=r2@r1@g[knee]
    out[hip]=np.linalg.solve(g[parent[hip]],newhip);out[knee]=np.linalg.solve(newhip,newknee);out[ankle]=np.linalg.solve(newknee,g[ankle])
    return out,dict(reach_limited=limited,degenerate=degenerate,target_ankle=target,ankle_world_rotation=g[ankle])
class CausalRelease146:
    def __init__(self,rest,parent,enabled=True,max_offset=.1,release_decay=.75,preserve_residual=True,two_pole_release=True):
        self.rest=np.asarray(rest,dtype=float).copy();self.parent=np.asarray(parent,dtype=int).copy();self.enabled=enabled;self.max_offset=float(max_offset);self.release_decay=float(release_decay);self.preserve_residual=bool(preserve_residual);self.two_pole_release=bool(two_pole_release);self.reset()
    def reset(self):
        self.active=np.zeros(2,dtype=bool);self.anchor=np.zeros((2,2));self.offset=np.zeros((2,2));self.frames=0;self.release_state=np.zeros((2,2))
    def step(self,pose,translation,contact,probability,reset=False):
        if reset:self.reset()
        src=np.asarray(pose);out=src.astype(float).copy();_,j=joints(out,self.rest,self.parent);world=j+np.asarray(translation);toe=world[[10,11]];active=np.asarray(contact,dtype=bool)[1:3]&(np.asarray(probability)[1:3]>.8)
        info=dict(active=active.copy(),entered=active&~self.active,correction=np.zeros((2,2)),clipped=np.zeros(2,dtype=bool),reach_limited=np.zeros(2,dtype=bool),degenerate=np.zeros(2,dtype=bool),target_toe=toe.copy())
        if not self.enabled:return src.copy(),info
        for side in range(2):
            if active[side]:
                if not self.active[side]:self.anchor[side]=toe[side,[0,2]]+(self.offset[side] if self.preserve_residual else 0.)
                self.offset[side]=self.anchor[side]-toe[side,[0,2]]
            else:
                if self.two_pole_release:
                    self.release_state[side]*=self.release_decay
                    self.offset[side]=self.release_decay*self.offset[side]+(1-self.release_decay)*self.release_state[side]
                else:self.offset[side]*=self.release_decay
            shift=self.offset[side].copy();norm=float(np.linalg.norm(shift))
            if norm>self.max_offset:shift*=self.max_offset/norm;info['clipped'][side]=True
            self.offset[side]=shift.copy()
            if active[side]:self.release_state[side]=shift.copy()
            info['correction'][side]=shift
            if np.linalg.norm(shift)<1e-12:continue
            delta=np.array([shift[0],0.,shift[1]]);out,check=solve_leg(out,self.rest,self.parent,side,delta);info['reach_limited'][side]=check['reach_limited'];info['degenerate'][side]=check['degenerate']
            info['target_toe'][side]=toe[side]+delta
        self.active=active.copy();self.frames+=1
        return out.astype(src.dtype),info
