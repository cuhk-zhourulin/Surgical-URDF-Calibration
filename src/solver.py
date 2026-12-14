"""V5 shared-parameter optimization. Each normal equation is accumulated at clip level."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from actions import propagate,LO,HI
from shape import CAP
from render import project,score
rot=lambda v:Rotation.from_rotvec(v).as_matrix()
rvec=lambda R:Rotation.from_matrix(R).as_rotvec()

def initialize(c,device):
    q=propagate(c.raw,c.params,c.g.limits)
    # Evaluate distance gradients on the undistorted grid. Verification uses
    # the original distorted sensor grid and the V3 nearest-neighbour remap.
    target=c.target;gate=c.gate
    if c.d.any():
        m=cv2.initUndistortRectifyMap(c.K,c.d,None,c.K,(640,360),cv2.CV_32FC1)
        target=np.stack([cv2.remap(t,*m,cv2.INTER_NEAREST) for t in target])
        gate=cv2.remap(gate,*m,cv2.INTER_NEAREST)
    def sdf(u):
        if u.max()==0:return np.zeros_like(u,dtype=np.int16)
        d=cv2.distanceTransform(1-u,cv2.DIST_L2,5)-cv2.distanceTransform(u,cv2.DIST_L2,5)
        return np.rint(16*(d-.5*np.sign(d))).astype(np.int16)
    c.sdf=np.stack([sdf(t) for t in target])
    c.ideal_gate=gate
    c.ideal=target
    c.weight=np.clip(12000/np.maximum(100,c.target.sum((1,2),dtype=np.float64)),.18,3.)
    c.weight[~target.any(axis=(1,2))]=0.
    c.nominal=c.params.copy()
    c.nominal[1:4]=0
    c.origin=c.g.poses(q,c.T)[:,0,:,3].mean(0)*.001
    if device=="cuda":
        from gpu import Backend
    else:
        from cpu import Backend
    c.backend=Backend(c)

def tangent(c,T,p,x):
    # Frame derivatives only. The columns are 6 global SE(3) coordinates,
    # global encoder parameters, 15 shared shape values and three intrinsics.
    n=c.n;l=len(p);d=6+l
    A=np.zeros((n,28,d+18));A[:,:6,:6]=np.eye(6)
    r=x[:,0,:,3]-c.origin*1000
    A[:,:3,3:6]=np.cross(np.eye(3)[None],r[:,None]).transpose(0,2,1)
    eps=np.full(l,1e-5);eps[0]=.035
    offsets=np.clip(p+np.vstack((np.diag(eps),-np.diag(eps))),LO,HI)
    steps=np.diag(offsets[:l]-offsets[l:])
    dq=np.stack([propagate(c.raw,v,c.g.limits) for v in offsets])
    wrist=c.g.poses(dq.reshape(-1,7),T,True).reshape(2*l,n,4,4)
    V=(wrist[:l,:,:3,3]-wrist[l:,:,:3,3])*1000
    W=rvec((wrist[:l,:,:3,:3]@wrist[l:,:,:3,:3].transpose(0,1,3,2)).reshape(-1,3,3)).reshape(l,n,3)
    diff=np.concatenate([V,W,dq[:l,:,4:]-dq[l:,:,4:]],axis=2)/steps[:,None,None]
    A[:,:9,6:d]=diff.transpose(1,2,0)
    A[:,9:24,d:d+15]=np.eye(15)
    A[:,24:26,d+15]=1
    A[:,26:28,d+16:]=np.eye(2)
    return A

def camera(c,intr):
    K=c.K.copy()
    K[:2,:2]*=np.exp(intr[0]);K[:2,2]+=intr[1:]
    return K

def move(T,pivot,dt):
    d=rot(dt[3:6]);Y=T.copy()
    Y[:3,:3]=d@T[:3,:3]
    Y[:3,3]=pivot+d@(T[:3,3]-pivot)+.001*dt[:3]
    return Y

def solve(c,seed,rounds,scale,end,damping,regularize=1.):
    T,p,shape,intr=seed
    l=len(p);d=6+l
    # Frame-independent zero offsets, one action lag, one opening gain.
    units=np.r_[2.,2.,3.,.15,.15,.15,1.2,.16,.15,.15,.09,.07,3.,.035,CAP*.40,.1,8.,8.]
    bound=np.array([.30,36.,30.]) if not c.d.any() and not c.lock_K else np.zeros(3)
    lo=np.r_[LO,-CAP,-bound];hi=np.r_[HI,CAP,bound]
    lo[0],hi[0]=c.lag_range
    if c.lock_action:
        lo[:l]=hi[:l]=c.params
    if c.lock_shape:
        lo[l:l+15]=hi[l:l+15]=0.
    prior=np.r_[c.nominal,np.zeros(18)]
    prec=np.r_[.20,1.3,1.3,1.3,1.5,1.5,2.,2.,np.full(15,1.15),3.,3.,3.]/units[6:]**2*regularize
    best=-1;history=[]
    for it,sigma in enumerate(np.geomspace(scale,end,rounds)):
        q=propagate(c.raw,p,c.g.limits)
        x=c.g.poses(q,T)
        score,H=c.backend(x,camera(c,intr),shape,sigma)
        history.append(float(score))
        if score>best:
            best=score;opt=(T,p,shape,intr)
        if it+1==rounds:break
        A=tangent(c,T,p,x)
        H*=c.weight[:,None,None]/c.n
        mats=A.transpose(0,2,1)@H[:,:28,:]
        M=(mats[:,:,:28]@A).sum(0)
        g=mats[:,:,28].sum(0)
        u=np.r_[p,shape,intr]
        g[6:]+=(u-prior)*prec
        diag=np.diag_indices(len(g))
        M[diag]+=np.r_[np.zeros(6),prec]+damping*(1.0-it/rounds*.8)*M[diag]+.5/units**2
        free=np.r_[np.ones(6,bool),hi>lo]
        dx=np.zeros_like(g)
        for _ in range(len(g)):
            rhs=g+M[:,~free]@dx[~free]
            dx[free]=-np.linalg.solve(M[free][:,free],rhs[free])
            hit=((u+dx[6:]<lo)|(u+dx[6:]>hi))&free[6:]
            if not hit.any():break
            ids=6+np.flatnonzero(hit)
            dx[ids]=np.clip(u+dx[6:],lo,hi)[hit]-u[hit]
            free[ids]=False
        dx/=max(1.,np.max(abs(dx)/units))
        T=move(T,c.origin,dx[:6])
        u=np.clip(u+dx[6:],lo,hi)
        p,shape,intr=u[:l],u[l:l+15],u[l+15:]
    return best,opt,history


def fit(c,device):
    initialize(c,device)
    p=c.params.copy()
    if c.raw[:,6].max()>.15 and not c.lock_action:p[4:6]=[.14,.93]
    z=np.zeros(15);intr=np.zeros(3)
    scan={}
    trials=[p[0]] if c.lock_action else np.unique(np.r_[p[0],np.arange(np.ceil(c.lag_range[0]),c.lag_range[1]+1.e-7)])
    for lag in trials:
        p[0]=lag
        x=c.g.poses(propagate(c.raw,p,c.g.limits),c.T)
        scan[float(lag)]=float(c.backend(x,c.K,z,None)[0])
    p[0]=max(scan,key=scan.get)
    if max(scan.values())==0:
        raise ValueError('No overlap for any lag. Check T0, K, units, arm and mask identity.')
    a,b,h=solve(c,(c.T,p,z,intr),31,8,1.3,.002)
    a2,b2,h2=solve(c,b,28,2.1,.52,.00045,.4)
    # Keep one complete model for the entire clip, including the unmodified starting seed.
    candidates=[(c.T,c.params,z,intr),b,b2]
    best=-1.
    for T,params,shape,adjustment in candidates:
        args=(T,camera(c,adjustment),c.d,c.gate,params,shape)
        hit,union,values=score(project(c.g,c.raw,*args),c.target)
        if values.mean()>best:
            best=float(values.mean())
            chosen=args,hit,union,values
    return (*chosen,dict(timing=scan,iterations=h+h2))
