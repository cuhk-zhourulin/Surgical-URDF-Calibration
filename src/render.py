"""CPU depth-tested mesh projection and all-frame score. No target is read by project()."""
import numpy as np
import cv2
from types import SimpleNamespace
from cpu_mesh import rasterize
from shape import apply_shape,CAP
from actions import propagate
HW=(360,640)

class Draw:
    def __init__(self,g):
        self.parts=[];indices=[];labels=[];offset=0
        for j,(name,tri) in enumerate(g.mesh_parts):
            v,ids=np.unique(tri.reshape(-1,3),axis=0,return_inverse=True)
            indices.append(ids.reshape(-1,3)+offset)
            self.parts.append((name,v))
            labels.extend([j+1]*len(tri))
            offset+=len(v)
        self.faces=np.ascontiguousarray(np.concatenate(indices),np.int32)
        self.labels=np.array(labels,np.uint8)
        self.prev=None

    def scale(self,coeff):
        if self.prev is not None and np.array_equal(coeff,self.prev):return
        obj=SimpleNamespace(links=self.parts)
        apply_shape(obj,coeff)
        self.links=obj.links
        self.prev=coeff.copy()

    def vertices(self,pose):
        return np.concatenate([v@p[:,:3].T+p[:,3]*.001 for p,(_,v) in zip(pose,self.links)])

    def draw(self,pose,K):
        return rasterize(self.vertices(pose),self.faces,self.labels,K,HW)

def remap(K,d):
    if not np.any(d):return None
    xy=np.indices(HW,dtype=np.float32)[::-1].transpose(1,2,0).copy()
    return cv2.undistortPoints(xy.reshape(-1,1,2),K,d,P=K).reshape(*HW,2)

def validate(T,K,d,gate):
    if (T.shape!=(4,4) or not np.allclose(T[3],[0,0,0,1],rtol=0,atol=1e-7)
            or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=2e-5)
            or abs(np.linalg.det(T[:3,:3])-1)>2e-5 or not np.isfinite(T).all()):
        raise ValueError('T must be a single finite camera-from-root SE(3) matrix')
    if (K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0
            or K[0,1]!=0 or K[1,0]!=0 or not np.array_equal(K[2],[0,0,1])):
        raise ValueError('K must be 3x3 with positive focal lengths and zero skew')
    if d.shape!=(5,) or not np.isfinite(d).all():raise ValueError('expected 5 OpenCV distortion coefficients')
    if gate.shape!=HW or not np.isin(gate,[0,1]).all() or not gate.any():raise ValueError('expected one fixed sensor aperture')

def project(g,raw,T,K,d,gate,params,shape):
    validate(T,K,d,gate)
    q=propagate(raw,params,g.limits)
    mesh=Draw(g);mesh.scale(shape)
    xy=remap(K,d)
    for pose in g.poses(q,T):
        fg=mesh.draw(pose,K)[1]
        if xy is not None:fg=cv2.remap(fg,xy,None,cv2.INTER_NEAREST)
        yield (fg!=0)&(gate!=0)

def score(pred,gt):
    hit,union=np.zeros((2,len(gt)),np.int64)
    for i,(a,b) in enumerate(zip(pred,gt,strict=True)):
        hit[i]=np.count_nonzero(a&b);union[i]=np.count_nonzero(a|b)
    return hit,union,hit/np.maximum(1,union)
