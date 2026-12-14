"""CUDA acceleration for the shared-variable solver. The final score always uses CPU FK."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cupy as cp
from shape import apply_shape

module=cp.RawModule(code=Path(__file__).with_name('contour.cu').read_text(),options=('-std=c++14',))
raster,edges,jac=[module.get_function(k) for k in ('raster','edges','jacobian')]

class Backend:
    def __init__(self,c):
        self.g=c.g
        self.sdf=cp.asarray(c.sdf,order="C")
        self.gate=cp.asarray(c.ideal_gate,order="C")
        self.obs=cp.asarray(c.ideal,dtype=cp.uint8,order="C")
        self.prev=None

    def __call__(self,poses,K,shape,sigma):
        g=self.g
        if self.prev is None or not np.array_equal(self.prev,shape):
            obj=SimpleNamespace(links=[(k,t.reshape(-1,3)) for k,t in g.mesh_parts])
            apply_shape(obj,shape)
            self.faces=cp.asarray(np.concatenate([np.c_[v.reshape(-1,9)*1000,
                         np.full(len(v)//3,i)] for i,(_,v) in enumerate(obj.links)]).astype(np.float32))
            self.prev=shape.copy()
        I,F=np.int32,np.float32
        w,h=640,360
        k=cp.asarray([K[0,0],K[1,1],K[0,2],K[1,2]],dtype=cp.float32)
        face=self.faces;batch=128
        results=[];systems=[]
        for start in range(0,len(poses),batch):
            p=cp.asarray(poses[start:start+batch].astype(np.float32))
            n=len(p);ids=cp.arange(start,start+n,dtype=cp.int32)
            z=cp.full((n,h,w),0xffffffff,dtype=cp.uint32)
            flags=cp.empty((n,h,w//32),cp.uint32)
            counts=cp.zeros((n,3),cp.int32)
            raster(((len(face)+127)//128,n),(128,),(face,I(len(face)),p,k,I(w),I(h),z))
            edges((w*h//256,n),(256,),(z,self.gate,self.obs,ids,I(w),I(h),counts,flags))
            stats=counts.get()
            if sigma:
                capacity=max(32, (int(stats[:,2].max())+31)//32*32)
                A=cp.zeros((n,capacity,29),cp.float32)
                sizes=[g.pitch_extent,*(g.jaw_lengths*np.exp(shape[4])),*g.jaw_rate,g.slide]
                jac((n,),(256,),(z,flags,p,k,self.sdf,ids,self.gate,I(w),I(h),F(sigma),
                     A,I(capacity),*map(F,sizes)))
                systems.append((A.transpose(0,2,1)@A).get().astype(float))
            results.append(stats)
        scores=np.concatenate(results)
        return float(np.mean(scores[:,0]/np.maximum(scores[:,1],1))),np.concatenate(systems) if sigma else None
