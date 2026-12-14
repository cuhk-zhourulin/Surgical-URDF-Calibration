"""CPU equivalent of the CUDA silhouette normal equations. Units are mm and radians."""
import numpy as np
import cv2
from render import Draw

def block(g,depth,labels,pose,K,gate,sdf,sigma,shape):
    fg=(labels>0).astype(np.uint8)
    edges=fg-cv2.erode(fg,cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))
    edges[:3]=0;edges[-3:]=0;edges[:,:3]=0;edges[:,-3:]=0
    v,u=np.where(edges&gate)
    dx=fg[v,u-1].astype(int)-fg[v,u+1]
    dy=fg[v-1,u].astype(int)-fg[v+1,u]
    ok=((dx!=0)|(dy!=0))&(gate[v+dy,u+dx]>0)
    v,u,dx,dy=[z[ok] for z in (v,u,dx,dy)]
    if not len(v):return np.zeros((29,29))
    f=np.array([1.,2.,3.,2.,1.],np.float32)
    deriv=-f*np.arange(-2,3,dtype=np.float32)
    nx=cv2.sepFilter2D(fg,cv2.CV_32F,deriv,f)[v,u]
    ny=cv2.sepFilter2D(fg,cv2.CV_32F,f,deriv)[v,u]
    norm=np.maximum(np.hypot(nx,ny),1.e-6)
    nx=nx/norm;ny=ny/norm
    delta=(sdf[v,u].astype(float)+sdf[v,u+dx]+sdf[v+dy,u]+sdf[v+dy,u+dx])/64
    link=labels[v,u]-1
    w=np.sqrt(np.where(link>=3,1.12,1.)/np.maximum(1.e-6,abs(nx)+abs(ny)))
    w[norm<.1]=0
    z=depth[v,u].astype(float)*1000
    x=u+.5*dx-K[0,2];y=v+.5*dy-K[1,2]
    points=np.c_[x*z/K[0,0],y*z/K[1,1],z]
    j=np.c_[nx*K[0,0],ny*K[1,1],-(x*nx+y*ny)]*(w/z)[:,None]
    angular=np.cross(points-pose[0,:,3],j)
    local=pose[link]
    rel=points-local[:,:,3]
    A=np.zeros((len(u),29))
    A[:,:3]=j;A[:,3:6]=angular
    A[:,6]=(link>=1)*(angular@pose[1,:,2])
    A[:,7]=(link>=2)*(np.cross(points-pose[2,:,3],j)@pose[2,:,2])
    jaw=link>=3
    rate=np.where(link==3,g.jaw_rate[0],g.jaw_rate[1])
    torque=np.einsum('ij,ij->i',np.cross(rel,j),local[:,:,2])
    A[:,8]=jaw*(rate*torque+g.slide*(j@pose[2,:,1]))
    xyz=np.einsum('ni,nij->nj',rel,local[:,:,:3])
    sx,sy,sz=(xyz*np.einsum('ni,nij->nj',j,local[:,:,:3])).T
    A[:,9]=(link==0)*(sx+sy)
    A[:,10]=(link==1)*sy;A[:,11]=(link==1)*sz
    A[:,12]=(link==2)*(sx+sy+sz)
    A[:,13]=jaw*sy
    t=np.clip(xyz[:,1]/(np.where(link==3,*g.jaw_lengths)*np.exp(shape[4])),0,1)
    for k,r in enumerate([1-t,t,np.maximum(0,1-abs(3*t-1)),np.maximum(0,1-abs(3*t-2))]):
        A[:,14+2*k]=jaw*sx*r;A[:,15+2*k]=jaw*sz*r
    a=2*np.clip(xyz[:,0]/g.pitch_extent,0,1)-1
    A[:,22:24]=A[:,10:12]*a[:,None]
    A[:,24:28]=np.c_[nx*x,ny*y,nx,ny]*w[:,None]
    A[:,28]=w*sigma*np.tanh(delta/sigma)
    return A.T@A

class Backend:
    def __init__(self,c):
        self.c=c;self.mesh=Draw(c.g)

    def __call__(self,poses,K,shape,sigma):
        c=self.c;self.mesh.scale(shape)
        H=np.empty((len(poses),29,29)) if sigma else None
        values=[]
        for i,p in enumerate(poses):
            depth,region=self.mesh.draw(p,K)
            pred=(region>0)&(c.ideal_gate>0);target=c.ideal[i]
            values.append(np.count_nonzero(pred&target)/max(1,np.count_nonzero(pred|target)))
            if sigma:H[i]=block(c.g,depth,region,p,K,c.ideal_gate,c.sdf[i],sigma,shape)
        return float(np.mean(values)),H
