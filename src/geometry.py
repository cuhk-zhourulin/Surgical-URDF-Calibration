"""Load one Si URDF, resolve the active and mimic joints, and render its distal links."""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
CATALOG=json.loads((ROOT/'assets/instruments.json').read_text())
GENERATED=ROOT/'assets/urdf/generated'
SUFFIXES=('roll_link','wrist_pitch_link','wrist_yaw_link','jaw_1_link','jaw_2_link')
INPUTS=('yaw','pitch','insertion','roll','wrist_pitch','wrist_yaw','jaw')

def vec(el,key,default='0 0 0'):
    values=default if el is None else el.get(key,default)
    v=np.array(values.split(),float)
    if v.shape!=(3,) or not np.isfinite(v).all():
        raise ValueError(f'invalid {key}: {values}')
    return v

def origin(el):
    T=np.eye(4)
    T[:3,:3]=Rotation.from_euler('xyz',vec(el,'rpy')).as_matrix()
    T[:3,3]=vec(el,'xyz')
    return T

@lru_cache(maxsize=32)
def triangles(path):
    if path.suffix.lower()!='.obj':
        import trimesh
        return np.asarray(trimesh.load(path,process=False,force='mesh').triangles)
    vertices=[];faces=[]
    for line in path.read_text().splitlines():
        row=line.partition('#')[0].split()
        if not row:continue
        if row[0]=='v':vertices.append(tuple(map(float,row[1:4])))
        elif row[0]=='f':
            idx=[int(v.split('/')[0]) for v in row[1:]]
            if not all(idx) or len(idx)<3:raise ValueError(f'bad face in {path}')
            idx=[j-1 if j>0 else len(vertices)+j for j in idx]
            if min(idx)<0:raise ValueError(f'bad index in {path}')
            faces.extend((idx[0],idx[j],idx[j+1]) for j in range(1,len(idx)-1))
    if not vertices or not faces:raise ValueError(f'empty OBJ {path}')
    return np.asarray(vertices,dtype=float)[np.asarray(faces)]

def joint_model(nodes,arm):
    # Resolve even nested mimics to one measured channel, in SI units.
    ids={arm+'_'+name:i for i,name in enumerate(INPUTS)}
    def resolve(name,visited=()):
        if name in visited:raise ValueError('cyclic mimic')
        node=nodes[name]
        if node.get('type')=='fixed':return -1,0.,0.
        mm=node.find('mimic')
        if mm is None:return ids[name],1.,0.
        idx,m,b=resolve(mm.get('joint'),visited+(name,))
        coeff=float(mm.get('multiplier','1'))
        return idx,m*coeff,b*coeff+float(mm.get('offset','0'))
    limits=np.array([[-np.inf]*7,[np.inf]*7])
    active=limits.copy()
    info={}
    for name,node in nodes.items():
        idx,m,b=resolve(name)
        info[name]=(idx,m,b)
        lim=node.find('limit')
        if lim is None or idx<0 or m==0:continue
        lo,hi=sorted([(float(lim.get(k,v))-b)/m for k,v in [('lower','-inf'),('upper','inf')]])
        if name in ids:active[:,idx]=lo,hi
        limits[:,idx]=max(lo,limits[0,idx]),min(hi,limits[1,idx])
    limits[0,6]=max(limits[0,6],0.)
    if (limits[0]>=limits[1]).any() or not np.isfinite(limits).all():raise ValueError('invalid joint limits')
    return info,limits,active

class Instrument:
    def __init__(self,tool,arm,urdf_dir=GENERATED):
        if arm not in ('PSM1','PSM2') or re.fullmatch('[0-9]{6}',tool) is None:
            raise ValueError('expected a six digit tool ID and PSM1 or PSM2')
        self.tool=tool; self.arm=arm
        self.path=Path(urdf_dir).resolve()/f'Si_{tool}_{arm}.urdf'
        xml=self.path.read_bytes()
        self.hashes={self.path.name:hashlib.sha256(xml).hexdigest()}
        doc=ET.fromstring(xml)
        nodes={j.get('name'):j for j in doc.findall('joint')}
        links={j.get('name'):j for j in doc.findall('link')}
        roots=set(links)-{n.find('child').get('link') for n in nodes.values()}
        if len(roots)!=1:raise ValueError('expected one URDF root')
        self.root=next(iter(roots))
        self.names=[arm+'_'+s for s in SUFFIXES]
        info,self.limits,self.active_limits=joint_model(nodes,arm)
        self.graph=[];pending=list(nodes);seen={self.root}
        while pending:
            name=next((s for s in pending if nodes[s].find('parent').get('link') in seen),None)
            if name is None:raise ValueError('disconnected URDF')
            pending.remove(name)
            j=nodes[name];kind=j.get('type')
            if kind not in ('fixed','prismatic','revolute','continuous'):raise ValueError(kind)
            par=j.find('parent').get('link');child=j.find('child').get('link')
            if child not in links or child in seen:raise ValueError(child)
            seen.add(child)
            a=vec(j.find('axis'),'xyz','1 0 0')
            if not np.linalg.norm(a):raise ValueError('zero axis')
            idx,m,b=info[name]
            self.graph.append((par,child,origin(j.find('origin')),kind,idx,a/np.linalg.norm(a),m,b))
        # Validate the topology expected by the contour derivatives.
        by_child={s[1]:s for s in self.graph}
        self.jaw_rate=[];self.slide=0.
        for i in (1,2,3,4):
            par,_,X,kind,idx,u,m,b=by_child[self.names[i]]
            if (kind!='revolute' or idx!=min(3+i,6) or not np.isclose(abs(u[2]),1)
                or (i<=2 and (par!=self.names[i-1] or not np.isclose(u[2]*m,1)))):
                raise ValueError('incompatible wrist or jaw axes, add a kinematic adapter')
            if i==1 and np.linalg.norm(X[:3,3])>1e-8:raise ValueError('pitch pivot differs from roll origin')
            if i>=3:
                self.jaw_rate.append(float(u[2]*m))
                if par!=self.names[2]:
                    parent,_,Z,op,channel,v,coeff,_=by_child[par]
                    if (parent!=self.names[2] or op!='prismatic' or channel!=6
                        or not np.allclose(Z[:3,:3],np.eye(3)) or not np.isclose(abs(v[1]),1)):
                        raise ValueError('unhandled jaw linkage')
                    self.slide=1000.*coeff*v[1]
        if by_child[self.names[3]][0]!=by_child[self.names[4]][0]:raise ValueError('asymmetric jaw drive')
        self.mesh_parts=[]
        for name in self.names:
            parts=[]
            for visual in links[name].findall('visual'):
                m=visual.find('geometry/mesh')
                if m is None:raise ValueError(f'{name} has no real mesh')
                path=(self.path.parent/m.get('filename')).resolve()
                rel=path.relative_to(self.path.parent.parent)
                self.hashes[str(rel)]=hashlib.sha256(path.read_bytes()).hexdigest()
                T=origin(visual.find('origin'))
                tri=(triangles(path)*vec(m,'scale','1 1 1'))@T[:3,:3].T+T[:3,3]
                parts.append(tri)
            v=np.concatenate(parts)
            cross=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
            v=v[np.linalg.norm(cross,axis=1)>1e-16]
            if len(v)<20 or not np.isfinite(v).all():raise ValueError('invalid visual geometry '+name)
            self.mesh_parts.append((name,v))
        self.digest=hashlib.sha256(json.dumps(self.hashes,sort_keys=True).encode()).hexdigest()
        self.pitch_extent=self.mesh_parts[1][1][:,:,0].max()*1000
        self.jaw_lengths=np.array([v[:,:,1].max() for _,v in self.mesh_parts[3:]])*1000
        if not (1.<self.pitch_extent<60. and np.all((self.jaw_lengths>1.)&(self.jaw_lengths<80.))):
            raise ValueError('unexpected mesh scale or local axes')

    def poses(self,q,T,roll_only=False):
        q=np.asarray(q,dtype=float)
        if q.ndim!=2 or q.shape[1]!=7 or np.shape(T)!=(4,4):
            raise ValueError('a single 4x4 T and N x 7 actions are required')
        transforms={self.root:T}
        for parent,child,offset,op,j,axis,m,b in self.graph:
            X=transforms[parent]@offset
            if j>=0:
                if X.ndim==2:X=np.tile(X,(len(q),1,1))
                val=axis[None,:]*(m*q[:,j]+b)[:,None]
                if op=='prismatic':X[:,:3,3]+=np.einsum('nij,nj->ni',X[:,:3,:3],val)
                else:X[:,:3,:3]=X[:,:3,:3]@Rotation.from_rotvec(val).as_matrix()
            transforms[child]=X
            if roll_only and child==self.names[0]:return X
        a=np.stack([transforms[n][:,:3] for n in self.names],axis=1)
        a[:,:,:,3]*=1000.
        return a
