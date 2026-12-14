"""Low-dimensional link size calibration. One geometry for an entire arm/clip.

All deformations are in the URDF link frame, before 3-D projection. Joint
origins, the tree, and the jaw measurements do not change. Zero is identity.
"""
import numpy as np

# shaft radius, pitch cross-section y/z, yaw housing, jaw length,
# jaw proximal x/z, jaw distal x/z. Both jaws share all size parameters.
CAP = np.log([1.18, 1.26, 1.26, 1.22, 1.13, 1.24, 1.24, 1.20, 1.20,
              1.18, 1.18, 1.18, 1.18, 1.12, 1.12])


def profile(t):
    # Two smooth interior control stations. The linear radius model
    # remains a submodel. No independently fitted vertices or frame scales.
    u = t.clip(0, 1)
    return np.maximum(0,1-np.abs(3*u-1)),np.maximum(0,1-np.abs(3*u-2))


def pitch_extent(links):
    return links[1][1][:,0].max()


def jaw_lengths(links):
    return np.array([p[:,1].max() for _,p in links[3:]])


def apply_shape(mesh, shape):
    shape = np.asarray(shape, dtype=float)
    if shape.shape != CAP.shape or not np.all(np.abs(shape)<=CAP+1e-10):
        raise ValueError('invalid shape')
    new = []
    for j,(name,v) in enumerate(mesh.links):
        p = v.copy()
        if j == 0:
            p[:, :2] *= np.exp(shape[0])
        elif j == 1:
            w = (p[:,0:1]/pitch_extent(mesh.links)).clip(0,1)
            p[:, 1:] *= np.exp(shape[1:3]+(2*w-1)*shape[13:15])
        elif j == 2:
            p *= np.exp(shape[3])
        else:
            u = (v[:,1:2]/v[:,1].max()).clip(0,1)
            p[:, 1] *= np.exp(shape[4])
            a,b = profile(u)
            scale = (1-u)*shape[5:7]+u*shape[7:9]+a*shape[9:11]+b*shape[11:13]
            p[:, [0,2]] *= np.exp(scale)
        new.append((name,p))
    mesh.links = new
