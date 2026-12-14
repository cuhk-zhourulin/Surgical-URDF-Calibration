"""Fixed, clip-wide action calibration. No masks, paths, frame tables or optimizer."""
import numpy as np

NAMES=('lag_frames','roll_zero_rad','pitch_zero_rad','yaw_zero_rad','opening_zero_rad',
       'opening_gain','insertion_zero_mm','base_pitch_zero_rad')
LO=np.array([-10.,-1.135,-.611,-.611,-.34,.65,-14.,-.145])
HI=np.array([  4., 1.135, .611, .611, .34,1.35,14., .145])

def propagate(raw,params,limits):
    """Output for image t uses linear interpolation of encoder readings at t+lag."""
    params=np.asarray(params,dtype=float)
    raw=np.asarray(raw,dtype=float)
    if params.shape!=(len(NAMES),) or not ((params>=LO-1e-9)&(params<=HI+1e-9)).all():
        raise ValueError('expected one bounded set of shared action parameters')
    if raw.ndim!=2 or raw.shape[1]!=7 or not np.isfinite(raw).all() or len(raw)<1:
        raise ValueError('expected ordered N x 7 measurements')
    t=np.clip(np.arange(len(raw))+params[0],0,len(raw)-1)
    i=t.astype(int)
    q=raw[i]+(raw[np.minimum(i+1,len(raw)-1)]-raw[i])*(t-i)[:,None]
    q[:,3:6]+=params[1:4]
    q[:,6]=q[:,6]*params[5]+params[4]
    q[:,2]+=params[6]*.001
    q[:,1]+=params[7]
    return np.clip(q,limits[0],limits[1])
