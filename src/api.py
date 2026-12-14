"""Single-arm V5. Only the fitting path knows about observation masks."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
from actions import LO, HI, NAMES, propagate
from geometry import Instrument, GENERATED
from render import HW, project, validate
from solver import fit

NEUTRAL = np.array([0., 0., 0., 0., 0., 1., 0., 0.])


def binary(value, name):
    if not np.isin(value, [0, 1, 255]).all():
        raise ValueError(f'{name} requires a binary array (0, 1 or 255)')
    return np.asarray(value != 0, dtype=np.uint8)


def readings(raw, sign):
    x = np.array(raw, dtype=float, copy=True)
    if sign not in (-1, 1) or x.ndim != 2 or x.shape[1] != 7:
        raise ValueError('expected Nx7 actions and wrist yaw sign of -1 or 1')
    x[:, 5] *= sign
    return x


def load_input(g, path, wrist_sign=1, lock_action=False, lock_shape=False, lock_K=False):
    with np.load(path, allow_pickle=False) as data:
        for key in ('tool', 'arm'):
            if key in data and str(data[key].item()) != getattr(g, key):
                raise ValueError(f'{key} does not match input metadata')
        if 'geometry_hash' in data and str(data['geometry_hash'].item()) != g.digest:
            raise ValueError('URDF/mesh hash does not match input')
        raw = readings(data['raw'], wrist_sign)
        params = np.asarray(data.get('params', NEUTRAL), dtype=float)
        K = np.asarray(data['K'], dtype=float)
        T = np.asarray(data['T0'], dtype=float)
        d = np.asarray(data.get('d', np.zeros(5)), dtype=float)
        gate = binary(data.get('aperture', np.ones(HW, np.uint8)), 'aperture')
        target = binary(data['masks'], 'masks')
    validate(T, K, d, gate)
    propagate(raw, params, g.limits)
    n = len(raw)
    if n < 2 or target.shape != (n, *HW) or not target.any():
        raise ValueError('need aligned Nx7 readings and Nx360x640 nonempty mask sequence, N >= 2')
    if abs(params[0]) >= n:
        raise ValueError('initial lag must be shorter than the clip')
    lag = (max(LO[0], params[0]-9, 1-n), min(HI[0], params[0]+4, n-1))
    return SimpleNamespace(g=g, n=n, raw=raw, params=params, K=K, T=T, d=d,
                           gate=gate, target=target, lag_range=lag, lock_action=lock_action,
                           lock_shape=lock_shape, lock_K=lock_K, wrist_sign=wrist_sign)


def export(g, args, path, sign=1):
    T, K, d, gate, params, shape = args
    validate(T, K, d, gate)
    with Path(path).open('xb') as f:
        np.savez_compressed(f, T=T, K=K, d=d, aperture=gate, params=params, shape=shape,
                            tool=g.tool, arm=g.arm, wrist_sign=sign, geometry_hash=g.digest)


def replay(path, actions, urdf_dir=GENERATED):
    with np.load(path, allow_pickle=False) as z:
        g = Instrument(str(z['tool'].item()), str(z['arm'].item()), urdf_dir)
        if z['geometry_hash'].item() != g.digest:
            raise ValueError('calibration and URDF/visual mesh do not match')
        sign = z['wrist_sign'].item()
        args = [z[k] for k in ('T', 'K', 'd', 'aperture', 'params', 'shape')]
    if Path(actions).suffix == '.npz':
        with np.load(actions, allow_pickle=False) as z:
            raw = z['raw']
    else:
        raw = np.load(actions, allow_pickle=False)
    return project(g, readings(raw, sign), *args)


def calibrate(c, out, device):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    args, hit, union, values, trace = fit(c, device)
    result = dict(tool=c.g.tool, arm=c.g.arm, frames=c.n, device=device,
                  geometry_hash=c.g.digest, wrist_yaw_sign=c.wrist_sign,
                  lock_action=c.lock_action, lock_shape=c.lock_shape, lock_K=c.lock_K or bool(c.d.any()),
                  mean_iou=float(values.mean()), minimum_iou=float(values.min()),
                  frames_ge_085=int((values >= .85).sum()), empty_union=int((union == 0).sum()),
                  empty_target=int((c.target.sum((1,2)) == 0).sum()),
                  parameters=dict(zip(NAMES, args[4].tolist())), **trace)
    out.mkdir(parents=True, exist_ok=False)
    export(c.g, args, out/'calibration.npz', c.wrist_sign)
    with (out/'frames.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'intersection', 'union', 'iou'])
        writer.writerows(zip(range(c.n), hit, union, values))
    (out/'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


def synthetic(g, n, out):
    """A deterministic geometry fixture. A perturbed pose is the only pose supplied to fit."""
    if n < 4:
        raise ValueError('use at least four frames')
    t = np.arange(n) * (2*np.pi/n)
    raw = np.column_stack([.1+.015*np.cos(t), -.35+.014*np.sin(t), .17+.002*np.sin(2*t),
                           .4+.26*np.sin(t), -.15+.16*np.cos(t), .05+.12*np.sin(2*t),
                           .27+.15*np.cos(t)])
    q = propagate(raw, NEUTRAL, g.limits)
    ref = g.poses(q[:1], np.eye(4))[0, 0]
    T = np.eye(4)
    R = Rotation.from_euler('y', 1.3).as_matrix() @ ref[:, :3].T
    T[:3, :3] = R
    T[:3, 3] = [0., 0., .075] - R @ ref[:, 3] * .001
    K = np.array([[450., 0., 319.5], [0., 450., 179.5], [0., 0., 1.]])
    masks = np.stack(list(project(g, raw, T, K, np.zeros(5), np.ones(HW, np.uint8),
                                  NEUTRAL, np.zeros(15))))
    if not masks.any(axis=(1,2)).all():
        raise ValueError('synthetic camera does not see the tool in every frame')
    delta = np.eye(4)
    delta[:3, :3] = Rotation.from_rotvec([.008, -.012, .01]).as_matrix()
    delta[:3, 3] = [.0016, -.0008, .001]
    path = Path(out)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('xb') as f:
        np.savez_compressed(f, raw=raw, masks=masks, K=K, T0=delta @ T, tool=g.tool,
                            arm=g.arm, geometry_hash=g.digest)
    return T
