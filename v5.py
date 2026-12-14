#!/usr/bin/env python3
"""URDF Calibration V5. Run python3 v5.py --help for commands."""
import argparse
import os
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
for var in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(var, '1')

import cv2
import numpy as np
from api import calibrate, load_input, synthetic, replay
from geometry import CATALOG, GENERATED, Instrument
from render import HW
cv2.setNumThreads(1)


def write_replay(a):
    # Determine the size from the actions only, without loading RGB or target masks.
    if a.actions.suffix == '.npz':
        with np.load(a.actions, allow_pickle=False) as z:
            n = len(z['raw'])
    else:
        n = len(np.load(a.actions, mmap_mode='r', allow_pickle=False))
    it = replay(a.calibration, a.actions, a.urdf_dir)
    first = next(it)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open('xb') as f:
        np.lib.format.write_array_header_1_0(f, dict(descr='|u1', fortran_order=False, shape=(n, *HW)))
        f.write(first.astype(np.uint8).tobytes())
        for pred in it:
            f.write(pred.astype(np.uint8).tobytes())
    print(f'{n} frames -> {a.out}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest='cmd')
    sub.add_parser('list', help='list bundled instruments')
    for name in ('check', 'synthetic', 'calibrate', 'replay'):
        q = sub.add_parser(name)
        q.add_argument('--urdf-dir', type=Path, default=GENERATED, help='folder containing Si_<tool>_<arm>.urdf')
        if name != 'replay':
            q.add_argument('--tool', required=name != 'check')
            q.add_argument('--arm', choices=['PSM1', 'PSM2'], required=name != 'check')
        if name != 'check':
            q.add_argument('--out', type=Path, required=True, help='new folder for calibrate, new file otherwise')
        if name == 'synthetic':
            q.add_argument('--frames', type=int, default=24)
            q.add_argument('--truth-out', type=Path, help='optional separate NPY for ground truth T')
        if name == 'calibrate':
            q.add_argument('--input', type=Path, required=True)
            q.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
            q.add_argument('--wrist-yaw-sign', type=int, choices=[1, -1], default=1)
            q.add_argument('--lock-action', action='store_true', help='keep the supplied action parameters')
            q.add_argument('--lock-shape', action='store_true', help='use the original URDF dimensions')
            q.add_argument('--lock-K', action='store_true', help='keep supplied intrinsics')
        if name == 'replay':
            q.add_argument('--calibration', type=Path, required=True)
            q.add_argument('--actions', type=Path, required=True, help='Nx7 NPY or input NPZ with raw')
    a = p.parse_args()
    if a.cmd == 'list':
        for tool, (name, zh) in CATALOG.items():
            print(tool, name, zh, 'PSM1 / PSM2')
    elif a.cmd == 'check':
        for tool in [a.tool] if a.tool else CATALOG:
            for arm in [a.arm] if a.arm else ('PSM1', 'PSM2'):
                g = Instrument(tool, arm, a.urdf_dir)
                faces = sum(len(t) for _, t in g.mesh_parts)
                print(g.path.name, 'root='+g.root, f'{faces} faces', f'jaw_max={g.limits[1,6]:.6f}', g.digest)
    elif a.cmd == 'replay':
        write_replay(a)
    elif a.cmd == 'synthetic':
        if a.truth_out and (a.truth_out.exists() or a.truth_out.resolve() == a.out.resolve()):
            raise ValueError('choose a separate new path for the reference matrix')
        truth = synthetic(Instrument(a.tool, a.arm, a.urdf_dir), a.frames, a.out)
        if a.truth_out:
            a.truth_out.parent.mkdir(parents=True, exist_ok=True)
            with a.truth_out.open('xb') as f:
                np.save(f, truth, allow_pickle=False)
        print(a.out)
    elif a.cmd == 'calibrate':
        c = load_input(Instrument(a.tool, a.arm, a.urdf_dir), a.input, a.wrist_yaw_sign,
                       a.lock_action, a.lock_shape, a.lock_K)
        r = calibrate(c, a.out, a.device)
        print(f"{r['frames']} frames | mean IoU {r['mean_iou']:.6f} | {a.out/'calibration.npz'}")


if __name__ == '__main__':
    main()
