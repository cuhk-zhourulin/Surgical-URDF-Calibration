"""Deterministic end-to-end geometry test. No external dataset, network or weights."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v5
import numpy as np
from api import synthetic, load_input, calibrate, replay
from geometry import Instrument, CATALOG
from render import score, project


def verify(tool, arm, folder, device):
    g = Instrument(tool, arm)
    data, out = folder/'input.npz', folder/'output'
    truth = synthetic(g, 6, data)
    c = load_input(g, data)
    start = score(project(g, c.raw, c.T, c.K, c.d, c.gate, c.params, np.zeros(15)), c.target)[2].mean()
    result = calibrate(c, out, device)
    saved = out/'calibration.npz'
    with np.load(saved, allow_pickle=False) as z:
        assert z['T'].shape == (4,4) and z['params'].shape == (8,) and z['shape'].shape == (15,)
        assert z['geometry_hash'].item() == g.digest and np.isfinite(truth).all()
        model = dict(z)
    actions = folder/'actions.npy'
    np.save(actions, c.raw)
    data.unlink()
    values = score(replay(saved, actions), c.target)[2]
    assert values.mean() == result['mean_iou'] and values.mean() > max(start, .95)
    for field, value in [('T', np.stack([truth, truth])), ('geometry_hash', 'wrong')]:
        bad = folder/(field+'.npz')
        np.savez(bad, **{**model, field: value})
        try:
            next(replay(bad, actions))
        except ValueError:
            continue
        raise AssertionError('accepted invalid '+field)
    return dict(tool=tool, arm=arm, frames=c.n, initial=float(start), replay=float(values.mean()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--tool', choices=sorted(CATALOG))
    p.add_argument('--arm', choices=['PSM1','PSM2'])
    args = p.parse_args()
    for tool in [args.tool] if args.tool else CATALOG:
        for arm in [args.arm] if args.arm else ('PSM1','PSM2'):
            with tempfile.TemporaryDirectory() as tmp:
                print(json.dumps(verify(tool, arm, Path(tmp), args.device)), flush=True)
