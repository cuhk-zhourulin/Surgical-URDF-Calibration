"""Blend the visible URDF silhouette over a synchronized video at 50% opacity."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v5
import cv2
import numpy as np
from api import replay
from geometry import GENERATED
from render import HW


def overlay(a):
    if a.out.exists() or a.out.suffix.lower() != '.mp4':
        raise ValueError('choose a new MP4 output')
    cap = cv2.VideoCapture(str(a.video))
    writer = None
    try:
        if not cap.isOpened():
            raise ValueError(f'cannot open {a.video}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError('missing video frame rate')
        a.out.parent.mkdir(parents=True, exist_ok=True)
        for i, mask in enumerate(replay(a.calibration, a.actions, a.urdf_dir)):
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f'video too short, missing frame {i}')
            h, w = bgr.shape[:2]
            if h*HW[1] != w*HW[0]:
                raise ValueError('supply the same 16:9 field of view used to calibrate')
            if writer is None:
                writer = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                if not writer.isOpened():
                    raise ValueError('OpenCV could not open the MP4 encoder')
            visible = cv2.resize(mask.astype(np.uint8), (w,h), interpolation=cv2.INTER_NEAREST) > 0
            bgr[visible] = ((bgr[visible].astype(np.uint16) + [215, 230, 0]) // 2).astype(np.uint8)
            writer.write(bgr)
        if cap.read()[0]:
            raise ValueError('video has extra frames, check alignment with actions')
    except BaseException:
        if writer is not None:
            writer.release()
            a.out.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    print(f'{i+1} frames -> {a.out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('calibration','actions','video','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--urdf-dir', type=Path, default=GENERATED)
    overlay(parser.parse_args())
