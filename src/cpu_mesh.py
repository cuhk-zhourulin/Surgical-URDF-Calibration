"""Small CPU triangle renderer with OpenCV pixel centers and link regions."""

import ctypes
from functools import lru_cache
import operator
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def _renderer():
    # Per-process private build, independent of the current working directory.
    # POSIX keeps the loaded library mapped after cleanup of the temp directory.
    source = Path(__file__).resolve().with_name("raster.cpp")
    flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    with tempfile.TemporaryDirectory(prefix="urdf_raster_") as work:
        library = Path(work) / "raster.so"
        subprocess.run(["c++", "-std=c++11", "-O3", "-fPIC", flag,
                        str(source), "-o", str(library)], check=True)
        render = ctypes.CDLL(str(library)).rasterize
    def array(dtype, dim):
        return np.ctypeslib.ndpointer(dtype, ndim=dim, flags=("C_CONTIGUOUS", "ALIGNED"))
    render.argtypes = [array(np.float64, 2), array(np.int32, 2), array(np.uint8, 1),
                       array(np.float64, 2), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       array(np.float32, 2), array(np.uint8, 2)]
    render.restype = None
    return render


def rasterize(vertices, faces, face_regions, K, hw):
    """Return camera Z in meters (float32, inf outside) and region IDs (uint8).

    Vertex positions are in camera coordinates, in meters. K maps to integer
    pixel centers. Regions are 0 background, 1 shaft, 2 pitch, 3 yaw, 4 and 5 jaws.
    Face indices must be zero-based. The near clipping distance is 1 mm.
    """
    vertices = np.require(vertices, dtype=np.float64, requirements=["C", "A"])
    faces = np.asarray(faces)
    labels = np.asarray(face_regions)
    K = np.require(K, dtype=np.float64, requirements=["C", "A"])
    h, w = map(operator.index, hw)
    limit = np.iinfo(np.int32).max
    if min(h, w) <= 0 or max(h, w) > limit:
        raise ValueError("Expected positive 32-bit image dimensions")
    if (K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0
            or not np.array_equal(K[2], (0, 0, 1))):
        raise ValueError("Expected a finite 3x3 pinhole matrix")
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) > limit
            or not np.isfinite(vertices).all()):
        raise ValueError("Expected finite Vx3 vertices")
    if (faces.ndim != 2 or faces.shape[1] != 3 or len(faces) > limit
            or (faces.size and (faces.dtype.kind not in "iu" or faces.min() < 0
                                or faces.max() >= len(vertices)))):
        raise ValueError("Expected Fx3 integer indices within the vertex array")
    if (labels.shape != (len(faces),) or
            (labels.size and (labels.dtype.kind not in "iu" or labels.min() < 1
                              or labels.max() > 5))):
        raise ValueError("Expected one integer region in [1,5] per face")
    depth = np.full((h, w), np.inf, np.float32)
    regions = np.zeros((h, w), np.uint8)
    if faces.size:
        _renderer()(vertices, np.require(faces, dtype=np.int32, requirements=["C", "A"]),
                    np.require(labels, dtype=np.uint8, requirements=["C", "A"]),
                    K, len(faces), h, w, depth, regions)
    return depth, regions
