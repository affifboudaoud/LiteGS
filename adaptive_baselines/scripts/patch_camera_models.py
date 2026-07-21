#!/usr/bin/env python3
"""Apply the SIMPLE_RADIAL / RADIAL loader patch to each adaptive-baseline repo.

All four repos (ControlGS, Taming-3DGS, LP-3DGS, DashGaussian) are vanilla-3DGS
forks whose readColmapCameras accepts only PINHOLE / SIMPLE_PINHOLE and asserts on
anything else. 10 of our 13 benchmark scenes use SIMPLE_RADIAL, so the stock loader
crashes on them.

This is the same edit already documented and in use in speedysplat/README.md:
accept SIMPLE_RADIAL / RADIAL with focal = params[0], dropping the radial distortion
coefficient (k ~ 2e-3, negligible), which is what LiteGS io_manager/colmap.py and
standard 3DGS preprocessing both do.

Idempotent: re-running is a no-op. Writes a .orig backup on first patch.
"""
import pathlib
import shutil
import sys

ROOT = pathlib.Path("/capstor/scratch/cscs/aboudaou/workspace/jiayi_3dgs")
REPOS = ["controlgs", "taming3dgs", "lp3dgs", "dashgaussian"]

STOCK = '''        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
'''

PATCHED = '''        if intr.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            # SIMPLE_* / *RADIAL: single focal length (params[0]); any radial
            # distortion coeffs (params[3:]) are negligible (k~2e-3) and dropped,
            # matching standard 3DGS preprocessing. See LiteGS io_manager/colmap.py.
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model in ("PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE"):
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
'''

rc = 0
for repo in REPOS:
    path = ROOT / repo / "code" / "scene" / "dataset_readers.py"
    if not path.exists():
        print(f"{repo}: MISSING {path}")
        rc = 1
        continue
    text = path.read_text()
    if PATCHED in text:
        print(f"{repo}: already patched")
        continue
    if STOCK not in text:
        print(f"{repo}: STOCK BLOCK NOT FOUND, needs manual inspection")
        rc = 1
        continue
    backup = path.with_suffix(".py.orig")
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(text.replace(STOCK, PATCHED))
    print(f"{repo}: patched (backup at {backup.name})")

sys.exit(rc)
