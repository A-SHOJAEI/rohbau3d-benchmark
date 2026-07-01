#!/usr/bin/env python
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Render the raw-scan -> 18-class-prediction -> error-map story for a Rohbau3D val scene.

Rohbau3D scans are multi-storey building shells, so the primary view is OBLIQUE (looking
down at ~35 deg) to reveal walls + ceilings + beams + columns in 3D (a pure top-down would
only show the ceiling). Panels:
  1 RAW SCAN     true-RGB LiDAR
  2 PREDICTION   18-class color-coded + legend
  3 GROUND TRUTH dataset labels (same palette)
  4 ERROR MAP    correct=green, wrong=red

Colors are pure lookups from the saved pred/gt arrays -- nothing hand-painted. There is no
BIM mesh for Rohbau3D (it is a semantic-seg dataset), so no overlay panel -- this scene's
value is the rich 18-class structural semantics, complementing the SLABIM scan<->BIM demo.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import open3d as o3d
import open3d.visualization.rendering as rendering

NAMES = [
    "None", "Ceiling", "Slanted Ceiling", "Ceiling Cutout", "Floor", "Wall",
    "Drywall", "Wall Cutout", "Parapet", "Beam", "Column", "Staircase",
    "Window Cutout", "Window", "Door Rough Opening", "Facade Element",
    "Elevator Doors", "TGA",
]
# 18 distinct, reasonably readable colors (tab20-ish, hand-ordered so structural classes pop)
PAL = np.array([
    [0.75, 0.75, 0.75],   # 0  None            light gray
    [0.65, 0.81, 0.89],   # 1  Ceiling         light blue
    [0.42, 0.68, 0.84],   # 2  Slanted Ceiling med blue
    [0.12, 0.47, 0.71],   # 3  Ceiling Cutout  dark blue
    [0.85, 0.73, 0.46],   # 4  Floor           tan
    [0.30, 0.45, 0.70],   # 5  Wall            slate blue
    [0.70, 0.55, 0.85],   # 6  Drywall         lavender
    [0.55, 0.30, 0.65],   # 7  Wall Cutout     purple
    [0.90, 0.80, 0.30],   # 8  Parapet         gold
    [0.95, 0.45, 0.07],   # 9  Beam            orange
    [0.85, 0.10, 0.12],   # 10 Column          red
    [0.20, 0.63, 0.17],   # 11 Staircase       green
    [0.60, 0.85, 0.40],   # 12 Window Cutout   light green
    [0.10, 0.70, 0.65],   # 13 Window          teal
    [0.95, 0.50, 0.75],   # 14 Door Rough Op.  pink
    [0.55, 0.35, 0.20],   # 15 Facade Element  brown
    [0.40, 0.20, 0.50],   # 16 Elevator Doors  dark purple
    [0.50, 0.50, 0.20],   # 17 TGA             olive
], np.float32)
OK_GREEN = np.array([0.20, 0.78, 0.25], np.float32)
ERR_RED = np.array([0.92, 0.12, 0.12], np.float32)


def make_pcd(xyz, rgb):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(np.ascontiguousarray(xyz, np.float64))
    pc.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(np.clip(rgb, 0, 1), np.float64))
    return pc


def oblique_camera(r, xyz, elev_deg=32.0, azim_deg=35.0):
    cmin, cmax = xyz.min(0), xyz.max(0)
    c = (cmin + cmax) / 2.0
    diag = float(np.linalg.norm(cmax - cmin))
    e = np.radians(elev_deg); a = np.radians(azim_deg)
    dir_ = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    eye = c + dir_ * diag * 0.95
    up = np.array([0.0, 0.0, 1.0])
    r.setup_camera(55.0, c.astype(np.float32), eye.astype(np.float32), up.astype(np.float32))


def render(xyz, rgb, w, h, ps, bg=(1, 1, 1, 1)):
    r = rendering.OffscreenRenderer(w, h)
    r.scene.set_background(list(bg))
    r.scene.scene.set_sun_light([-0.4, -0.3, -0.9], [1, 1, 1], 60000)
    r.scene.scene.enable_sun_light(True)
    mat = rendering.MaterialRecord(); mat.shader = "defaultUnlit"; mat.point_size = ps
    r.scene.add_geometry("pc", make_pcd(xyz, rgb), mat)
    oblique_camera(r, xyz)
    img = np.asarray(r.render_to_image()); del r
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out_dir", default="./outputs/rohbau3d")
    ap.add_argument("--w", type=int, default=2000)
    ap.add_argument("--h", type=int, default=1500)
    ap.add_argument("--ps", type=float, default=2.6)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    d = np.load(args.npz, allow_pickle=True)
    sc = pathlib.Path(args.npz).stem
    out_dir = pathlib.Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    coord, color = d["coord"], d["color"]
    pred, gt = d["pred"].astype(np.int64), d["gt"].astype(np.int64)

    rgb_raw = np.clip(color / 255.0 * 1.2, 0, 1)
    rgb_pred = PAL[pred]
    rgb_gt = PAL[gt]
    correct = pred == gt
    rgb_err = np.where(correct[:, None], OK_GREEN, ERR_RED)

    W, H, PS = args.w, args.h, args.ps
    print(f"[{sc}] rendering {len(coord)} pts ...", flush=True)
    imgs = {
        "1_raw_scan": render(coord, rgb_raw, W, H, PS),
        "2_prediction": render(coord, rgb_pred, W, H, PS),
        "3_ground_truth": render(coord, rgb_gt, W, H, PS),
        "4_error_map": render(coord, rgb_err, W, H, PS),
    }
    for k, im in imgs.items():
        plt.imsave(out_dir / f"{sc}_{k}.png", im)

    summ = json.load(open(out_dir / "infer_summary.json"))["scenes"].get(sc, {})
    miou = summ.get("miou_present"); acc = summ.get("allAcc")
    present_ids = sorted({int(x) for x in np.unique(np.concatenate([pred, gt]))})

    titles = {"1_raw_scan": "1. Raw LiDAR scan (RGB)",
              "2_prediction": "2. Prediction (18-class structural)",
              "3_ground_truth": "3. Ground truth (Rohbau3D labels)",
              "4_error_map": "4. Error map (green=correct, red=wrong)"}
    order = ["1_raw_scan", "2_prediction", "3_ground_truth", "4_error_map"]
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    for ax, k in zip(axes.ravel(), order):
        ax.imshow(imgs[k]); ax.set_title(titles[k], fontsize=15, fontweight="bold"); ax.axis("off")
    legend = [Patch(facecolor=PAL[i], label=NAMES[i]) for i in present_ids]
    legend += [Patch(facecolor=OK_GREEN, label="correct"), Patch(facecolor=ERR_RED, label="wrong")]
    fig.legend(handles=legend, loc="lower center", ncol=min(7, len(legend)), fontsize=12,
               frameon=False, bbox_to_anchor=(0.5, 0.005))
    sub = f"Rohbau3D {sc}  |  Concerto-large PT-v3m2, 18-class shell-construction semantics"
    if miou is not None:
        sub += f"  |  per-scene present-class mIoU {miou:.3f}, allAcc {acc:.3f}  (benchmark TTA mIoU 0.5840)"
    fig.suptitle(sub, fontsize=15, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.05, 1, 0.97])
    fig.savefig(out_dir / f"{sc}_contact_sheet.png", dpi=115, bbox_inches="tight")
    plt.close(fig)
    print(f"[{sc}] wrote contact sheet (mIoU {miou:.3f})", flush=True)


if __name__ == "__main__":
    main()
