#!/usr/bin/env python
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""scan->semantics demo: forward-only inference of the Concerto-large 18-class Rohbau3D model
(the M4 first-mover, TTA mIoU 0.5840 on the held-out sites 02/09/12) on local val scenes.

Rohbau3D is a SEMANTIC-SEGMENTATION dataset (terrestrial-LiDAR shell-construction scans);
it ships NO BIM mesh, so the demo story here is raw-scan -> 18-class structural prediction
-> per-point error map vs the dataset's own labels. This complements the SLABIM scan<->BIM
overlay with much richer structural semantics (wall/floor/ceiling/beam/column/staircase/
window/door-rough-opening/...).

The model is built from a self-contained arch dict (identical to the ARC training config but
without its unresolvable _base_/data_root paths), then the encoder+decoder+head are loaded
from the pulled checkpoint with the same module.-> strip used everywhere in this campaign.
Feature assembly = [center-shifted coord, color/255, normal] (in_channels 9), grid 2cm --
exactly the trained test pipeline. Tiled in XY with a halo so big scans fit the 24GB 4090.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

NAMES = [
    "None", "Ceiling", "Slanted Ceiling", "Ceiling Cutout", "Floor", "Wall",
    "Drywall", "Wall Cutout", "Parapet", "Beam", "Column", "Staircase",
    "Window Cutout", "Window", "Door Rough Opening", "Facade Element",
    "Elevator Doors", "TGA",
]

MODEL_CFG = dict(
    type="DefaultSegmentorV2",
    num_classes=18,
    backbone_out_channels=64,
    backbone=dict(
        type="PT-v3m2", in_channels=9,
        order=("z", "z-trans", "hilbert", "hilbert-trans"), stride=(2, 2, 2, 2),
        enc_depths=(3, 3, 3, 12, 3), enc_channels=(64, 128, 256, 512, 768),
        enc_num_head=(4, 8, 16, 32, 48), enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        dec_depths=(2, 2, 2, 2), dec_channels=(64, 96, 192, 384),
        dec_num_head=(4, 6, 12, 24), dec_patch_size=(1024, 1024, 1024, 1024),
        mlp_ratio=4, qkv_bias=True, qk_scale=None, attn_drop=0.0, proj_drop=0.0,
        drop_path=0.3, shuffle_orders=True, pre_norm=True, enable_rpe=False,
        enable_flash=True, upcast_attention=False, upcast_softmax=False,
        traceable=False, mask_token=False, enc_mode=False, freeze_encoder=False,
    ),
    criteria=[dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1)],
)


def load_model(pointcept_root, ckpt, device="cuda"):
    sys.path.insert(0, pointcept_root)
    from pointcept.models import build_model
    model = build_model(MODEL_CFG)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"[ckpt] loaded {len(sd)} keys; missing={len(miss)} unexpected={len(unexp)} "
          f"(stored best_metric={ck.get('best_metric_value')})", flush=True)
    assert len(miss) == 0 and len(unexp) == 0, "checkpoint/key mismatch -- aborting"
    return model.to(device).eval()


@torch.no_grad()
def _infer_block(model, c_block, cc_block, nn_block, device, grid):
    key = np.floor(c_block / grid).astype(np.int64); key -= key.min(0)
    _, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    gc = c_block[idx].copy()
    gc[:, 0] -= (gc[:, 0].min() + gc[:, 0].max()) / 2
    gc[:, 1] -= (gc[:, 1].min() + gc[:, 1].max()) / 2
    cc = np.ascontiguousarray(cc_block[idx], np.float32)
    if cc.max() > 1.5:
        cc = cc / 255.0
    nn = np.ascontiguousarray(nn_block[idx], np.float32)
    feat = np.concatenate([gc, cc, nn], 1).astype(np.float32)
    gco = np.floor(gc / grid).astype(np.int64); gco -= gco.min(0)
    data = dict(coord=torch.from_numpy(gc.astype(np.float32)).to(device),
                grid_coord=torch.from_numpy(gco).to(device),
                feat=torch.from_numpy(feat).to(device),
                offset=torch.tensor([len(gc)], dtype=torch.long, device=device))
    out = model(data)
    logits = out["seg_logits"] if isinstance(out, dict) else out
    return logits.argmax(1).cpu().numpy()[inv]


@torch.no_grad()
def infer(model, pts, col, nrm, device="cuda", grid=0.02, tile=18.0, halo=4.0, max_pts=900_000):
    c = np.ascontiguousarray(pts, np.float32).copy()
    xmin, ymin, zmin = c.min(0); xmax, ymax, _ = c.max(0)
    c -= np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, zmin], np.float32)
    key = np.floor(c / grid).astype(np.int64); key -= key.min(0)
    if len(np.unique(key, axis=0)) <= max_pts:
        return _infer_block(model, c, col, nrm, device, grid)
    out = np.full(len(c), -1, np.int64)
    mn = c[:, :2].min(0); mx = c[:, :2].max(0)
    for cx in np.arange(mn[0], mx[0] + 1e-3, tile):
        for cy in np.arange(mn[1], mx[1] + 1e-3, tile):
            core = ((c[:, 0] >= cx) & (c[:, 0] < cx + tile) &
                    (c[:, 1] >= cy) & (c[:, 1] < cy + tile))
            if core.sum() == 0:
                continue
            blk = ((c[:, 0] >= cx - halo) & (c[:, 0] < cx + tile + halo) &
                   (c[:, 1] >= cy - halo) & (c[:, 1] < cy + tile + halo))
            bidx = np.where(blk)[0]
            lab = _infer_block(model, c[bidx], col[bidx], nrm[bidx], device, grid)
            cib = core[bidx]
            out[bidx[cib]] = lab[cib]
            torch.cuda.empty_cache()
    assert (out >= 0).all(), f"{int((out < 0).sum())} pts unpredicted"
    return out


def load_scene(scene_dir):
    sd = pathlib.Path(scene_dir)
    coord = np.load(sd / "coord.npy").astype(np.float32)
    color = np.load(sd / "color.npy").astype(np.float32)
    normal = np.load(sd / "normal.npy").astype(np.float32)
    seg = np.load(sd / "segment.npy").astype(np.int64)
    return coord, color, normal, seg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pointcept_root", required=True, help="path to a Pointcept checkout")
    ap.add_argument("--ckpt", required=True, help="Rohbau3D model_best.pth (from Hugging Face)")
    ap.add_argument("--scenes_dir", required=True,
                    help="dir of Rohbau3D val scene dirs (each with coord/color/normal/segment.npy)")
    ap.add_argument("--scenes", default="", help="comma list of scene names; empty = all in dir")
    ap.add_argument("--out_dir", default="./outputs/rohbau3d")
    ap.add_argument("--tile", type=float, default=18.0)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    sdir = pathlib.Path(args.scenes_dir)
    scenes = ([s.strip() for s in args.scenes.split(",") if s.strip()]
              or sorted(p.name for p in sdir.iterdir() if p.is_dir()))
    model = load_model(args.pointcept_root, args.ckpt)

    summary = dict(model="Concerto-large PT-v3m2, 18-class, M4 Rohbau3D (TTA test mIoU 0.5840)",
                   scenes={})
    for sc in scenes:
        t0 = time.time()
        coord, color, normal, seg = load_scene(sdir / sc)
        pred = infer(model, coord, color, normal, tile=args.tile)
        # per-scene IoU vs the dataset labels (single-scene, no TTA -> intrinsic per-scene)
        present = np.unique(np.concatenate([seg, pred]))
        cm = np.zeros((18, 18), np.int64)
        for a in range(18):
            ga = seg == a
            if not ga.any():
                continue
            for b in range(18):
                cm[a, b] = int((ga & (pred == b)).sum())
        iou = {}
        for c in range(18):
            tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
            denom = tp + fp + fn
            if denom and (seg == c).any():
                iou[NAMES[c]] = float(tp / denom)
        miou = float(np.mean(list(iou.values()))) if iou else None
        acc = float((pred == seg).mean())
        np.savez_compressed(out_dir / f"{sc}.npz",
                            coord=coord.astype(np.float32), color=color.astype(np.float32),
                            normal=normal.astype(np.float32),
                            pred=pred.astype(np.int8), gt=seg.astype(np.int8),
                            names=np.array(NAMES))
        dt = time.time() - t0
        summary["scenes"][sc] = dict(n=int(len(coord)), miou_present=miou, allAcc=acc,
                                     iou=iou, classes_present=[NAMES[i] for i in present if i >= 0],
                                     seconds=round(dt, 1))
        print(f"[{sc}] n={len(coord)} present-mIoU={miou:.4f} allAcc={acc:.4f} ({dt:.0f}s)", flush=True)

    with open(out_dir / "infer_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nwrote", out_dir / "infer_summary.json")


if __name__ == "__main__":
    main()
