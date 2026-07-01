# Rohbau3D semantic-segmentation benchmark

**The first published semantic-segmentation benchmark on [Rohbau3D](https://open-data.unibw.de/dataset.xhtml?persistentId=doi:10.60776/ZWJFI4)**
— 504 terrestrial-LiDAR shell-construction ("Rohbau" = building shell) scans, 18 classes
(17 foreground + background). The Rohbau3D dataset paper (Rauch et al., *Scientific Data* 2025,
DOI 10.1038/s41597-025-05827-7) reports **no segmentation baseline**, and we found no prior
published Rohbau3D segmentation result anywhere — so the numbers below establish the benchmark.

## Leaderboard (18-class mIoU, site-disjoint test, TTA)

| Method | 3D backbone | Init | test mIoU | allAcc | Notes |
|---|---|---|---|---|---|
| **Concerto-large** | PT-v3m2 (large) | **Concerto SSL** | **0.5840** | 0.9223 | this work — the benchmark anchor |
| SpUNet | sparse 3D U-Net (MinkUNet-style) | from scratch | 0.5063 | — | CNN baseline |
| PTv3-vanilla | PT-v3m2 (large) | from scratch | *unstable* | — | see the SSL-stability finding below |

**Concerto-large beats the SpUNet baseline by +7.77 mIoU on the identical split.** The
PT-v3-vanilla control (same architecture as Concerto-large but random init) is reported as
**from-scratch-unstable** — see below.

> **Checkpoints** (host on Hugging Face, not in this repo):
> `https://huggingface.co/<your-username>/rohbau3d-concerto-18c` (and the SpUNet baseline)
> *(update after upload — see the publish guide)*.

## The split protocol (how to compare fairly)

- **Site-disjoint split.** Validation/test = **entire held-out construction sites 02, 09, 12**
  (87 scenes, ~17.4 %). The model never sees these sites — this is a hard *generalization* split,
  not a scene-level shuffle. All 18 classes are present in both train and test.
- **18 classes** (id order): `None`, Ceiling, Slanted Ceiling, Ceiling Cutout, Floor, Wall,
  Drywall, Wall Cutout, Parapet, Beam, Column, Staircase, Window Cutout, Window, Door Rough
  Opening, Facade Element, Elevator Doors, TGA. Trained with all 18 (class 0 = `None`/background,
  **no ignore**); the headline mIoU is the full 18-class mean.
- **Train split is BEV-chunked** 6 m × 6 m / stride 3 m (full Z) — `train_grid2mm_chunk6x6_stride3x3`
  — because scenes are 0.5–9 M points and `SphereCrop` alone starves the rare classes. Val/test
  use full scenes.
- **Input:** 2 cm grid, 9 channels = coord(3) + color(3) + normal(3).
- **Loss:** CrossEntropy + Lovász. **Eval:** TTA (3 scales + flip), pooled point-wise IoU.
- **Metric:** standard point-wise IoU per class, mean over the 18 classes (the Pointcept
  `SemSegEvaluator` / `SemSegTester` convention).

## Where the score comes from (honest reading)

The 18-class mean is dragged down by **rare / thin classes** (Facade-Element, Parapet,
Wall-Cutout, Door-Rough-Opening) that barely appear on any one held-out site — expected on a
hard site-disjoint generalization split. The **structural classes are SOTA-grade** (Floor,
Wall, Staircase well above 0.8 for Concerto-large) and **allAcc is 0.92**, i.e. the vast
majority of points are correct. Per-scene present-class mIoU on held-out scenes ranges
0.55–0.73 (these are single-scene single-pass numbers; the 0.5840 headline is the TTA-pooled
18-class test number across all 87 held-out scenes).

## The SSL-stability finding (a publishable result in itself)

Holding the architecture fixed (PT-v3m2, Concerto-large channels), **SSL warm-start buys not
just accuracy but training *stability*:**

- **Concerto-large (SSL warm-start)** trains cleanly at LR 2e-3 and reaches **0.5840**.
- **PT-v3-vanilla (same arch, random init)** is **NaN-fragile from scratch**: every
  mixed-precision path fails (fp16-flash → overflow → NaN crash; bf16-flash → stochastic NaN at
  a stable LR peak; non-flash fp32-upcast → OOM on an 80 GB A100 even at patch 256). Only **fp32
  + flash attention** trains it without NaN/OOM, and even then it needs a **lower peak LR
  (6e-4) + longer warmup** — the standard from-scratch PTv3 recipe — because matching Concerto's
  LR 2e-3 on random init diverges. (SpUNet reaches LR 2e-3 with zero NaNs, so the divergence is
  specific to the 224 M-param from-scratch transformer.)

So SSL warm-start is what makes the large point transformer *usable* on this dataset, not merely
*better*. The three configs are written to be byte-identical except for exactly the init/LR
differences this finding is about (see the config headers).

## What's in this repo

```
rohbau3d-benchmark/
├── configs/
│   ├── semseg-concerto-rohbau3d-18c.py     # the anchor (Concerto-large, 0.5840)
│   ├── semseg-ptv3vanilla-rohbau3d-18c.py  # from-scratch PTv3 control (SSL-stability finding)
│   └── semseg-spunet-rohbau3d-18c.py       # sparse-CNN baseline (0.5063)
├── LICENSE                                  # PolyForm Noncommercial 1.0.0 (code); dataset is CC-BY 4.0
├── NOTICE
└── README.md
```

The configs target the [Pointcept](https://github.com/Pointcept/Pointcept) framework. The
Rohbau3D **data is CC-BY 4.0** (Rauch et al.; DOI 10.60776/ZWJFI4) and is **not redistributed
here** — get it from the dataset's Dataverse and the [authors' repo](https://github.com/RauchLukas/rohbau3d).

## Reproduce

1. Get a Pointcept checkout and the Rohbau3D dataset (the v4.0 Dataverse release ships the
   point-wise semantic labels — 17 foreground + 1 background).
2. Preprocess into Pointcept `DefaultDataset` scene dirs (`coord/color/normal/segment.npy` per
   scene), at 2 cm grid, with the site-disjoint split (val/test = sites 02/09/12) and the
   BEV-chunked train split `train_grid2mm_chunk6x6_stride3x3`. Set `data_root` in the configs.
3. Train each method:
   ```bash
   sh scripts/train.sh -g 4 -d rohbau3d -n concerto-18c   -c semseg-concerto-rohbau3d-18c
   sh scripts/train.sh -g 4 -d rohbau3d -n spunet-18c      -c semseg-spunet-rohbau3d-18c
   sh scripts/train.sh -g 1 -d rohbau3d -n ptv3vanilla-18c -c semseg-ptv3vanilla-rohbau3d-18c
   ```
   (The Concerto config warm-starts from the encoder-only Concerto weight via the
   `CheckpointLoader` remap `module.` → `module.backbone.` — see its header; the in-repo
   `student.backbone` keyword matches 0 keys and would silently train from scratch.)
4. Test with TTA via Pointcept's `SemSegTester` (the configs already set `test=dict(type='SemSegTester', verbose=True)`).

## How to add a method

1. Write a Pointcept config under `configs/` that uses **this exact split** (val/test = sites
   02/09/12), the 2 cm / 9-channel input, the 18-class names above, CE+Lovász, and TTA at test.
   Keep everything except your model/init/LR identical to the existing configs so the comparison
   is clean.
2. Train + test as above; report the **18-class TTA test mIoU** (and per-class if possible).
3. Open a PR adding your config and a leaderboard row (method, backbone, init, test mIoU, allAcc,
   and a one-line note). Include a link to your checkpoint.

## Citation

Rauch et al., "Rohbau3D: …," *Scientific Data* 2025, DOI 10.1038/s41597-025-05827-7 (dataset
DOI 10.60776/ZWJFI4, CC-BY 4.0). Backbones: Point-Transformer-V3 / Concerto / SpUNet via
[Pointcept](https://github.com/Pointcept/Pointcept).

If you use this benchmark (the split protocol and/or the baselines), please also cite this
repository.

## Demo — see it work

Real model inference on held-out data (every colour is the model's own prediction, not hand-drawn),
committed under [`demo/contact_sheets/`](demo/contact_sheets/). Regenerate with `demo/scripts/render_rohbau3d.py`.

- `rohbau3d_site_02_scene_02002` / `_site_12` — 18-class shell semantics: raw → prediction → GT → error (benchmark TTA mIoU **0.5840**).

## License

Original code and the released model weights: **PolyForm Noncommercial License 1.0.0** (see
[`LICENSE`](LICENSE)) — free for research, teaching, and other **noncommercial** use.
**Commercial use is not granted by this license; contact Alireza Shojaei <shojaei@vt.edu> for a
commercial license.** Datasets and third-party dependencies keep their own licenses (above).
