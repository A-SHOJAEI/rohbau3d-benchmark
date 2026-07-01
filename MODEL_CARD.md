---
license: other
license_name: polyform-noncommercial-1.0.0
license_link: https://polyformproject.org/licenses/noncommercial/1.0.0/
tags:
  - point-cloud
  - semantic-segmentation
  - rohbau3d
  - construction
  - lidar
  - point-transformer-v3
  - concerto
---

# Concerto-large fine-tuned for 18-class Rohbau3D semantic segmentation

Point-Transformer-V3 (m2, Concerto-large channels) fine-tuned on Rohbau3D (18 shell-construction classes) —
the anchor model of the **first published Rohbau3D semantic-segmentation benchmark**
([`rohbau3d-benchmark`](https://github.com/<your-username>/rohbau3d-benchmark)).

## Architecture
- **PT-v3m2**, Concerto-large channels, `in_channels=9` (coord + color + normal), initialised from the
  encoder-only Concerto self-supervised weight, then supervised 18-class fine-tune. bf16.

## Training data
- **Rohbau3D** (Rauch et al., *Scientific Data* 2025, DOI 10.1038/s41597-025-05827-7; Dataverse DOI
  10.60776/ZWJFI4): terrestrial-laser-scan point clouds of shell-construction sites, 18 classes
  (ceiling/floor/wall/beam/column/staircase/… + cutouts/openings). **License: CC-BY 4.0** — obtain from the
  Dataverse; not included here.

## Verified metric
Site-disjoint held-out test (held-out **sites 02/09/12**, 87 scenes), TTA:

| | mIoU | allAcc |
|---|---|---|
| **Concerto-large (this model)** | **0.5840** | **0.9223** |
| From-scratch SpUNet (same split) | 0.5063 | — |

**→ +7.77 mIoU over a from-scratch SpUNet baseline on the identical split, and the first published Rohbau3D
segmentation number.** Structural classes (Floor / Wall / Staircase) are well above 0.8.

## Intended use
18-class structural semantic segmentation of shell-construction TLS scans; the reference model for the
Rohbau3D benchmark. Decision-support, human-reviewed.

## Limitations (read these)
- The 18-class **mean is dragged down by rare/thin classes** (Facade-Element, Parapet, Wall-Cutout) on a hard
  site-generalization split — errors concentrate there and at class boundaries (shown in the demo error maps).
- **The SSL warm-start is what makes the large transformer trainable here** — a from-scratch PT-v3 is
  NaN-fragile on this data (documented in the benchmark repo). 
- Single dataset / building-type; new sites need revalidation.

## Checkpoint
- File: `rohbau3d_concerto_18c.pth`. Format: a Pointcept checkpoint (`state_dict` keys prefixed `module.`).
  Load with the `configs/semseg-concerto-rohbau3d-18c.py` config in the benchmark repo.

## License
**PolyForm Noncommercial License 1.0.0** — free for research/teaching/noncommercial use; **commercial use by
separate license only — contact Alireza Shojaei <shojaei@vt.edu>**. The Rohbau3D dataset keeps its CC-BY 4.0
license (obtain from the Dataverse).

## Citation
Rohbau3D (Rauch et al., *Scientific Data* 2025); Point-Transformer-V3; Concerto; Pointcept. If you use the
split/protocol or this model, please also cite the `rohbau3d-benchmark` repo (the first published seg baseline).
