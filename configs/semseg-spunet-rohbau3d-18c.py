"""BASELINE #2 for the Rohbau3D 18-class semseg benchmark: SpUNet (sparse-CNN, from scratch).

The classic non-transformer point of comparison (MinkUNet-style sparse 3D U-Net). Identical to
the Concerto / vanilla-PTv3 runs in EVERY data/loss/eval/TTA respect -- same 18 classes, same
site-disjoint split (val/test = sites 02/09/12), same chunked train split, same 9-ch input
(coord+color+normal), same LovaszLoss+CE, same OneCycle/AdamW schedule, same TTA -- EXCEPT the
backbone is `SpUNet-v1m1` (Pointcept's spconv U-Net) wrapped in DefaultSegmentor (the seg head
is built into the backbone, so num_classes lives in the backbone, not a separate seg_head).

This gives the transformer-vs-CNN axis of the benchmark. From scratch (no SSL), single base LR.
"""
_base_ = ["../_base_/default_runtime.py"]

# ---- misc (IDENTICAL to the other runs) ----
batch_size = 8
num_worker = 16
mix_prob = 0.8
clip_grad = 3.0
empty_cache = False
enable_amp = True
enable_wandb = False

# ---- model: SpUNet-v1m1 sparse-CNN, DefaultSegmentor (head in backbone) ----
num_classes = 18
model = dict(
    type="DefaultSegmentor",
    backbone=dict(
        type="SpUNet-v1m1",
        in_channels=9,                       # coord(3)+color(3)+normal(3)
        num_classes=num_classes,             # head built into SpUNet
        channels=(32, 64, 128, 256, 256, 128, 96, 96),
        layers=(2, 3, 4, 6, 2, 2, 2, 2),
    ),
    criteria=[
        dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1),
        dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1),
    ],
)

# ---- schedule (SAME optimizer/scheduler as the PTv3 runs; single base LR, from scratch) ----
epoch = 100
eval_epoch = 10
optimizer = dict(type="AdamW", lr=0.002, weight_decay=0.02)
scheduler = dict(
    type="OneCycleLR",
    max_lr=0.002,
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=1000.0,
)

# ---- dataset (BYTE-IDENTICAL to the Concerto / vanilla-PTv3 runs) ----
dataset_type = "DefaultDataset"
data_root = "data/rohbau3d_pointcept"
train_split = "train_grid2mm_chunk6x6_stride3x3"
names = [
    "None", "Ceiling", "Slanted Ceiling", "Ceiling Cutout", "Floor", "Wall", "Drywall",
    "Wall Cutout", "Parapet", "Beam", "Column", "Staircase", "Window Cutout", "Window",
    "Door Rough Opening", "Facade Element", "Elevator Doors", "TGA",
]

data = dict(
    num_classes=num_classes,
    ignore_index=-1,
    names=names,
    train=dict(
        type=dataset_type,
        split=train_split,
        data_root=data_root,
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=1.0),
            dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
            dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.5),
            dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.5),
            dict(type="RandomScale", scale=[0.9, 1.1]),
            dict(type="RandomFlip", p=0.5),
            dict(type="RandomJitter", sigma=0.005, clip=0.02),
            dict(type="ElasticDistortion", distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
            dict(type="ChromaticAutoContrast", p=0.2, blend_factor=None),
            dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
            dict(type="ChromaticJitter", p=0.95, std=0.05),
            dict(type="GridSample", grid_size=0.02, hash_type="fnv", mode="train",
                 return_grid_coord=True),
            dict(type="SphereCrop", sample_rate=0.6, mode="random"),
            dict(type="SphereCrop", point_max=204800, mode="random"),
            dict(type="CenterShift", apply_z=False),
            dict(type="NormalizeColor"),
            dict(type="ToTensor"),
            dict(type="Collect", keys=("coord", "grid_coord", "segment"),
                 feat_keys=("coord", "color", "normal")),
        ],
        test_mode=False,
        loop=10,
    ),
    val=dict(
        type=dataset_type,
        split="val",
        data_root=data_root,
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="Copy", keys_dict={"segment": "origin_segment"}),
            dict(type="GridSample", grid_size=0.02, hash_type="fnv", mode="train",
                 return_grid_coord=True, return_inverse=True),
            dict(type="CenterShift", apply_z=False),
            dict(type="NormalizeColor"),
            dict(type="ToTensor"),
            dict(type="Collect",
                 keys=("coord", "grid_coord", "segment", "origin_segment", "inverse"),
                 feat_keys=("coord", "color", "normal")),
        ],
        test_mode=False,
    ),
    test=dict(
        type=dataset_type,
        split="val",
        data_root=data_root,
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="NormalizeColor"),
            dict(type="Copy", keys_dict={"segment": "origin_segment"}),
            dict(type="GridSample", grid_size=0.02, hash_type="fnv", mode="train",
                 return_inverse=True),
        ],
        test_mode=True,
        test_cfg=dict(
            voxelize=dict(type="GridSample", grid_size=0.02, hash_type="fnv", mode="test",
                          return_grid_coord=True),
            crop=None,
            post_transform=[
                dict(type="CenterShift", apply_z=False),
                dict(type="ToTensor"),
                dict(type="Collect", keys=("coord", "grid_coord", "index"),
                     feat_keys=("coord", "color", "normal")),
            ],
            aug_transform=[
                [dict(type="RandomScale", scale=[0.95, 0.95])],
                [dict(type="RandomScale", scale=[1.0, 1.0])],
                [dict(type="RandomScale", scale=[1.05, 1.05])],
                [dict(type="RandomFlip", p=1)],
            ],
        ),
    ),
)

# ---- hooks: NO CheckpointLoader (from scratch); everything else IDENTICAL ----
hooks = [
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator"),
    dict(type="CheckpointSaver", save_freq=None),
    dict(type="PreciseEvaluator", test_last=False),
]
