"""BASELINE #1 for the Rohbau3D 18-class semseg benchmark: PT-v3 VANILLA (from scratch, NO SSL).

Identical to the Concerto-large run (semseg-concerto-rohbau3d-18c-ft.py / the 0.5840 result)
in EVERY respect -- same PT-v3m2 architecture + Concerto-large channels, same 18 classes, same
site-disjoint split (val/test = sites 02/09/12), same data pipeline, same LovaszLoss+CE,
same OneCycle schedule, same TTA -- EXCEPT:
  (1) NO warm-start weight (random init) -> isolates the SSL-pretrain contribution.
  (2) NO CheckpointLoader-remap hook (nothing to load).
  (3) NO `param_dicts` lowering the backbone-block LR. In the Concerto run, keyword='block'
      matches 99% of params (222.9M/224.2M) and gets lr=0.0002 because those blocks are
      SSL-PRETRAINED. From scratch, applying 0.0002 to 99% of the net would cripple training,
      so all params train at the full base lr (the standard Pointcept from-scratch recipe).
This is the fair "how much does Concerto's SSL pretrain buy us, holding architecture fixed?"
control.
"""
_base_ = ["../_base_/default_runtime.py"]

# ---- misc (IDENTICAL to the Concerto run, EXCEPT AMP — see below) ----
batch_size = 8
num_worker = 16
mix_prob = 0.8
clip_grad = 3.0
empty_cache = False
# PRECISION = fp32 (enable_amp=False) + FLASH attention. The ONE config empirically PROVEN stable
# for the from-scratch large PT-v3m2 on Rohbau3D, after a long debug. Every mixed-precision path
# fails from random init:
#   - fp16 flash -> overflow -> NaN -> ScatterGather crash (~1h, job 6124263).
#   - bf16 flash -> stochastic NaN at a STABLE lr peak (~epoch 2, jobs 6125994/6127225 — reached
#     val mIoU 0.3234 @ epoch1 before dying, so the recipe learns; it just isn't NaN-robust).
#   - non-flash (fp32-upcast softmax, the "stable" attention) -> OOMs an 80G A100 even at patch
#     256 (jobs 6128559/6128765): the explicit attention path materializes too much.
# fp32 + flash = the sweet spot: fp32 master weights prevent the NaN; flash keeps memory bounded
# (job 6124963 trained cleanly: loss 4.06->1.59, zero NaN, zero OOM). Cost ~1.35s/iter -> ~4-day
# run (partition MaxTime=UNLIMITED; launched with -t 4-00:00:00). Warm-started Concerto avoided
# all this because its encoder kept activations well-scaled from step 0.
enable_amp = False
enable_wandb = False

# ---- model: PT-v3m2 (SAME architecture/channels as Concerto run) but RANDOM init ----
num_classes = 18
model = dict(
    type="DefaultSegmentorV2",
    num_classes=num_classes,
    backbone_out_channels=64,
    backbone=dict(
        type="PT-v3m2",
        in_channels=9,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(3, 3, 3, 12, 3),
        enc_channels=(64, 128, 256, 512, 768),
        enc_num_head=(4, 8, 16, 32, 48),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),  # = Concerto (flash makes patch 1024 fit)
        dec_depths=(2, 2, 2, 2),
        dec_channels=(64, 96, 192, 384),
        dec_num_head=(4, 6, 12, 24),
        dec_patch_size=(1024, 1024, 1024, 1024),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=True,        # flash keeps patch-1024 attention in memory; fp32 master (above) prevents the NaN
        upcast_attention=False,   # flash requires upcast_*=False (asserted in PT-v3m2)
        upcast_softmax=False,
        traceable=False,
        mask_token=False,
        enc_mode=False,
        freeze_encoder=False,
    ),
    criteria=[
        dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1),
        dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1),
    ],
    freeze_backbone=False,
)

# ---- schedule (SAME as Concerto run, but single LR -- no pretrained-block down-weighting) ----
epoch = 100
eval_epoch = 10
# LR for FROM-SCRATCH stability. The Concerto run's lr=0.002 is NOT a fair from-scratch value:
# its param_dicts put 99% of params (the pretrained blocks) at lr=2e-4, so its effective
# backbone LR was 10x lower. Replicating lr=0.002 on RANDOM init DIVERGES — job 6125799 (bf16)
# hit loss=nan at iter ~5278 while the OneCycle warmup was still climbing through lr~9e-4 (never
# even reached peak), and the NaN activations then crashed the serialized-pooling ScatterGather.
# (SpUNet reaches lr=0.002 with zero NaNs — divergence is specific to the 224M-param from-scratch
# transformer.) So: lower peak LR + longer warmup = the standard from-scratch PTv3 recipe. This
# is the FAIR "best-effort from-scratch PTv3" control; matching Concerto's exact schedule is
# impossible on random init. bf16 retained (precision was never the cause).
optimizer = dict(type="AdamW", lr=0.0006, weight_decay=0.02)
scheduler = dict(
    type="OneCycleLR",
    max_lr=0.0006,
    pct_start=0.1,          # longer warmup (was 0.05) to ease the from-scratch ramp
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=1000.0,
)
# NOTE: deliberately NO param_dicts (from-scratch -> every param at the single base lr).

# ---- dataset (BYTE-IDENTICAL to the Concerto run) ----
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

# ---- hooks: NO CheckpointLoader (random init); everything else IDENTICAL ----
hooks = [
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator"),
    dict(type="CheckpointSaver", save_freq=None),
    dict(type="PreciseEvaluator", test_last=False),
]
