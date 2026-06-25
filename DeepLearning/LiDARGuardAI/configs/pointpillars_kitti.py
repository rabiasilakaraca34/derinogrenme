# ==============================================================================
# LiDARGuard AI — PointPillars Configuration (KITTI 3-class)
# Model : hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class
# Source: MMDetection3D official config (adapted for inference-only usage)
#
# Architecture overview:
#   PillarFeatureNet  →  PointPillarsScatter  →  SECOND Backbone
#   →  SECONDFPN Neck  →  Anchor3DHead
# ==============================================================================

# ── Point Cloud Range & Voxel Parameters ──────────────────────────────────────
# Range: [x_min, y_min, z_min, x_max, y_max, z_max] in meters
# Covers the KITTI front-camera FOV (0–70 m forward, ±40 m lateral, ±4 m height)
point_cloud_range = [0, -39.68, -3, 69.12, 39.68, 1]

# Each pillar spans 0.16 m × 0.16 m in X/Y; height spans the full z range (4 m)
# This yields a pseudo-image of shape: [432 × 496] pillars
voxel_size = [0.16, 0.16, 4]

# Class definitions (must match checkpoint training order)
class_names = ['Pedestrian', 'Cyclist', 'Car']

# ── Input Pipeline ─────────────────────────────────────────────────────────────
input_modality = dict(use_lidar=True, use_camera=False)

# ── Model Definition ───────────────────────────────────────────────────────────
model = dict(
    type='VoxelNet',

    # Step 1: Voxelization — scatter points into fixed-size pillars
    pts_voxel_layer=dict(
        max_num_points=32,              # max points per pillar
        point_cloud_range=point_cloud_range,
        voxel_size=voxel_size,
        max_voxels=(16000, 40000),      # (train, test) max active pillars
    ),

    # Step 2: Pillar Feature Net — encodes each pillar into a 64-D feature vector
    pts_voxel_encoder=dict(
        type='PillarFeatureNet',
        in_channels=4,                  # (x, y, z, intensity)
        feat_channels=[64],             # MLP output dimension
        with_distance=False,
        with_cluster_center=True,       # append (Δx, Δy, Δz) from pillar mean
        with_voxel_center=True,         # append (x_c, y_c, z_c) of pillar center
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range,
        norm_cfg=dict(type='BN1d', eps=1e-3, momentum=0.01),
    ),

    # Step 3: Scatter back to 2D pseudo-image [64, 496, 432]
    pts_middle_encoder=dict(
        type='PointPillarsScatter',
        in_channels=64,
        output_shape=[496, 432],
    ),

    # Step 4: SECOND backbone — 3-stage strided conv feature extraction
    pts_backbone=dict(
        type='SECOND',
        in_channels=64,
        layer_nums=[3, 5, 5],
        layer_strides=[2, 2, 2],
        out_channels=[64, 128, 256],
    ),

    # Step 5: FPN neck — upsample & concatenate multi-scale features → 384-D
    pts_neck=dict(
        type='SECONDFPN',
        in_channels=[64, 128, 256],
        upsample_strides=[1, 2, 4],
        out_channels=[128, 128, 128],
    ),

    # Step 6: Anchor-based 3D detection head (one anchor set per class)
    pts_bbox_head=dict(
        type='Anchor3DHead',
        num_classes=3,
        in_channels=384,                # sum of FPN out_channels
        feat_channels=384,
        use_direction_classifier=True,  # predict heading direction (sin/cos)
        assign_per_class=True,
        anchor_generator=dict(
            type='AlignedAnchor3DRangeGenerator',
            ranges=[
                # Pedestrian anchors
                [0, -39.68, -0.6, 69.12, 39.68, -0.6],
                # Cyclist anchors
                [0, -39.68, -0.6, 69.12, 39.68, -0.6],
                # Car anchors
                [0, -39.68, -1.78, 69.12, 39.68, -1.78],
            ],
            # [width, length, height] per class
            sizes=[
                [0.6, 0.8, 1.73],      # Pedestrian
                [0.6, 1.76, 1.73],     # Cyclist
                [1.6, 3.9, 1.56],      # Car
            ],
            rotations=[0, 1.5707963],  # 0° and 90° anchors
            reshape_out=False,
        ),
        diff_rad_by_sin=True,
        dir_offset=0.7854,             # π/4 — aligns anchor heading convention
        dir_limit_offset=0.0,
        bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder'),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0,
        ),
        loss_bbox=dict(
            type='SmoothL1Loss',
            beta=1.0 / 9.0,
            loss_weight=2.0,
        ),
        loss_dir=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=0.2,
        ),
    ),

    # ── Inference / Post-processing settings ──────────────────────────────────
    train_cfg=None,
    test_cfg=dict(
        pts=dict(
            use_rotate_nms=True,
            nms_across_levels=False,
            nms_thr=0.01,
            score_thr=0.1,             # confidence threshold (lower → more detections)
            min_bbox_size=0,
            nms_pre=100,               # top-K before NMS
            max_num=50,                # max detections after NMS
        )
    ),
)

# ── Inference Data Pipeline ────────────────────────────────────────────────────
# Used by InferenceEngine when loading raw .bin files at runtime
test_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=4,                    # x, y, z, intensity
        use_dim=4,
    ),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='GlobalRotScaleTrans',
                rot_range=[0, 0],
                scale_ratio_range=[1.0, 1.0],
                translation_std=[0, 0, 0],
            ),
            dict(type='RandomFlip3D'),
            dict(
                type='PointsRangeFilter',
                point_cloud_range=point_cloud_range,
            ),
            dict(
                type='DefaultFormatBundle3D',
                class_names=class_names,
                with_label=False,
            ),
            dict(type='Collect3D', keys=['points']),
        ],
    ),
]

# ── Evaluation Metrics ─────────────────────────────────────────────────────────
evaluation = dict(
    interval=1,
    pipeline=test_pipeline,
)
