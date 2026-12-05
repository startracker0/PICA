_base_ = [
    '../_base_/models/faster-rcnn_r50_fpn_syncbn.py',
    '../_base_/datasets/coco_ovd_kd_ms.py',
    '../_base_/schedules/schedule_90k.py',
    '../_base_/iter_based_runtime.py'
]
class_weight = [1, 1, 1, 1, 0, 0, 1, 1, 1, 0,
                0, 0, 0, 1, 1, 0, 0, 1, 1, 0,
                0, 1, 1, 1, 1, 0, 1, 0, 1, 1,
                1, 0, 0, 1, 0, 0, 0, 1, 0, 1,
                0, 0, 1, 0, 1, 1, 1, 1, 1, 1,
                1, 1, 0, 1, 1, 0, 1, 0, 0, 1,
                0, 1, 1, 1, 1, 1, 0, 0, 1, 1,
                1, 0, 1, 1, 1, 1, 0, 0, 0, 1] + [0.7]

reg_layer = [
    dict(type='Linear', in_features=1024, out_features=1024),
    dict(type='ReLU', inplace=True),
    dict(type='Linear', in_features=1024, out_features=4)
]


clip_cfg = dict(          # ViT-B/32
    type='CLIP',
    image_encoder=dict(
        type='CLIPViT',
        input_resolution=224,
        patch_size=32,
        width=768,
        layers=12,
        heads=12,
        output_dim=512,
        init_cfg=dict(
            type='Pretrained',
            prefix='visual',
            checkpoint='checkpoints/clip_vitb32.pth')
    ),
    text_encoder=dict(
        type='CLIPTextEncoder',
        embed_dim=512,
        context_length=77,
        vocab_size=49408,
        transformer_width=512,    # also the word embedding dim
        transformer_heads=8,
        transformer_layers=12,
        init_cfg=dict(
            type='Pretrained',
            checkpoint='checkpoints/clip_vitb32.pth')
    )
)

ovd_cfg = dict(type='BaronCurr',
               boxes_cache=dict(json_path='data/coco/ovd/instances_train2017_base.json',
                                start_iter=20000,),
               use_gt=True,
               bag_weight=1.0, single_weight=0.1, use_attn_mask=False, bag_temp=25.0, single_temp=50.0,
               clip_data_preprocessor=dict(
                   type='ImgDataPreprocessor',
                   mean=[(122.7709383 - 123.675) / 58.395,
                         (116.7460125 - 116.28) / 57.12,
                         (104.09373615 - 103.53) / 57.375],
                   std=[68.5005327 / 58.395,
                        66.6321579 / 57.12,
                        70.32316305 / 57.375]),
               num_words=6, word_dim=512, words_drop_ratio=0.5,
                 queue_cfg=dict(
                    type='CurriculumQueue',
                    names=['clip_image_features', 'clip_text_features'],
                    lengths=[4096, 4096],        # 总容量；按层自动分配
                    emb_dim=512,
                    id_length=1,                 # 与入队尾部 img_id 列一致
                    num_tiers=3,
                    dynamic_tiers=True,          # 推荐开启
                    mix_get=True,                # 推荐先混合返回
                    # mix_ratio=(0.4, 0.3, 0.3),   # 高层占比更高
                    mix_ratio=(0.33, 0.33, 0.33),   # 高层占比更高
                    # topk_per_tier=1024
                ),
               sampling_cfg=dict(shape_ratio_thr=0.25,
                                 area_ratio_thr=0.01,
                                 objectness_thr=0.85,
                                 nms_thr=0.1,
                                 topk=300,
                                 max_groups=3,
                                 max_permutations=2,
                                 alpha=3.0,
                                 cut_off_thr=0.3,
                                 base_probability=0.3,
                                 interval=-0.1,
                                 ),
               )

model = dict(
    type='OVDCROSSTwoStageDetector',
    data_preprocessor=dict(
        type='MultiBranchDataPreprocessor',
        _delete_=True,
        data_preprocessor=dict(
            type='DetDataPreprocessor',
            mean=[123.675, 116.28, 103.53],
            std=[58.395, 57.12, 57.375],
            bgr_to_rgb=True,
            pad_size_divisor=32),
    ),
    rpn_head=dict(
        type='DetachRPNHead',
        anchor_generator=dict(
            scale_major=False,      # align with detectron2
        )
    ),
    batch2ovd=dict(kd_batch='baron_kd'),
    roi_head=dict(
        type='OVDCrossModalRoIHead',
        clip_cfg=clip_cfg,
        ovd_cfg=dict(baron_kd=ovd_cfg),
        bbox_head=dict(
            type='BaronShared4Conv1FCBBoxHead',
            reg_predictor_cfg=reg_layer,
            reg_class_agnostic=True,
            cls_bias=None,
            cls_temp=50.0,
            num_words=6,
            cls_embeddings_path='data/metadata/coco_clip_hand_craft_attn12.npy',
            bg_embedding='learn',
            use_attn12_output=True,
            loss_cls=dict(
                type='CustomCrossEntropyLoss',
                use_sigmoid=False,
                class_weight=class_weight),
        ),
    ),
    test_cfg=dict(
        rcnn=dict(score_thr=0.01)
    )
)

# optimizer
optim_wrapper = dict(               #bs64 lr0.04    bs32 0.02  bs16 0.01
    type='AmpOptimWrapper',        # amp training, use gpus"8x2   bs"[2,2]  lr"0.02*2
    optimizer=dict(type='SGD', lr=0.04, momentum=0.9, weight_decay=0.000025),
    accumulative_counts=2
    # clip_grad=dict(max_norm=35, norm_type=2),
)
load_from = 'checkpoints/res50_fpn_soco_star_400.pth'

file_client_args=_base_.file_client_args
branch_field= _base_.branch_field
ovd_pipeline = [
    dict(type='LoadImageFromFile', file_client_args=file_client_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='RandomChoiceResize',
        scales=[(1333, 640), (1333, 672), (1333, 704), (1333, 736),
                (1333, 768), (1333, 800)],
        keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='MixUp',
        img_scale=(640, 640),
        ratio_range=(0.8, 1.6),
        pad_val=114.0),
    dict(type='MultiBranch',
         branch_field=branch_field,
         kd_batch=dict(type='PackDetInputs')
         )
]

det_dataset= _base_.det_dataset
ovd_dataset= _base_.ovd_dataset
batch_split = [4,4]#[2,2] [8, 8] 16*2  8*4  8*8   baron:(2+2)*16=64bs   ours:(4+4)*4gpu*2accumulative_counts=64bs    90k    lr=0.02*2
train_dataloader = dict(
    batch_size=sum(batch_split),
    num_workers=1,
    persistent_workers=True,
    sampler=dict(type='CustomGroupMultiSourceSampler',
                 batch_size=sum(batch_split),
                 source_ratio=batch_split),
    batch_sampler=None,
    dataset=dict(
        _delete_=True,
        type='ConcatDataset',
        datasets=[det_dataset, ovd_dataset])
)

test_pipeline=_base_.test_pipeline
backend_args=None
dataset_type=_base_.dataset_type

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=2500, max_keep_ckpts=3)
)

randomness = dict(seed=988613026)
