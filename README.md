# PICA

Official PyTorch implementation of **Towards Domain-Generalized Open-Vocabulary Object Detection: A Progressive Domain-invariant Cross-modal Alignment Method** (built upon the Baron / MMDetection framework).

## Repository Structure

```text
.
├── configs/
│   ├── _base_/                          # Base Faster R-CNN, OV-COCO dataset, and 90k schedule configs
│   └── pica/
│       └── pica_faster_rcnn_r50_fpn_syncbn_90kx2.py   # Main PICA training/evaluation config
├── ovdet/
│   ├── methods/
│   │   ├── curriculum_queue.py          # Dual-proxy (q, h) progressive curriculum sampler & memory queue
│   │   ├── queues.py                    # Standard feature queue (Baron)
│   │   └── baron/
│   │       ├── baron_curr.py            # PICA progressive cross-modal alignment method (BaronCurr)
│   │       ├── baron_kd.py              # Matched Baron baseline (BaronKD)
│   │       └── ...
│   ├── models/
│   │   ├── detectors/                   # OVDTwoStageDetector & OVDCROSSTwoStageDetector
│   │   ├── roi_heads/                   # OVDCrossModalRoIHead & Baron bbox heads
│   │   └── vlms/clip/                   # CLIP vision/text encoders
│   └── datasets/                        # Multi-source sampler and dataset utilities
├── scripts/
│   └── build_ov_coco_o.py               # Reproducible OV-COCO-O split construction script
├── docs/
│   └── ov_coco_o_audit.md               # Per-domain OV-COCO-O statistics & 198-box quality audit
└── tools/
    ├── train.py / test.py               # MMDetection training and evaluation entry points
    ├── dist_train.sh / dist_test.sh     # Distributed launch scripts
    └── pre_processors/                  # OV-COCO 48/17 base/novel split & CLIP embedding utilities
```

## Requirements

- Python >= 3.9, PyTorch >= 2.0
- `mmengine`, `mmcv >= 2.0`, `mmdet >= 3.0`
- Pretrained checkpoints placed under `checkpoints/`:
  - `checkpoints/res50_fpn_soco_star_400.pth`
  - `checkpoints/clip_vitb32.pth`
- COCO-2017 and OV-COCO 48/17 split annotations placed under `data/coco/` (and class embeddings under `data/metadata/coco_clip_hand_craft_attn12.npy`).

## Training & Evaluation

### Train PICA (4 GPUs, 90k iterations, effective batch size 64)
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash tools/dist_train.sh \
    configs/pica/pica_faster_rcnn_r50_fpn_syncbn_90kx2.py 4
```

### Evaluate on Clean OV-COCO
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash tools/dist_test.sh \
    configs/pica/pica_faster_rcnn_r50_fpn_syncbn_90kx2.py \
    <path_to_checkpoint.pth> 4
```

### Evaluate on OV-COCO-C or OV-COCO-O (via `--cfg-options`)
```bash
# OV-COCO-C (example: frost, severity 3)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash tools/dist_test.sh \
    configs/pica/pica_faster_rcnn_r50_fpn_syncbn_90kx2.py \
    <path_to_checkpoint.pth> 4 \
    --cfg-options test_dataloader.dataset.data_prefix.img=data/coco-c/frost/3/

# OV-COCO-O (example: painting)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash tools/dist_test.sh \
    configs/pica/pica_faster_rcnn_r50_fpn_syncbn_90kx2.py \
    <path_to_checkpoint.pth> 4 \
    --cfg-options \
      test_dataloader.dataset.data_root=data/ov_coco_o/painting/ \
      test_dataloader.dataset.ann_file=annotations/instances_val2017_novel.json \
      test_dataloader.dataset.data_prefix.img=val2017/ \
      test_evaluator.0.ann_file=data/ov_coco_o/painting/annotations/instances_val2017_base.json \
      test_evaluator.1.ann_file=data/ov_coco_o/painting/annotations/instances_val2017_novel.json
```

> **Scope note:** This repository provides the core Baron-based PICA implementation (`BaronCurr` + `CurriculumQueue`), the OV-COCO-O dataset construction script (`scripts/build_ov_coco_o.py`), and the per-domain statistics & 198-box audit (`docs/ov_coco_o_audit.md`).

## DG-OVOD Benchmark Construction (OV-COCO-O)

To build OV-COCO-O from official [COCO-O](https://github.com/alibaba/easyrobust/tree/main/benchmarks/coco_o) annotations aligned with the OV-COCO 48-base / 17-novel split:

```bash
python scripts/build_ov_coco_o.py \
    --raw_ann <path_to_coco_o_domain_ann.json> \
    --img_dir <path_to_coco_o_domain_images> \
    --ov_vocab data/coco/ovd/instances_val2017_all.json \
    --novel data/coco/ovd/instances_val2017_novel.json \
    --out_dir data/ov_coco_o/<domain>/annotations
```

Per-domain image/instance/novel-class coverage statistics and the manual 198-box annotation quality audit are documented in [`docs/ov_coco_o_audit.md`](docs/ov_coco_o_audit.md).

## Acknowledgements

This codebase is built upon [Baron](https://github.com/wusize/ovdet) and [MMDetection](https://github.com/open-mmlab/mmdetection).
