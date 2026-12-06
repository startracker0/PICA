# PICA

Official PyTorch implementation of **Towards Domain-Generalized Open-Vocabulary Object Detection: A Progressive Domain-invariant Cross-modal Alignment Method** (built upon the Baron / MMDetection framework).

## Repository Structure

```text
.
├── configs/
│   ├── _base_/                          # Base Faster R-CNN, OV-COCO dataset, and 90k schedule configs
│   └── pica/
│       └── pica_faster_rcnn_r50_fpn_syncbn_90kx2.py   # Main PICA training/evaluation config (20.7 checkpoint)
├── ovdet/
│   ├── methods/
│   │   ├── curriculum_queue.py          # Dual-proxy (q, h) stratified FIFO memory queue & progressive retriever
│   │   ├── queues.py                    # Standard FIFO feature queue (Baron baseline)
│   │   └── baron/
│   │       ├── baron_curr.py            # PICA bag-level contrastive alignment with curriculum keys (BaronCurr)
│   │       ├── baron_kd.py              # Matched Baron baseline (BaronKD; includes loss_single)
│   │       └── ...
│   ├── models/
│   │   ├── detectors/                   # OVDTwoStageDetector & OVDCROSSTwoStageDetector
│   │   ├── roi_heads/                   # OVDCrossModalRoIHead & Baron bbox heads (80-class COCO head)
│   │   └── vlms/clip/                   # CLIP vision/text encoders
│   └── datasets/                        # Multi-source sampler and dataset utilities
├── scripts/
│   └── build_ov_coco_o.py               # Reproducible OV-COCO-O split builder (canonical 80-class COCO header)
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
- COCO-2017 images and OV-COCO 48/17 split annotations placed under `data/coco/` (`data/coco/train2017/`, `data/coco/val2017/`, `data/coco/ovd/instances_{train,val}2017_{base,novel}.json`), and class embeddings under `data/metadata/coco_clip_hand_craft_attn12.npy`.

## Training & Evaluation

> **Evaluation protocol note:** Both Baron and PICA use the standard 80-class COCO detector head (`coco_clip_hand_craft_attn12.npy`) and are evaluated against the 48-base / 17-novel (65-class) OV-COCO ground-truth splits (`instances_val2017_base.json` and `instances_val2017_novel.json`), reporting Novel-17 $\text{mAP}_{50}$.

### Train PICA (4 GPUs, 90k iterations, effective batch size 64)
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash tools/dist_train.sh \
    configs/pica/pica_faster_rcnn_r50_fpn_syncbn_90kx2.py 4
```

### Evaluate on Clean OV-COCO
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash tools/dist_test.sh \
    configs/pica/pica_faster_rcnn_r50_fpn_syncbn_90kx2.py \
    <path_to_checkpoint.pth> 4 \
    --cfg-options \
      test_dataloader.dataset.data_root='' \
      test_dataloader.dataset.ann_file=data/coco/ovd/instances_val2017_novel.json \
      test_dataloader.dataset.data_prefix.img=data/coco/val2017/ \
      test_evaluator.0.ann_file=data/coco/ovd/instances_val2017_base.json \
      test_evaluator.1.ann_file=data/coco/ovd/instances_val2017_novel.json
```

### Evaluate on OV-COCO-C or OV-COCO-O (via `--cfg-options`)

```bash
# OV-COCO-C (example: frost, severity 3)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash tools/dist_test.sh \
    configs/pica/pica_faster_rcnn_r50_fpn_syncbn_90kx2.py \
    <path_to_checkpoint.pth> 4 \
    --cfg-options \
      test_dataloader.dataset.data_root='' \
      test_dataloader.dataset.ann_file=data/coco/ovd/instances_val2017_novel.json \
      test_dataloader.dataset.data_prefix.img=data/coco-c/frost/3/ \
      test_evaluator.0.ann_file=data/coco/ovd/instances_val2017_base.json \
      test_evaluator.1.ann_file=data/coco/ovd/instances_val2017_novel.json

# OV-COCO-O (example: painting; JSONs from scripts/build_ov_coco_o.py preserve canonical 80-class COCO header)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash tools/dist_test.sh \
    configs/pica/pica_faster_rcnn_r50_fpn_syncbn_90kx2.py \
    <path_to_checkpoint.pth> 4 \
    --cfg-options \
      test_dataloader.dataset.data_root='' \
      test_dataloader.dataset.ann_file=data/ov_coco_o/painting/annotations/instances_val2017_novel.json \
      test_dataloader.dataset.data_prefix.img=data/ov_coco_o/painting/val2017/ \
      test_evaluator.0.ann_file=data/ov_coco_o/painting/annotations/instances_val2017_base.json \
      test_evaluator.1.ann_file=data/ov_coco_o/painting/annotations/instances_val2017_novel.json
```

## Key Hyperparameter Switches in `BaronCurr` and `CurriculumQueue`

The released main config `configs/pica/pica_faster_rcnn_r50_fpn_syncbn_90kx2.py` uses `OVDCROSSTwoStageDetector` + `OVDCrossModalRoIHead` + `BaronCurr` (`ovdet/methods/baron/baron_curr.py`) + `CurriculumQueue` (`ovdet/methods/curriculum_queue.py`). Compared to the matched Baron baseline (`BaronKD`, which uses plain FIFO queues and includes `loss_single`), `BaronCurr` replaces plain FIFO bag distillation with curriculum-keyed `loss_bag` and omits `loss_single`.

| Paper Symbol | Code Location | Default Setting | Paper Reference |
| :--- | :--- | :--- | :--- |
| Logit scale $\beta_{\text{bag}}$ ($\tau = 1/\beta_{\text{bag}}$) | `ovd_cfg.bag_temp` | `25.0` ($\tau=0.04$) | Sec. III-C, IV-A |
| Alignment loss weight $\lambda_{\text{bag}}$ | `ovd_cfg.bag_weight` | `1.0` | Table XV (`0.5, 1.0, 1.5`) |
| Queue capacity $M$ per modality | `queue_cfg.lengths` | `[4096, 4096]` (`min_return=1024`) | Table X (`2048–8192`) |
| Base tier ratios $(r_E^0, r_M^0, r_H^0)$ | `queue_cfg.mix_ratio` | `(0.33, 0.33, 0.33)` | Table X |
| Warmup / ramp steps $(T_{\text{warm}}, T_{\text{ramp}})$ | `CurriculumQueue.__init__` | `warmup_iters=10000`, `ramp_iters=5000` | Sec. III-C, Fig. 2 |
| Dynamic vs. constant schedule | `queue_cfg.dynamic_tiers` | `True` (linear ramp) | Table XV |
| Low-signal quantile $p_q$ | `curriculum_queue.py` (`torch.quantile(max_pos, 0.05)` in both image & text branches, lines 183 & 269) | `0.05` | Table XV (`0.01, 0.03, 0.05, 0.10`) |
| Low-signal shift $\delta$ | `curriculum_queue.py` (`hardness - 2.0` in both image & text branches, lines 193 & 279) | `2.0` | Table XV (`2.0, 3.0, 5.0`) |
| Hardness proxy mode | `queue_cfg.hardness_mode` | `'ratio'` ($\log(s^-+\epsilon)-\log(s^++\epsilon)$) | Sec. III-B (`'ratio'` / `'margin'`) |

> **Scope note:** This repository releases the core Baron-based PICA implementation (`BaronCurr` + `CurriculumQueue` + main config), the OV-COCO-O split builder (`scripts/build_ov_coco_o.py`), and the per-domain statistics & 198-box audit (`docs/ov_coco_o_audit.md`). Auxiliary ablation scripts and the GroundingDINO feasibility script are not included in this release.

## DG-OVOD Benchmark Construction (OV-COCO-O)

To build OV-COCO-O from official [COCO-O](https://github.com/alibaba/easyrobust/tree/main/benchmarks/coco_o) annotations aligned with the OV-COCO 48-base / 17-novel split:

```bash
python scripts/build_ov_coco_o.py \
    --raw_ann <path_to_coco_o_domain_ann.json> \
    --img_dir <path_to_coco_o_domain_images> \
    --out_dir data/ov_coco_o/<domain>/annotations
```

The script validates and preserves the canonical 80-class COCO `categories` header (sorted by official COCO category ID) for 80-class MMDetection `CocoMetric` compatibility while filtering `annotations` to the 65 OV-COCO categories (48 base / 17 novel). Per-domain image/instance/novel-class coverage statistics and the manual 198-box annotation quality audit are documented in [`docs/ov_coco_o_audit.md`](docs/ov_coco_o_audit.md).

## Acknowledgements

This codebase is built upon [Baron](https://github.com/wusize/ovdet) and [MMDetection](https://github.com/open-mmlab/mmdetection).
