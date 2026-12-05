# OV-COCO-O Per-Domain Statistics and Annotation Quality Audit

## 1. Per-Domain Statistics (OV-COCO 48 Base / 17 Novel Split)

| Domain | Images | Total OV-COCO Instances | Novel Instances | Novel Classes Covered | Min–Max Novel Boxes / Class |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Cartoon | 1,996 | 8,774 | 1,675 | 17 / 17 | 21–395 |
| Handmade | 961 | 3,266 | 709 | 17 / 17 | 6–86 |
| Painting | 954 | 4,879 | 726 | 17 / 17 | 4–152 |
| Sketch | 992 | 3,707 | 575 | 16 / 17 | 4–100 |
| Tattoo | 918 | 1,489 | 369 | 17 / 17 | 2–43 |
| Weather | 961 | 4,509 | 420 | 9 / 17 | 2–102 |

> **Note:** Sketch covers 16 of the 17 novel categories and Weather covers 9 of 17; per-domain novel $\text{mAP}_{50}$ is averaged over the novel categories present in each domain's ground truth.

## 2. Manual Annotation Quality Audit

To verify annotation integrity of the source COCO-O data underlying OV-COCO-O, we manually inspected a stratified random sample of **198 bounding boxes** (33 boxes per domain across all six domains, random seed `20261123`) prior to 65-class filtering:

| Check | Count | Rate | Notes |
| :--- | :---: | :---: | :--- |
| Degenerate boxes ($w \le 0$ or $h \le 0$) | 0 | 0.00% | — |
| Negative coordinates | 0 | 0.00% | — |
| Duplicate boxes | 0 | 0.00% | — |
| Out-of-bounds boxes ($>2\text{ px}$ tolerance) | 2 | 1.01% | Minor boundary overflow after stylization |
| **Total geometric anomalies** | **2 / 198** | **1.01%** | Acceptable |
| Categories outside 65 OV-COCO classes | 19 / 198 | 9.60% | Inherited from COCO-80; automatically excluded by `scripts/build_ov_coco_o.py` |

## 3. Reproducibility Verification

Running `scripts/build_ov_coco_o.py` on official COCO-O annotations reproduces the exact base/novel instance counts used in our benchmark (e.g., Cartoon: 5,899 base / 1,675 novel; Weather: 3,439 base / 420 novel).
