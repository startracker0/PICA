#!/usr/bin/env python
"""Construct OV-COCO-O annotations aligned with the 48-base / 17-novel OV-COCO split.

Inputs:
  --raw_ann   Official COCO-O domain annotation JSON (80-class COCO format)
  --img_dir   Directory containing images for that COCO-O domain
  --ov_vocab  (Optional) OV-COCO 65-class annotation JSON (e.g., instances_val2017_all.json);
              if omitted, uses the canonical 65 OV-COCO category IDs (48 base + 17 novel)
  --novel     (Optional) OV-COCO novel annotation JSON (instances_val2017_novel.json);
              if omitted, uses the canonical 17 OV-COCO novel category IDs
  --out_dir   Output directory

Rules (matching the DG-OVOD / OV-COCO-O protocol in the paper):
  1) Keep only images whose image files exist in --img_dir.
  2) Filter annotations strictly to the 65 OV-COCO categories (48 base + 17 novel);
     drop annotations from the 15 excluded COCO categories.
  3) Drop degenerate boxes (w <= 0 or h <= 0); count slightly out-of-bounds boxes
     (>2 px tolerance; kept by default to match reported counts, or pass --drop_oob).
  4) Preserve the full 80-class COCO `categories` header in all output JSONs so that
     standard 80-class MMDetection `CocoMetric` evaluators map contiguous class indices
     0..79 to official COCO category IDs without misalignment, while `annotations`
     contains only the target split (all 65, 48 base, or 17 novel).

Outputs:
  instances_val2017.json / instances_val2017_base.json / instances_val2017_novel.json
  + build_report.json
"""
import argparse
import json
import os

# Canonical OV-COCO (48 base + 17 novel = 65) COCO category IDs
OV_COCO_BASE_IDS = {
    1, 2, 3, 4, 7, 8, 9, 15, 16, 19, 20, 23, 24, 25, 27, 31,
    33, 34, 35, 38, 42, 44, 48, 50, 51, 52, 53, 54, 55, 56, 57, 59,
    60, 62, 65, 70, 72, 73, 74, 75, 78, 79, 80, 82, 84, 85, 86, 90,
}
OV_COCO_NOVEL_IDS = {
    5, 6, 17, 18, 21, 22, 28, 32, 36, 41, 47, 49, 61, 63, 76, 81, 87,
}
OV_COCO_65_IDS = OV_COCO_BASE_IDS | OV_COCO_NOVEL_IDS


def load(p):
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw_ann', required=True)
    ap.add_argument('--img_dir', required=True)
    ap.add_argument('--ov_vocab', default=None,
                    help='Optional OV-COCO 65-class annotation JSON (uses annotation category_ids if 65, else canonical 65 IDs)')
    ap.add_argument('--novel', default=None,
                    help='Optional OV-COCO novel annotation JSON (defaults to canonical 17 novel IDs)')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--drop_oob', action='store_true',
                    help='Drop out-of-bounds boxes (>2px tolerance); by default only counted')
    a = ap.parse_args()

    raw = load(a.raw_ann)

    if a.novel is not None:
        novel_ids = {x['category_id'] for x in load(a.novel)['annotations']}
    else:
        novel_ids = set(OV_COCO_NOVEL_IDS)

    if a.ov_vocab is not None:
        vocab_data = load(a.ov_vocab)
        ann_ids = {x['category_id'] for x in vocab_data.get('annotations', [])}
        cat_ids = {c['id'] for c in vocab_data.get('categories', [])}
        if len(ann_ids) == 65:
            vocab = ann_ids
        elif len(cat_ids) == 65:
            vocab = cat_ids
        else:
            vocab = set(OV_COCO_65_IDS)
    else:
        vocab = set(OV_COCO_65_IDS)

    present = {f for f in os.listdir(a.img_dir)
               if f.lower().endswith(('.jpg', '.jpeg', '.png'))}
    imgs = [im for im in raw['images'] if im['file_name'] in present]
    keep_ids = {im['id'] for im in imgs}
    wh = {im['id']: (im['width'], im['height']) for im in imgs}

    n_raw = len(raw['annotations'])
    dropped_imgs = len(raw['images']) - len(imgs)
    dropped_cat = 0
    dropped_degen = 0
    dropped_oob = 0
    kept = []
    for x in raw['annotations']:
        if x['image_id'] not in keep_ids:
            continue
        if x['category_id'] not in vocab:
            dropped_cat += 1
            continue
        bx, by, bw, bh = x['bbox']
        if bw <= 0 or bh <= 0:
            dropped_degen += 1
            continue
        W, H = wh.get(x['image_id'], (0, 0))
        if bx + bw > W + 2 or by + bh > H + 2:
            dropped_oob += 1
            if a.drop_oob:
                continue
        kept.append(x)

    # Preserve and validate canonical 80-class COCO categories header (sorted by official COCO id)
    # so MMDetection's 80-class CocoMetric maps contiguous indices 0..79 without misalignment.
    cats = sorted(raw['categories'], key=lambda c: c['id'])
    if len(cats) != 80:
        raise ValueError(
            f"Expected 80 COCO categories in raw['categories'] for MMDetection CocoMetric alignment, "
            f"got {len(cats)}."
        )
    cat_id_set = {c['id'] for c in cats}
    missing_ov = OV_COCO_65_IDS - cat_id_set
    if missing_ov:
        raise ValueError(f"Raw annotation categories missing OV-COCO IDs: {sorted(missing_ov)}")
    base = [x for x in kept if x['category_id'] not in novel_ids]
    novel = [x for x in kept if x['category_id'] in novel_ids]

    os.makedirs(a.out_dir, exist_ok=True)
    common = dict(info=raw.get('info', {}), licenses=raw.get('licenses', []),
                  images=imgs, categories=cats)
    for name, subset in [('instances_val2017.json', kept),
                         ('instances_val2017_base.json', base),
                         ('instances_val2017_novel.json', novel)]:
        out = dict(common)
        out['annotations'] = subset
        with open(os.path.join(a.out_dir, name), 'w', encoding='utf-8') as f:
            json.dump(out, f)

    report = dict(raw_images=len(raw['images']), kept_images=len(imgs),
                  dropped_images=dropped_imgs, raw_anns=n_raw, kept_anns=len(kept),
                  dropped_out_of_vocab=dropped_cat, dropped_degenerate=dropped_degen,
                  dropped_out_of_bounds=dropped_oob,
                  base_anns=len(base), novel_anns=len(novel),
                  base_classes_with_gt=len({x['category_id'] for x in base}),
                  novel_classes_with_gt=len({x['category_id'] for x in novel}),
                  header_categories=len(cats),
                  active_vocab_size=len(vocab))
    with open(os.path.join(a.out_dir, 'build_report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
