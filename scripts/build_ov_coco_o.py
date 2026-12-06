#!/usr/bin/env python
"""T6: COCO-O → OV-COCO-O 标注构建（可独立运行）。

输入：
  --raw_ann   原始 COCO-O（或任意 COCO 格式风格域）标注 json
  --img_dir   该域图像目录
  --ov_vocab  OV-COCO 65 类词表标注（取其 categories）
  --novel     含 17 个 novel 类 GT 的标注（取其 category_id 集合）
  --out_dir   输出目录

规则（对应论文 OV-COCO-O 的构建）：
  1) 只保留图像文件真实存在的条目；
  2) 类别限制在 OV-COCO 65 类词表内，词表外类别整条丢弃；
  3) 丢弃退化框（w<=0 或 h<=0），统计越界框（>2px 容差；默认保留以复现已发布标注，传入 --drop_oob 可丢弃）；
  4) 按 novel 集合划分 base / novel，输出三份标注。

输出：instances_val2017.json / _base.json / _novel.json + build_report.json
"""
import argparse
import json
import os


def load(p):
    with open(p) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw_ann', required=True)
    ap.add_argument('--img_dir', required=True)
    ap.add_argument('--ov_vocab', required=True)
    ap.add_argument('--novel', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--drop_oob', action='store_true',
                    help='丢弃越界框（默认只统计不丢弃，以复现已发布标注）')
    a = ap.parse_args()

    raw = load(a.raw_ann)
    vocab = {c['id'] for c in load(a.ov_vocab)['categories']}
    novel_ids = {x['category_id'] for x in load(a.novel)['annotations']}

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

    cats = [c for c in raw['categories'] if c['id'] in vocab]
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
        with open(os.path.join(a.out_dir, name), 'w') as f:
            json.dump(out, f)

    report = dict(raw_images=len(raw['images']), kept_images=len(imgs),
                  dropped_images=dropped_imgs, raw_anns=n_raw, kept_anns=len(kept),
                  dropped_out_of_vocab=dropped_cat, dropped_degenerate=dropped_degen,
                  dropped_out_of_bounds=dropped_oob,
                  base_anns=len(base), novel_anns=len(novel),
                  novel_classes_with_gt=len({x['category_id'] for x in novel}),
                  vocab_categories=len(cats))
    json.dump(report, open(os.path.join(a.out_dir, 'build_report.json'), 'w'), indent=2)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
