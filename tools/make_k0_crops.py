"""2단계(크롭) 실험용 데이터셋: 딸기 하나 주변을 정사각형으로 잘라 저장. 테스트셋은 만들지 않는다.

  python tools/make_k0_crops.py

크롭 영역: 박스 위 1.0×높이, 좌우 0.5×폭, 아래 0.2×높이 여유(라벨러와 같음) → 긴 변 기준 정사각형으로 넓힘,
          이미지 밖은 회색(114)으로 채움.
출력 (dataset/k0_crops/)
  cls/{train,val}/{visible,hidden}/*.png      보임/안 보임 분류 (K0 visibility 1·2 = visible, 0 = hidden)
  cls_cv/fold{k}/{train,val}/{visible,hidden}  학습셋 5-fold (사진 단위로 나눔) — 교차검증용
  pose/{images,labels}/{train,val}            크롭 pose (크롭 안 딸기 전부 박스, 점은 라벨된 완숙만)
  index.csv                                   크롭 ↔ 원본 매핑
학습 크롭은 원본 + 박스 흔들기(±8%) 2장 = 3장 (검출 박스 오차 흉내). 검증 크롭은 원본 1장.
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "dataset" / "StrawDI_Db1_noflower"
OUT = ROOT / "dataset" / "k0_crops"
MARGIN_TOP, MARGIN_SIDE, MARGIN_BOTTOM = 1.0, 0.5, 0.2
CROP_SIZE = 384


def crop_square(img, box, size=CROP_SIZE):
    """box=(x1,y1,x2,y2) → (크롭 이미지 size×size, (x0, y0, s)) : 원본 = x0 + 크롭좌표 * s / size"""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx0, cx1 = x1 - MARGIN_SIDE * bw, x2 + MARGIN_SIDE * bw
    cy0, cy1 = y1 - MARGIN_TOP * bh, y2 + MARGIN_BOTTOM * bh
    s = max(cx1 - cx0, cy1 - cy0)
    mx, my = (cx0 + cx1) / 2, (cy0 + cy1) / 2
    x0, y0 = mx - s / 2, my - s / 2
    M = np.array([[size / s, 0, -x0 * size / s], [0, size / s, -y0 * size / s]], np.float32)
    out = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(114, 114, 114))
    return out, (x0, y0, s)


def to_crop(pt, geo, size=CROP_SIZE):
    x0, y0, s = geo
    return (pt[0] - x0) * size / s, (pt[1] - y0) * size / s


def to_orig(pt, geo, size=CROP_SIZE):
    x0, y0, s = geo
    return x0 + pt[0] * s / size, y0 + pt[1] * s / size


def jitter(box, rng, k=0.08):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    d = rng.uniform(-k, k, 4) * np.array([w, h, w, h])
    return (x1 + d[0], y1 + d[1], x2 + d[2], y2 + d[3])


def load():
    with open(ROOT / "labels" / "k0_labels.csv", encoding="utf-8") as fp:
        labs = {(r["split"], r["image_path"], r["instance_id"]): r for r in csv.DictReader(fp)}
    with open(ROOT / "labels" / "k0_targets.csv", encoding="utf-8") as fp:
        tg = list(csv.DictReader(fp))
    rows = []
    for t in tg:
        if t["split"] == "test":
            continue                                    # 테스트셋은 만들지 않음
        r = labs.get((t["split"], t["image_path"], t["instance_id"]))
        if r and r["status"] == "labeled":
            rows.append({**t, **{k: r[k] for k in ("k0_x", "k0_y", "k0_v", "k1_x", "k1_y", "k1_v")}})
    return rows, labs


def pose_label_lines(lab, labs, split, img_path, geo, size=CROP_SIZE):
    """크롭 안 딸기 전부: 박스(잘린 부분 제외, 크롭 안 면적 30% 이상만) + 점(라벨된 완숙만)."""
    lines = []
    x0, y0, s = geo
    for iid in [int(i) for i in np.unique(lab) if i != 0]:
        ys, xs = np.nonzero(lab == iid)
        bx1, by1, bx2, by2 = [*to_crop((xs.min(), ys.min()), geo), *to_crop((xs.max() + 1, ys.max() + 1), geo)]
        cx1, cy1, cx2, cy2 = max(bx1, 0), max(by1, 0), min(bx2, size), min(by2, size)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        if (cx2 - cx1) * (cy2 - cy1) < 0.3 * (bx2 - bx1) * (by2 - by1):
            continue
        vals = [0, (cx1 + cx2) / 2 / size, (cy1 + cy2) / 2 / size, (cx2 - cx1) / size, (cy2 - cy1) / size]
        r = labs.get((split, img_path, str(iid)))
        kp = [0.0, 0.0, 0, 0.0, 0.0, 0]
        if r and r["status"] == "labeled":
            kp = []
            for x, y, v in ((r["k0_x"], r["k0_y"], r["k0_v"]), (r["k1_x"], r["k1_y"], r["k1_v"])):
                v = int(v)
                if v > 0:
                    px, py = to_crop((float(x), float(y)), geo)
                    if 0 <= px < size and 0 <= py < size:
                        kp += [px / size, py / size, v]
                        continue
                kp += [0.0, 0.0, 0]
        vals += kp
        lines.append(" ".join(str(v) if isinstance(v, int) else f"{v:.6f}" for v in vals))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-jitter", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rows, labs = load()
    if OUT.exists():
        shutil.rmtree(OUT)

    # 학습셋 사진 단위 fold
    tr_imgs = sorted({r["image_path"] for r in rows if r["split"] == "train"})
    random.Random(a.seed).shuffle(tr_imgs)
    fold_of = {im: i % a.folds for i, im in enumerate(tr_imgs)}

    index = []
    cache = {}
    for r in rows:
        sp, ip = r["split"], r["image_path"]
        if ip not in cache:
            cache.clear()
            cache[ip] = (cv2.imread(str(ROOT / ip)),
                         cv2.imread(str(CLEAN / sp / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED))
        img, lab = cache[ip]
        box = tuple(float(r[k]) for k in ("x1", "y1")) + (float(r["x2"]) + 1, float(r["y2"]) + 1)
        cls = "visible" if int(r["k0_v"]) > 0 else "hidden"
        boxes = [box] + ([jitter(box, rng) for _ in range(a.n_jitter)] if sp == "train" else [])
        for j, b in enumerate(boxes):
            crop, geo = crop_square(img, b)
            stem = f"{Path(ip).stem}_{r['instance_id']}_{j}"
            for d in [OUT / "cls" / sp / cls]:
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{stem}.png"), crop)
            if sp == "train":
                f = fold_of[ip]
                for k in range(a.folds):
                    part = "val" if k == f else "train"
                    if part == "val" and j > 0:
                        continue                         # fold 검증은 원본 크롭만
                    d = OUT / "cls_cv" / f"fold{k}" / part / cls
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"{stem}.png"), crop)
            (OUT / "pose" / "images" / sp).mkdir(parents=True, exist_ok=True)
            (OUT / "pose" / "labels" / sp).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(OUT / "pose" / "images" / sp / f"{stem}.png"), crop)
            lines = pose_label_lines(lab, labs, sp, ip, geo)
            (OUT / "pose" / "labels" / sp / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            index.append({"split": sp, "crop": stem, "image_path": ip, "instance_id": r["instance_id"],
                          "jitter": j, "cls": cls, "fold": fold_of.get(ip, ""),
                          "x0": f"{geo[0]:.3f}", "y0": f"{geo[1]:.3f}", "s": f"{geo[2]:.3f}"})
    with open(OUT / "index.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(index[0].keys()))
        w.writeheader()
        w.writerows(index)
    (OUT / "pose.yaml").write_text(
        f"path: {(OUT / 'pose').as_posix()}\ntrain: images/train\nval: images/val\n\n"
        "kpt_shape: [2, 3]\nflip_idx: [0, 1]\n\nnames:\n  0: strawberry\n", encoding="utf-8")
    for sp in ("train", "val"):
        n = [x for x in index if x["split"] == sp and x["jitter"] == 0]
        print(f"{sp}: 딸기 {len(n)} (visible {sum(x['cls'] == 'visible' for x in n)}, "
              f"hidden {sum(x['cls'] == 'hidden' for x in n)}), 크롭 {sum(x['split'] == sp for x in index)}장")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
