"""StrawDI_Db1 인스턴스별 색/형태 특징 계산 + 꽃 후보 추출.

라벨 형식(실측): label/*.png 는 'L' 모드 uint8, 0 = 배경, 1..N = 인스턴스 번호(연속).
원본 파일은 읽기만 한다.

사용:
  python tools/flower_features.py            # 전체 특징 -> labels/instance_features.csv
                                              # 후보     -> labels/flower_candidates.csv
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "StrawDI_Db1"
SPLITS = ["train", "val", "test"]

# ---- HSV 픽셀 분류 기준 (OpenCV: H 0-179, S/V 0-255) ----
YELLOW_H = (18, 45)       # 노랑 ~ 연두빛 노랑
YELLOW_S_MIN = 70
YELLOW_V_MIN = 110
RED_H_LOW_MAX = 15        # 빨강~주황: H<=15 또는 H>=160
RED_H_HIGH_MIN = 160
RED_S_MIN = 90
RED_V_MIN = 50
WHITE_V_MIN = 160         # 흰 꽃잎: 밝고 채도 낮음
WHITE_S_MAX = 70
PETAL_V_MIN = 200         # 엄격한 '꽃잎 흰색' (밝은 회색 비닐 배제용)
PETAL_S_MAX = 45
# 흰 꽃잎 고리: 꽃 가운데 바로 바깥은 노란 수술 고리라서, 고리를 인스턴스 크기에 비례해 바깥쪽에 둔다.
# R = sqrt(area/pi) (등가 반지름). 고리 = dilate(r_out) - dilate(r_in)
RING_IN_K, RING_IN_MIN = 0.25, 3      # r_in  = max(3,  0.25R)
RING_OUT_K, RING_OUT_MIN = 1.2, 12    # r_out = max(12, 1.2R)
RING_OUT_MAX = 60

# ---- 후보 조건 (넓게 잡음, 값/이유는 labels/flower_thresholds.md 참고) ----
# 규칙 A (흰 꽃잎 고리): red<=0.30 AND area<=6000 AND (white_ring>=0.20 OR petal_ring>=0.10)
# 규칙 B (꽃잎이 가려진/떨어진 선명한 노란 꽃 가운데):
#          red<=0.10 AND area<=2000 AND yellow>=0.90 AND mean_sat>=220
CAND_RED_MAX = 0.30
CAND_AREA_MAX = 6000
CAND_WHITE_MIN = 0.20
CAND_PETAL_MIN = 0.10
B_RED_MAX = 0.10
B_AREA_MAX = 2000
B_YELLOW_MIN = 0.90
B_SAT_MIN = 220

FIELDS = ["split", "image", "inst_id", "area", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
          "circularity", "mean_hue", "mean_sat", "mean_val",
          "yellow_ratio", "red_ratio", "white_ring_ratio", "petal_ring_ratio", "green_ratio"]


def classify_pixels(hsv):
    h, s, v = hsv[..., 0].astype(np.int16), hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
    yellow = (h >= YELLOW_H[0]) & (h <= YELLOW_H[1]) & (s >= YELLOW_S_MIN) & (v >= YELLOW_V_MIN)
    red = ((h <= RED_H_LOW_MAX) | (h >= RED_H_HIGH_MIN)) & (s >= RED_S_MIN) & (v >= RED_V_MIN)
    white = (v >= WHITE_V_MIN) & (s <= WHITE_S_MAX)
    green = (h > YELLOW_H[1]) & (h <= 90) & (s >= 60)
    petal = (v >= PETAL_V_MIN) & (s <= PETAL_S_MAX)
    return yellow, red, white, petal, green


def circular_mean_hue(hues):
    """OpenCV hue(0-179)의 원형 평균 (빨강이 0/179 양끝에 걸치므로)."""
    if hues.size == 0:
        return float("nan")
    ang = hues.astype(np.float64) * (2 * np.pi / 180.0)
    m = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
    return float((m % (2 * np.pi)) * 180.0 / (2 * np.pi))


def instance_features(img_bgr, label):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    yellow, red, white, petal, green = classify_pixels(hsv)
    fg_any = label > 0
    out = []
    for iid in np.unique(label):
        if iid == 0:
            continue
        m = label == iid
        area = int(m.sum())
        m8 = m.astype(np.uint8)
        x, y, w, h = cv2.boundingRect(m8)
        contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perim = sum(cv2.arcLength(c, True) for c in contours)
        circ = float(4 * np.pi * area / perim ** 2) if perim > 0 else 0.0
        # 고리: 팽창 - 원래 마스크, 다른 인스턴스 픽셀은 제외
        R = np.sqrt(area / np.pi)
        r_in = int(round(max(RING_IN_MIN, RING_IN_K * R)))
        r_out = int(round(min(RING_OUT_MAX, max(RING_OUT_MIN, RING_OUT_K * R))))
        # 속도: bbox 주변만 잘라서 팽창
        pad = r_out + 2
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, m.shape[1]), min(y + h + pad, m.shape[0])
        sub = m8[y0:y1, x0:x1]
        k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_in + 1, 2 * r_in + 1))
        k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_out + 1, 2 * r_out + 1))
        ring_sub = (cv2.dilate(sub, k_out) > 0) & ~(cv2.dilate(sub, k_in) > 0) & ~fg_any[y0:y1, x0:x1]
        ring = np.zeros_like(m)
        ring[y0:y1, x0:x1] = ring_sub
        ring_n = int(ring.sum())
        hh = hsv[..., 0][m]
        out.append(dict(
            inst_id=int(iid), area=area, bbox_x=x, bbox_y=y, bbox_w=w, bbox_h=h,
            circularity=round(min(circ, 1.0), 4),
            mean_hue=round(circular_mean_hue(hh), 2),
            mean_sat=round(float(hsv[..., 1][m].mean()), 2),
            mean_val=round(float(hsv[..., 2][m].mean()), 2),
            yellow_ratio=round(float(yellow[m].mean()), 4),
            red_ratio=round(float(red[m].mean()), 4),
            white_ring_ratio=round(float(white[ring].mean()) if ring_n else 0.0, 4),
            petal_ring_ratio=round(float(petal[ring].mean()) if ring_n else 0.0, 4),
            green_ratio=round(float(green[m].mean()), 4),
        ))
    return out


def candidate_rule(r):
    """후보면 'A', 'B', 'A+B', 아니면 ''."""
    red, area = float(r["red_ratio"]), int(r["area"])
    a = (red <= CAND_RED_MAX and area <= CAND_AREA_MAX
         and (float(r["white_ring_ratio"]) >= CAND_WHITE_MIN
              or float(r["petal_ring_ratio"]) >= CAND_PETAL_MIN))
    b = (red <= B_RED_MAX and area <= B_AREA_MAX
         and float(r["yellow_ratio"]) >= B_YELLOW_MIN and float(r["mean_sat"]) >= B_SAT_MIN)
    return "+".join(k for k, v in (("A", a), ("B", b)) if v)


def _one(args):
    split, n = args
    label = cv2.imread(str(DATA / split / "label" / n), cv2.IMREAD_UNCHANGED)
    img = cv2.imread(str(DATA / split / "img" / n), cv2.IMREAD_COLOR)
    return instance_features(img, label)


def compute_all(out_csv):
    rows = []
    for split in SPLITS:
        lab_dir = DATA / split / "label"
        names = sorted(os.listdir(lab_dir), key=lambda n: int(Path(n).stem) if Path(n).stem.isdigit() else n)
        with ProcessPoolExecutor() as ex:
            for n, feats in zip(names, ex.map(_one, [(split, n) for n in names], chunksize=16)):
                for f in feats:
                    rows.append({"split": split, "image": n, **f})
        print(f"{split}: {len(names)} images done")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(ROOT / "labels" / "instance_features.csv"))
    ap.add_argument("--out", default=str(ROOT / "labels" / "flower_candidates.csv"))
    ap.add_argument("--reuse", action="store_true", help="이미 계산된 features csv 재사용")
    a = ap.parse_args()
    feat = Path(a.features)
    if a.reuse and feat.exists():
        with open(feat, encoding="utf-8") as fp:
            rows = list(csv.DictReader(fp))
    else:
        rows = compute_all(feat)
    cands = []
    for r in rows:
        rule = candidate_rule(r)
        if rule:
            cands.append({**r, "rule": rule})
    with open(a.out, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=FIELDS + ["rule"])
        w.writeheader()
        w.writerows(cands)
    for s in SPLITS:
        n_all = sum(r["split"] == s for r in rows)
        n_c = sum(r["split"] == s for r in cands)
        print(f"{s:5s}: instances {n_all:6d}  candidates {n_c:5d}")
    print(f"total candidates: {len(cands)}  -> {a.out}")


if __name__ == "__main__":
    main()
