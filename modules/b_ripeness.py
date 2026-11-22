"""모듈 B 숙도 판별 (12주차): 딸기 마스크 하나 → 미숙 / 부분숙 / 완숙 / 판단 불가.

11주차 규칙(빨강+주황 비율 30% 미만 미숙, 30~80% 부분숙, 80% 이상 완숙)의 30/80 기준값은 그대로 두고,
'익은 색'으로 세는 픽셀을 사람 판정 기준표(빨강·주황·분홍, 옅은 분홍 포함)에 맞춰 넓혔다.

  익은 색 = 빨강   H<=15 또는 H>=160, S>=90, V>=50      (11주차/꽃 정리와 같은 정의)
          + 주황   15<H<=ORANGE_H_MAX, S>=90, V>=50
          + 옅은 분홍 H<=15 또는 H>=150, PINK_S_MIN<=S<90, V>=PINK_V_MIN
  (OpenCV HSV: H 0-179, S·V 0-255)

추가 판정
  - 흰 띠(band_ratio): 꽃받침 쪽 끝에서 과실 축을 따라 '안 익은 색'이 절반 이상인 구간 길이 ÷ 과실 길이.
    사람 기준표의 "꽃받침 아래 흰 띠가 과실 높이 1/5 이하면 완숙"을 그대로 잰 값. 결정 규칙은 DECISION 참고.
  - 판단 불가: 마스크가 너무 작거나, 어둡고 갈색(썩음·마름·짙은 그늘)인 경우. 수확 판단(E)에서는 보류로 다룬다.

기준값은 학습셋 완숙 후보(labels/k0_labels.csv 의 '완숙'/'x 완숙 아님')로만 정했다 → eval/val_b.py, results/week12/b_train/
"""
from dataclasses import dataclass, asdict

import cv2
import numpy as np

# ---- 픽셀 분류 기준 (eval/val_b.py 학습셋 그리드로 선택) ----
RED_S_MIN, RED_V_MIN = 90, 50
ORANGE_H_MAX = 20
PINK_H_LOW_MAX, PINK_H_HIGH_MIN = 15, 150
PINK_S_MIN, PINK_V_MIN = 60, 100

# ---- 숙도 단계 (11주차 기준값 유지) ----
UNRIPE_MAX = 0.30
RIPE_MIN = 0.80
BAND_MAX = 0.20          # 꽃받침 아래 흰 띠 ≤ 과실 길이의 1/5
BAND_RATIO_FLOOR = 0.60  # 흰 띠 규칙으로 완숙을 줄 때 최소 익은 색 비율 (규칙 DECISION="ratio_or_band"일 때만)
DECISION = "ratio"       # "ratio" | "ratio_or_band" — eval/val_b.py 결과로 선택 (summary.md 참고)

# ---- 판단 불가 ----
MIN_AREA = 300           # 이보다 작은 마스크는 색 비율이 불안정
DARK_MED_V = 180         # 마스크 밝기 중앙값 < 180 이고
BROWN_MED_H = 7          # 색상 중앙값 >= 7 (빨강보다 주황·갈색 쪽) 이면 '어둡고 갈색'
BAND_BINS = 40


@dataclass
class Ripeness:
    stage: str             # "unripe" | "partial" | "ripe" | "unknown"
    ripe_ratio: float      # 익은 색 비율 (빨강+주황+옅은 분홍)
    red_ratio: float       # 빨강만 (11주차 비교용)
    orange_ratio: float
    pink_ratio: float
    band_ratio: float      # 꽃받침 아래 안 익은 색 띠 / 과실 길이 (축을 못 구하면 nan)
    reason: str = ""

    def as_dict(self):
        return asdict(self)


def pixel_classes(hsv_pixels):
    """(N,3) HSV → red, orange, pink bool 배열."""
    p = hsv_pixels.astype(np.int16)
    h, s, v = p[:, 0], p[:, 1], p[:, 2]
    red = ((h <= 15) | (h >= 160)) & (s >= RED_S_MIN) & (v >= RED_V_MIN)
    orange = (h > 15) & (h <= ORANGE_H_MAX) & (s >= RED_S_MIN) & (v >= RED_V_MIN)
    pink = (((h <= PINK_H_LOW_MAX) | (h >= PINK_H_HIGH_MIN)) & (s >= PINK_S_MIN) & (s < RED_S_MIN)
            & (v >= PINK_V_MIN))
    return red, orange & ~red, pink & ~red & ~orange


def white_band_ratio(mask, ripe_px_map, tip, up, length):
    """꽃받침 쪽 끝(tip)에서 과실 안쪽(-up)으로 slice 를 나눠, 안 익은 색이 절반 이상인 연속 구간 길이 / length."""
    ys, xs = np.nonzero(mask)
    if length <= 0 or len(xs) == 0:
        return float("nan")
    d = (tip[None, :] - np.stack([xs, ys], 1)) @ up          # 꽃받침 끝에서 안쪽으로의 거리 (0..L)
    d = np.clip(d / length, 0, 0.999)
    b = (d * BAND_BINS).astype(int)
    ripe = ripe_px_map[ys, xs]
    band = 0
    for i in range(BAND_BINS):
        sel = b == i
        if sel.sum() < 3:                 # 픽셀이 거의 없는 칸(가장자리)은 건너뛰지 않고 띠로 보지 않음
            if band == i:
                band = i + 1
            continue
        if (~ripe[sel]).mean() >= 0.5:
            if band == i:
                band = i + 1
        else:
            break
    return band / BAND_BINS


def judge(img_bgr, mask, geometry=None):
    """mask: bool (H,W). geometry: modules.c_rule.r1_geometry 결과(dict, k1·up·scale) 또는 None(내부 계산)."""
    mask = mask.astype(bool)
    area = int(mask.sum())
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    px = hsv[mask]
    if area < MIN_AREA:
        return Ripeness("unknown", float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), "too_small")
    red, orange, pink = pixel_classes(px)
    ripe = red | orange | pink
    rr = float(ripe.mean())

    band = float("nan")
    if DECISION == "ratio_or_band" or geometry is not None:
        if geometry is None:
            from modules.c_rule import r1_geometry
            geometry = r1_geometry(mask, img_bgr)
        ripe_map = np.zeros(mask.shape, bool)
        ripe_map[mask] = ripe
        band = white_band_ratio(mask, ripe_map, np.asarray(geometry["k1"], float),
                                np.asarray(geometry["up"], float), float(geometry["scale"]))

    s = px[:, 2].astype(np.int16)
    hh = px[:, 0].astype(np.int16)
    med_v = float(np.median(s))
    med_h = float(np.median(np.where(hh >= 150, hh - 180, hh)))
    out = dict(ripe_ratio=rr, red_ratio=float(red.mean()), orange_ratio=float(orange.mean()),
               pink_ratio=float(pink.mean()), band_ratio=band)
    if rr >= UNRIPE_MAX and med_v < DARK_MED_V and med_h >= BROWN_MED_H:
        return Ripeness("unknown", reason="dark_brown", **out)
    if rr >= RIPE_MIN:
        stage = "ripe"
    elif DECISION == "ratio_or_band" and rr >= BAND_RATIO_FLOOR and band <= BAND_MAX:
        stage = "ripe"
    elif rr >= UNRIPE_MAX:
        stage = "partial"
    else:
        stage = "unripe"
    return Ripeness(stage, **out)
