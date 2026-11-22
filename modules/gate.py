"""A → B 사이 거르기: 모듈 A가 낸 딸기 후보 하나를 숙도 판별에 넘길지 정한다.

11주차 영상에서 손가락을 신뢰도 0.26으로 딸기로 잡았고 B가 그대로 완숙이라고 판정했다
(B는 A의 마스크를 의심 없이 씀). 그래서 B 앞에 두 단계를 둔다.

1단계 '딸기가 맞나' (detection gate) → 실패하면 버림
  - 신뢰도 < CONF_MIN                       → reject: low_conf
  - 면적 < AREA_MIN                          → reject: too_small
  - 모양이 실제 딸기 범위 밖 (가로세로비 > ASPECT_MAX 또는 볼록도 < SOLIDITY_MIN) → reject: odd_shape

2단계 '숙도를 믿을 만큼 보이나' (judgeable gate) → 기본값 **꺼짐** (HOLD_OCCLUDED = False)
  - 사진 가장자리에 걸림                      → hold: cut_by_border
  - 가림 의심 (볼록도 < OCCL_SOLIDITY 또는 가장 큰 조각 비율 < OCCL_MAIN_PART) → hold: occluded
  끈 이유: 학습셋 합성 가림 실험(eval/sim_occlusion.py)에서 이 규칙은 샘플의 12.6%를 보류하면서
  덜 익은 딸기를 완숙이라 하는 실수는 243 → 217개로만 줄였다 (J 0.888 → 0.767). 참 가시율로 보류해도 J가 오르지 않았다.
  가림 대응은 보류 대신 여러 프레임 중앙값(modules/view_fusion.py)으로 한다. 로봇이 '다시 보기'를 할 수 있을 때만 켠다.

기준값 근거
  - CONF_MIN: **0.37** — 11주차 모듈 A(runs/segment/strawdi_y11s_restore)로 eval/tune_gate.py 를 검증셋에서 돌려 정함
    (완숙 108/108 유지 + F1 최대). results/week12/gate/conf_threshold.json 에 기록돼 있고 load_conf_threshold()로 읽는다.
    파일이 없을 때만 CONF_MIN_DEFAULT(0.5)를 쓴다. 근거: results/week12/gate/summary.md
  - 모양: 학습셋 딸기 정답 마스크(StrawDI_Db1_noflower, 12,983개, 가려져 조각난 것 포함)의 분포에서
    진짜 딸기 99%가 통과하도록 1/99 백분위로 잡음 (면적 1% = 160px, 볼록도 1% = 0.45, 가로세로비 99% = 3.65)
  - 가림 의심: 같은 분포의 5 백분위 (볼록도 0.70, 가장 큰 조각 픽셀 비율 0.945 → 0.94) — 임시. 사진으로 확인 필요
"""
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONF_FILE = ROOT / "results" / "week12" / "gate" / "conf_threshold.json"

CONF_MIN_DEFAULT = 0.5   # conf_threshold.json 이 없을 때만 쓰는 예비값 (확정값 0.37 은 json 에 있음)
AREA_MIN = 160
ASPECT_MAX = 3.65
SOLIDITY_MIN = 0.45
OCCL_SOLIDITY = 0.70
OCCL_MAIN_PART = 0.94
BORDER_PX = 2
HOLD_OCCLUDED = False


@dataclass
class GateResult:
    decision: str        # "pass" | "hold" | "reject"
    reason: str
    conf: float
    area: int
    solidity: float
    aspect: float
    main_part: float


def load_conf_threshold():
    if CONF_FILE.exists():
        return float(json.loads(CONF_FILE.read_text(encoding="utf-8"))["conf_min"])
    return CONF_MIN_DEFAULT


def shape_features(mask):
    m = mask.astype(np.uint8)
    area = int(m.sum())
    if area == 0:
        return 0, 0.0, 99.0, 0.0
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(np.vstack(cs))
    solidity = area / max(cv2.contourArea(hull), 1.0)
    biggest = max(cs, key=cv2.contourArea)
    w, h = cv2.minAreaRect(biggest)[1]
    aspect = max(w, h) / max(min(w, h), 1.0)
    _, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    main_part = st[1:, cv2.CC_STAT_AREA].max() / area     # 가장 큰 조각의 픽셀 비율 (1 = 한 덩어리)
    return area, float(min(solidity, 1.0)), float(aspect), float(min(main_part, 1.0))


def check(mask, conf, conf_min=None):
    conf_min = load_conf_threshold() if conf_min is None else conf_min
    area, sol, asp, main = shape_features(mask)
    r = lambda d, why: GateResult(d, why, float(conf), area, sol, asp, main)  # noqa: E731
    if conf < conf_min:
        return r("reject", "low_conf")
    if area < AREA_MIN:
        return r("reject", "too_small")
    if asp > ASPECT_MAX or sol < SOLIDITY_MIN:
        return r("reject", "odd_shape")
    if not HOLD_OCCLUDED:
        return r("pass", "")
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    if ys.min() < BORDER_PX or xs.min() < BORDER_PX or ys.max() >= H - BORDER_PX or xs.max() >= W - BORDER_PX:
        return r("hold", "cut_by_border")
    if sol < OCCL_SOLIDITY or main < OCCL_MAIN_PART:
        return r("hold", "occluded")
    return r("pass", "")
