"""모듈 D 가시율 추정: 보이는 딸기 마스크 하나 → 가려진 부분까지 포함한 전체 딸기 대비 보이는 비율(0~1).

방법 (타원 피팅): 가려진 딸기는 마스크 테두리에 '움푹 파인 곳'(잎이 덮은 자리)이나 '긴 직선'(잎 가장자리)이 생긴다.
진짜 딸기 테두리는 볼록하고 매끈하므로,
  1) 마스크 테두리 점 중 볼록 껍질(convex hull) 위에 있는 점만 남기고 (파인 곳 제외)
  2) 그중 긴 껍질 변(> EDGE_K × √면적) 위의 점은 버린 뒤 (직선 절단 제외)
  3) 남은 점으로 타원을 맞춰 '전체 딸기'로 본다.
가시율 = 마스크 면적 ÷ 타원 면적 ÷ SHAPE_C. SHAPE_C는 안 가려진 딸기에서의 (면적 ÷ 타원 면적) 중앙값
(딸기는 타원이 아니라 원뿔꼴이라 안 가려져도 1이 아님). 0~1로 자른다.

EDGE_K, SHAPE_C 는 학습셋 합성 가림 실험으로 정함 → eval/sim_occlusion.py, results/week12/d_view/
"""
import cv2
import numpy as np

EDGE_K = 0.6
SHAPE_C = 0.8823      # 학습셋 안 가린 딸기 중앙값 (sim_occlusion.py)
METHOD = "hull"        # "contour" | "hull" | "hull_trim" — 합성 실험에서 hull 이 오차 최소 (0.125)


def _hull_trim_points(m, edge_k):
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = np.vstack([c.reshape(-1, 2) for c in cs]).astype(np.float32)
    hull = cv2.convexHull(pts).reshape(-1, 2)
    if len(hull) < 3:
        return pts
    a = hull
    b = np.roll(hull, -1, axis=0)
    seg = b - a
    seglen = np.linalg.norm(seg, axis=1)
    lmax = edge_k * np.sqrt(m.sum())
    # 각 테두리 점에서 가장 가까운 껍질 변과 그 거리
    ap = pts[:, None, :] - a[None, :, :]
    t = np.clip((ap * seg[None]).sum(-1) / np.maximum(seglen ** 2, 1e-6)[None], 0, 1)
    proj = a[None] + t[..., None] * seg[None]
    d = np.linalg.norm(pts[:, None, :] - proj, axis=-1)
    j = d.argmin(1)
    on_hull = d[np.arange(len(pts)), j] <= 1.5
    short = seglen[j] <= lmax
    keep = pts[on_hull & short]
    return keep if len(keep) >= 5 else pts[on_hull] if on_hull.sum() >= 5 else pts


def fit_full_ellipse(mask, method=None, edge_k=None):
    """반환: ((cx,cy),(MA,ma),angle) 또는 None."""
    method = method or METHOD
    edge_k = EDGE_K if edge_k is None else edge_k
    m = mask.astype(np.uint8)
    if m.sum() < 20:
        return None
    if method == "contour":
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts = np.vstack([c.reshape(-1, 2) for c in cs]).astype(np.float32)
    elif method == "hull":
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts = cv2.convexHull(np.vstack(cs)).reshape(-1, 2).astype(np.float32)
    else:
        pts = _hull_trim_points(m, edge_k)
    if len(pts) < 5:
        return None
    return cv2.fitEllipse(pts)


def raw_ratio(mask, method=None, edge_k=None):
    e = fit_full_ellipse(mask, method, edge_k)
    if e is None:
        return float("nan")
    (_, _), (w, h), _ = e
    ea = np.pi * w * h / 4.0
    return float(mask.sum() / max(ea, 1.0))


def visibility(mask, method=None, edge_k=None, shape_c=None):
    r = raw_ratio(mask, method, edge_k)
    c = SHAPE_C if shape_c is None else shape_c
    return float(np.clip(r / c, 0.0, 1.0)) if r == r else float("nan")
