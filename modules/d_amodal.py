"""모듈 D (13주차): 보이는 마스크 하나로 가려진 부분까지 포함한 딸기 전체 모양을 되살린다.

12주차 방식(볼록 껍질에 타원, modules/d_visibility.py)은 잎이 자른 자리도 '딸기 테두리'로 보고 맞춰서 타원이 작아진다.
여기서는 **한쪽 벌점 타원**을 쓴다.
  - 보이는 마스크는 전체 딸기 안에 있어야 한다 → 테두리 점이 타원 '밖'으로 나가면 크게 벌점
  - 잎이 자른 테두리는 전체 딸기보다 안쪽에 생긴다 → 타원 '안'쪽으로 떨어진 점의 벌점은 TAU 에서 멈춘다(잘린 자리는 무시됨)
  - 완전한 딸기의 길이/폭 비와 크기 변화를 약한 사전 정보로 쓴다 (학습셋 완전한 딸기에서 잰 값)
template=True 면 타원 대신 '평균 딸기 윤곽 + 주성분 변형'(학습셋 완전한 딸기에서 배운 모양)을 같은 비용으로 맞춘다.

값(TAU, 가중치, 사전 정보, 모양)은 eval/w13_amodal.py 가 학습셋 합성 가림으로 정해 results/week13/d_amodal/params.json 에 쓴다.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
PARAMS = ROOT / "results" / "week13" / "d_amodal" / "params.json"
DEF = dict(tau=0.06, s_out=0.02, s_in=0.03, w_asp=0.5, w_area=0.35, asp_mu=0.25, asp_sd=0.13, n_pts=90)
_cache = {}


def params():
    if "p" not in _cache:
        q = json.loads(PARAMS.read_text(encoding="utf-8")) if PARAMS.exists() else {}
        if "prof" in q:
            q["prof"] = {k: np.array(v) for k, v in q["prof"].items()}
        _cache["p"] = {**DEF, **q}
    return _cache["p"]


def contour_points(mask, n):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [c.reshape(-1, 2).astype(np.float64) for c in cs if len(c) >= 5]
    if not cs:
        return None
    tot = sum(len(c) for c in cs)
    out = []
    for c in cs:                                             # 조각이 여러 개면 둘레에 비례해서 뽑는다
        k = max(3, int(round(n * len(c) / tot)))
        out.append(c[np.linspace(0, len(c), k, endpoint=False).astype(int)])
    return np.vstack(out)


def radial(pts, th, prof=None):
    """반지름 방향 부호 거리(밖이 +). th = (cx, cy, log a, log b, phi, [b1..])"""
    c, s = np.cos(th[4]), np.sin(th[4])
    d = pts - th[:2]
    x, y = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
    u, v = x / np.exp(th[2]), y / np.exp(th[3])
    r = np.hypot(u, v) + 1e-9
    R = 1.0 if prof is None else profile_at(np.arctan2(v, u), th[5:], prof)
    return (r - R) / r * np.hypot(x, y)


def profile_at(ang, b, prof):
    n = len(prof["mean"])
    f = (ang % (2 * np.pi)) / (2 * np.pi) * n
    i = np.floor(f).astype(int) % n
    w = f - np.floor(f)
    p = prof["mean"] + (np.asarray(b)[:, None] * prof["modes"][:len(b)]).sum(0)
    return p[i] * (1 - w) + p[(i + 1) % n] * w


def residuals(th, pts, sc, p, area0, prof=None, prior_only_shape=True):
    d = radial(pts, th, prof) / sc
    out = np.where(d > 0, d / p["s_out"], 0.0)
    out = np.sign(out) * np.sqrt(2 * (np.sqrt(1 + out ** 2) - 1))                   # 부드러운 절댓값
    din = np.where(d < 0, -d, 0.0)
    inn = p["tau"] / p["s_in"] * np.tanh(din / p["tau"])
    k = np.sqrt(len(pts))
    asp = (max(th[2], th[3]) - min(th[2], th[3]) - p["asp_mu"]) / p["asp_sd"] * p["w_asp"] * k / 3
    lar = (np.log(np.pi) + th[2] + th[3] - np.log(area0)) * p["w_area"] * k / 3
    extra = [asp, lar]
    if prof is not None:
        extra += list(np.asarray(th[5:]) / prof["sd"][:len(th) - 5] * 0.35 * k / 3)
    return np.concatenate([out, inn, extra])


def ell_to_th(e):
    (cx, cy), (w, h), a = e
    return np.array([cx, cy, np.log(max(w, 2) / 2), np.log(max(h, 2) / 2), np.deg2rad(a)])


def th_to_mask(th, shape, prof=None, n=180):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    R = 1.0 if prof is None else profile_at(t, th[5:], prof)
    u, v = np.cos(t) * R * np.exp(th[2]), np.sin(t) * R * np.exp(th[3])
    c, s = np.cos(th[4]), np.sin(th[4])
    pts = np.stack([th[0] + u * c - v * s, th[1] + u * s + v * c], 1)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], 1, shift=4)
    return m.astype(bool), pts


def fit(mask, template=False, p=None, n_refine=3):
    """반환 dict(th, cost, prof) 또는 None."""
    key, base, p = ("shape" if template else "ellipse"), params(), (p or {})
    p = {**base, **base.get(key, {}), **p, **p.get(key, {})}          # 넘겨준 값이 저장된 값을 이긴다
    pts = contour_points(mask, p["n_pts"])
    if pts is None or len(pts) < 8:
        return None
    area = float(mask.sum())
    sc = np.sqrt(area)
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    inits = []
    if len(hull) >= 5:
        inits.append(ell_to_th(cv2.fitEllipse(hull)))
    n = len(pts)
    for frac in (0.4, 0.55, 0.7):                            # 이어진 테두리 조각에 타원을 맞춰 시작값으로 쓴다
        k = max(8, int(n * frac))
        for st in range(0, n, max(1, n // 12)):
            arc = pts[np.arange(st, st + k) % n].astype(np.float32)
            try:
                th = ell_to_th(cv2.fitEllipseDirect(arc))
            except cv2.error:
                continue
            a, b = np.exp(th[2]), np.exp(th[3])
            if np.isfinite(th).all() and max(a, b) / min(a, b) < 2.2 and 0.8 * area < np.pi * a * b < 5 * area:
                inits.append(th)
    if not inits:
        return None
    area0 = area
    prof = p.get("prof") if template else None
    cost = lambda t: float((residuals(t, pts, sc, p, area0) ** 2).sum())  # noqa: E731
    inits = sorted(inits, key=cost)[:n_refine]
    best = None
    for th in inits:
        r = least_squares(residuals, th, args=(pts, sc, p, area0), method="trf", max_nfev=60,
                          x_scale=np.array([sc, sc, 1, 1, 1]) * 0.1 + 1e-9)
        if best is None or r.cost < best.cost:
            best = r
    th = best.x
    if prof is not None:
        # 방향: 긴 축을 세로로 두고 꽃받침이 위/아래인 두 경우 모두 시도
        if th[2] > th[3]:
            th = np.array([th[0], th[1], th[3], th[2], th[4] + np.pi / 2])
        nb = len(prof["modes"])
        bt = None
        for flip in (0.0, np.pi):
            t0 = np.concatenate([th[:4], [th[4] + flip], np.zeros(nb)])
            r = least_squares(residuals, t0, args=(pts, sc, p, area0, prof), method="trf", max_nfev=60,
                              x_scale=np.concatenate([np.array([sc, sc, 1, 1, 1]) * 0.1, np.full(nb, 0.05)]))
            if bt is None or r.cost < bt.cost:
                bt = r
        best, th = bt, bt.x
    return dict(th=th, cost=float(best.cost), prof=prof)


def complete(mask, template=False, p=None):
    """→ (되살린 전체 마스크, 윤곽점) — 보이는 마스크는 항상 포함한다."""
    f = fit(mask, template, p)
    if f is None:
        return mask.copy(), None
    m, pts = th_to_mask(f["th"], mask.shape, f["prof"])
    return m | mask, pts
