"""모듈 C 규칙 기준선: 딸기 마스크 하나 → K0(절단점), K1(꽃받침 중심) 추정.

  python modules/c_rule.py          # 학습셋으로 α·β 맞추고 검증셋 평가 -> results/week12/c_train/

R0 (가장 단순): K1 = 박스 위쪽 가운데, K0 = K1에서 위로 β × 박스 높이
R1 (긴 축): 마스크 픽셀 PCA로 긴 축을 구하고, 양 끝 중 마스크 바로 바깥에 초록(꽃받침) 픽셀이 더 많은 쪽을
            꼭지 쪽으로 본다(비슷하면 이미지상 위쪽 끝). 그 끝점 = K1, 축 방향 바깥으로 α × 과실 길이 = K0

α·β: 학습셋 K0 visibility 2 라벨만으로, 정규화 오차(거리 ÷ √마스크면적) 중앙값이 최소가 되게 그리드 서치.
테스트셋은 이 스크립트에서 채점하지 않는다 (--split test 는 거부).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "dataset" / "StrawDI_Db1_noflower"
OUT = ROOT / "results" / "week12" / "c_train"

# 초록(꽃받침) 픽셀: OpenCV HSV
GREEN_H = (35, 90)
GREEN_S_MIN = 60
GREEN_V_MIN = 40
RING_K = 0.15          # 꽃받침을 찾는 고리 폭 = 0.15 × 과실 길이 (최소 4px)
END_K = 0.30           # 양 끝 영역 = 축 위치가 끝에서 0.30 × 과실 길이 이내
TIE_RATIO = 0.2        # 두 끝의 초록 수 차이가 큰 쪽의 20% 이내면 '비슷' → 위쪽 끝

BETA_GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)
ALPHA_GRID = np.round(np.arange(0.0, 0.8001, 0.01), 2)


# ---------------------------------------------------------------- 규칙
def r0_geometry(mask):
    ys, xs = np.nonzero(mask)
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return {"k1": np.array([(x1 + x2) / 2, float(y1)]), "up": np.array([0.0, -1.0]), "scale": float(y2 - y1)}


def r1_geometry(mask, img_bgr):
    """꼭지 끝점(K1), 바깥 방향 단위벡터, 과실 길이."""
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = pts.mean(0)
    cov = np.cov((pts - c).T)
    w, v = np.linalg.eigh(cov)
    u = v[:, np.argmax(w)]                       # 긴 축 방향
    t = (pts - c) @ u
    tmin, tmax = t.min(), t.max()
    L = float(tmax - tmin)
    # 마스크 바로 바깥 고리의 초록 픽셀
    r = max(4, int(round(RING_K * L)))
    x0, y0 = max(xs.min() - r - 1, 0), max(ys.min() - r - 1, 0)
    x1, y1 = min(xs.max() + r + 2, mask.shape[1]), min(ys.max() + r + 2, mask.shape[0])
    sub = mask[y0:y1, x0:x1].astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ring = (cv2.dilate(sub, k) > 0) & (sub == 0)
    hsv = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    h, s, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = ring & (h >= GREEN_H[0]) & (h <= GREEN_H[1]) & (s >= GREEN_S_MIN) & (vv >= GREEN_V_MIN)
    gy, gx = np.nonzero(green)
    gt = (np.stack([gx + x0, gy + y0], 1) - c) @ u if len(gx) else np.zeros(0)
    n_max = int((gt >= tmax - END_K * L).sum())      # +u 쪽 끝
    n_min = int((gt <= tmin + END_K * L).sum())      # -u 쪽 끝
    end_max, end_min = c + tmax * u, c + tmin * u
    if abs(n_max - n_min) <= TIE_RATIO * max(n_max, n_min, 1):
        tip_is_max = end_max[1] < end_min[1]          # 비슷하면 이미지상 위쪽(y 작은) 끝
        how = "tie"
    else:
        tip_is_max = n_max > n_min
        how = "green"
    k1 = end_max if tip_is_max else end_min
    out_dir = u if tip_is_max else -u
    return {"k1": k1, "up": out_dir, "scale": L, "how": how, "green": (n_max, n_min)}


def predict(geom, k):
    """geom: r0/r1_geometry 결과, k: β 또는 α → (K0, K1)."""
    return geom["k1"] + k * geom["scale"] * geom["up"], geom["k1"]


# ---------------------------------------------------------------- 데이터
def load_rows(split):
    if split == "test":
        raise SystemExit("테스트셋은 이 단계에서 채점하지 않습니다.")
    with open(ROOT / "labels" / "k0_labels.csv", encoding="utf-8") as fp:
        labs = {(r["split"], r["image_path"], r["instance_id"]): r for r in csv.DictReader(fp)}
    with open(ROOT / "labels" / "k0_targets.csv", encoding="utf-8") as fp:
        tg = [t for t in csv.DictReader(fp) if t["split"] == split]
    rows = []
    for t in tg:
        r = labs.get((t["split"], t["image_path"], t["instance_id"]))
        if r and r["status"] == "labeled":
            rows.append({**t, **{k: r[k] for k in ("k0_x", "k0_y", "k0_v", "k1_x", "k1_y", "k1_v")}})
    return rows


def geometries(rows):
    """각 딸기의 R0/R1 기하 계산 (사진 단위로 읽기)."""
    out, cache = [], {}
    for r in rows:
        key = r["image_path"]
        if key not in cache:
            cache.clear()
            name = Path(key).name
            cache[key] = (cv2.imread(str(ROOT / key)),
                          cv2.imread(str(CLEAN / r["split"] / "label" / name), cv2.IMREAD_UNCHANGED))
        img, lab = cache[key]
        m = lab == int(r["instance_id"])
        out.append({"r0": r0_geometry(m), "r1": r1_geometry(m, img), "norm": float(np.sqrt(m.sum()))})
    return out


# ---------------------------------------------------------------- 평가
def err(p, x, y, norm):
    return float(np.hypot(p[0] - x, p[1] - y) / norm)


def stats(e):
    e = np.asarray(e, float)
    if len(e) == 0:
        return {"n": 0, "mean": None, "median": None, "pck10": None, "pck20": None}
    return {"n": int(len(e)), "mean": float(e.mean()), "median": float(np.median(e)),
            "pck10": float((e <= 0.1).mean()), "pck20": float((e <= 0.2).mean())}


def fit(rows, geos, method, grid):
    idx = [i for i, r in enumerate(rows) if int(r["k0_v"]) == 2]
    best = None
    curve = []
    for k in grid:
        e = [err(predict(geos[i][method], k)[0], float(rows[i]["k0_x"]), float(rows[i]["k0_y"]), geos[i]["norm"])
             for i in idx]
        med = float(np.median(e))
        curve.append((float(k), med))
        if best is None or med < best[1]:
            best = (float(k), med)
    return best, curve, len(idx)


def evaluate(rows, geos, method, k):
    """K0: visibility 2 / 1 / 1+2 따로, K1: 찍은 것만."""
    res = {}
    for name, vs in (("k0_v2", {2}), ("k0_v1", {1}), ("k0_v12", {1, 2})):
        res[name] = stats([err(predict(g[method], k)[0], float(r["k0_x"]), float(r["k0_y"]), g["norm"])
                           for r, g in zip(rows, geos) if int(r["k0_v"]) in vs])
    res["k1"] = stats([err(predict(g[method], k)[1], float(r["k1_x"]), float(r["k1_y"]), g["norm"])
                       for r, g in zip(rows, geos) if int(r["k1_v"]) > 0])
    return res


def per_instance(rows, geos, params):
    """검증 스크립트에서 쓰도록 딸기별 예측 반환."""
    out = []
    for r, g in zip(rows, geos):
        p0, q0 = predict(g["r0"], params["beta"])
        p1, q1 = predict(g["r1"], params["alpha"])
        out.append({"R0": (p0, q0), "R1": (p1, q1)})
    return out


def fmt(x, pct=False):
    if x is None:
        return "-"
    return f"{100 * x:.1f}%" if pct else f"{x:.3f}"


def table_rows(name, res):
    """같은 표 형식: 방법 | 대상 | n | 평균 | 중앙값 | PCK@0.1 | PCK@0.2"""
    lines = []
    for key, label in (("k0_v2", "K0 보임(2)"), ("k0_v1", "K0 애매(1)"), ("k0_v12", "K0 보임+애매"), ("k1", "K1 꽃받침")):
        s = res[key]
        lines.append(f"| {name} | {label} | {s['n']} | {fmt(s['mean'])} | {fmt(s['median'])} | "
                     f"{fmt(s['pck10'], True)} | {fmt(s['pck20'], True)} |")
    return lines


TABLE_HEAD = ["| 방법 | 대상 | n | 평균 오차 | 중앙값 | PCK@0.1 | PCK@0.2 |", "|---|---|---:|---:|---:|---:|---:|"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tr = load_rows("train")
    tr_g = geometries(tr)
    (beta, b_med), b_curve, n_fit = fit(tr, tr_g, "r0", BETA_GRID)
    (alpha, a_med), a_curve, _ = fit(tr, tr_g, "r1", ALPHA_GRID)
    ties = sum(g["r1"]["how"] == "tie" for g in tr_g)
    params = {"beta": beta, "alpha": alpha, "fit_split": "train", "fit_n_k0_v2": n_fit,
              "train_median_err_r0": b_med, "train_median_err_r1": a_med,
              "r1_tie_ratio_train": ties / len(tr_g),
              "green_hsv": {"h": GREEN_H, "s_min": GREEN_S_MIN, "v_min": GREEN_V_MIN},
              "ring_k": RING_K, "end_k": END_K, "tie_ratio": TIE_RATIO}
    (out / "rule_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "rule_grid_curve.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["method", "k", "train_median_norm_err"])
        w.writerows([("R0_beta", k, m) for k, m in b_curve] + [("R1_alpha", k, m) for k, m in a_curve])

    va = load_rows("val")
    va_g = geometries(va)
    res = {"R0": evaluate(va, va_g, "r0", beta), "R1": evaluate(va, va_g, "r1", alpha)}
    (out / "rule_val_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"β = {beta} (학습 중앙값 {b_med:.3f}), α = {alpha} (학습 중앙값 {a_med:.3f}), 학습 K0 보임 {n_fit}개")
    print(f"R1 꼭지 방향 '비슷→위쪽' 처리 비율(학습): {100 * ties / len(tr_g):.1f}%")
    print("\n".join(TABLE_HEAD + table_rows("R0", res["R0"]) + table_rows("R1", res["R1"])))


if __name__ == "__main__":
    sys.exit(main())
