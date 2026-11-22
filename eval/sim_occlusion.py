"""가림·각도 합성 실험 (정지 사진 StrawDI로 할 수 있는 범위). 학습셋으로 정하고 검증셋으로 확인한다.

  python eval/sim_occlusion.py      # -> results/week12/d_view/

기준 딸기: 학습/검증 절단점 라벨 사진(358+α장)의 딸기 중 가리지 않은 것 (gate 통과: 가장자리 X, 볼록도 >= 0.70, 한 덩어리)
가림 합성: 마스크를 잎 모양 타원(50%) 또는 직선 가장자리(50%)로 잘라 '보이는 마스크'를 만든다. 참 가시율 = 남은 면적 ÷ 원래 면적.
  사진 픽셀은 그대로라 숙도·가시율 계산은 잘린 마스크로만 바뀐다 (실제 잎이 덮은 것과 같은 효과).

실험 1 가시율 추정(모듈 D) 방식 선택: 참 가시율과의 평균 절대 오차(MAE) 최소 (학습)
실험 2 한 장 판정의 보류 기준 v*: 추정 가시율 < v* 이면 보류. 선택 기준(미리 정함)
       J = (기준이 완숙인 딸기 중 보류 안 되고 완숙 판정 비율) − (기준이 완숙 아닌 딸기 중 보류 안 되고 완숙 판정 비율)
       '기준' = 가리지 않은 원래 마스크에 같은 B 규칙을 돌린 결과 (가림 때문에 판정이 바뀌는지를 본다)
실험 3 여러 프레임 합치기 시뮬레이션: 딸기마다 8프레임(거리 배율 0.6~1.4배 → 면적 0.36~1.96배, 무작위 가림, 20%는 안 가림)
       방식: 무작위 1장 / 면적 최대 1장(처음 아이디어) / 가시율 최대 1장 / 가시율 v* 이상 프레임들의 중앙값·25% 분위수
       선택 기준 J (위와 같음). 보류 = 쓸 프레임이 하나도 없음
한계: 2D 마스크를 자르는 합성이라 '딸기 뒷면이 덜 익은' 3D 각도 문제는 재현하지 못한다. 실제 잎의 그림자·색 번짐도 없다.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import modules.b_ripeness as B  # noqa: E402
import modules.d_visibility as D  # noqa: E402
from modules import gate as G  # noqa: E402
from eval.val_b import load_instances  # noqa: E402

OUT = ROOT / "results" / "week12" / "d_view"
N_OCC = 6
N_FRAMES = 8
D_VARIANTS = [("contour", None), ("hull", None)] + [("hull_trim", k) for k in (0.3, 0.45, 0.6, 0.8, 1.0)]
V_GRID = np.round(np.arange(0.0, 0.951, 0.05), 2)


def occlude(mask, rng):
    ys, xs = np.nonzero(mask)
    cx, cy = xs.mean(), ys.mean()
    R = np.sqrt(mask.sum() / np.pi)
    H, W = mask.shape
    yy, xx = np.mgrid[0:H, 0:W]
    th = rng.uniform(0, 2 * np.pi)
    if rng.random() < 0.5:                      # 잎: 타원
        dist = rng.uniform(0.5, 1.6) * R
        ex, ey = cx + dist * np.cos(th), cy + dist * np.sin(th)
        a, b = rng.uniform(0.6, 1.6) * R, rng.uniform(0.3, 0.9) * R
        phi = rng.uniform(0, np.pi)
        dx, dy = xx - ex, yy - ey
        u = dx * np.cos(phi) + dy * np.sin(phi)
        v = -dx * np.sin(phi) + dy * np.cos(phi)
        occ = (u / a) ** 2 + (v / b) ** 2 <= 1
    else:                                       # 직선 가장자리 (잎 가장자리·다른 딸기)
        off = rng.uniform(-0.2, 1.0) * R
        occ = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th) > off
    vis = mask & ~occ
    return vis, float(vis.sum() / mask.sum())


def base_set(insts):
    out = []
    for it in insts:
        g = G.check(it["mask"], 1.0, conf_min=0.0)
        if g.decision == "pass":
            ys, xs = np.nonzero(it["mask"])     # 메모리: 딸기 주변만 잘라 둔다 (가장자리 안 걸린 딸기만 남음)
            pad = 8
            y0, y1 = max(ys.min() - pad, 0), ys.max() + pad + 1
            x0, x1 = max(xs.min() - pad, 0), xs.max() + pad + 1
            it["mask"] = it["mask"][y0:y1, x0:x1].copy()
            it["img"] = it["img"][y0:y1, x0:x1].copy()
            it.pop("px", None)
            it["base"] = B.judge(it["img"], it["mask"])
            if it["base"].stage != "unknown":
                out.append(it)
    return out


def make_samples(base, seed):
    rng = np.random.default_rng(seed)
    S = []
    for bi, it in enumerate(base):
        S.append(dict(bi=bi, mask=it["mask"], true_vis=1.0))
        n = 0
        tries = 0
        while n < N_OCC and tries < 50:
            tries += 1
            vm, tv = occlude(it["mask"], rng)
            if 0.25 <= tv < 0.98 and vm.sum() >= B.MIN_AREA:
                S.append(dict(bi=bi, mask=vm, true_vis=tv))
                n += 1
    return S


def is_ripe_base(it):
    return it["base"].stage == "ripe"


def jscore(items):
    """items: (base_ripe, kept, pred_ripe)."""
    pos = [x for x in items if x[0]]
    neg = [x for x in items if not x[0]]
    tpr = sum(k and p for _, k, p in pos) / max(len(pos), 1)
    fpr = sum(k and p for _, k, p in neg) / max(len(neg), 1)
    hold = sum(not k for _, k, _ in items) / max(len(items), 1)
    return dict(J=tpr - fpr, ripe_kept_correct=tpr, false_ripe=fpr, hold=hold,
                n_pos=len(pos), n_neg=len(neg),
                false_ripe_n=sum(k and p for _, k, p in neg), ripe_hit_n=sum(k and p for _, k, p in pos))


def run_split(split, seed, cfg=None):
    insts = load_instances(split)
    base = base_set(insts)
    S = make_samples(base, seed)
    for s in S:
        it = base[s["bi"]]
        s["stage"] = B.judge(it["img"], s["mask"]).stage
        s["raw"] = {f"{m}:{k}": D.raw_ratio(s["mask"], m, k) for m, k in D_VARIANTS}
        _, sol, _, main = G.shape_features(s["mask"])
        s["gate_hold"] = sol < G.OCCL_SOLIDITY or main < G.OCCL_MAIN_PART
    return base, S


def main():
    if "--split" in sys.argv and "test" in sys.argv:
        sys.exit("테스트셋은 쓰지 않는다.")
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    tr_base, tr = run_split("train", 0)
    va_base, va = run_split("val", 1)
    print(f"base train {len(tr_base)} samples {len(tr)} | val {len(va_base)} samples {len(va)}")

    # ---- 실험 1: 가시율 추정 방식
    d_rows = []
    for m, k in D_VARIANTS:
        key = f"{m}:{k}"
        c = float(np.nanmedian([s["raw"][key] for s in tr if s["true_vis"] == 1.0]))
        row = dict(method=key, shape_c=round(c, 4))
        for split, S in (("train", tr), ("val", va)):
            est = np.array([np.clip(s["raw"][key] / c, 0, 1) for s in S])
            tv = np.array([s["true_vis"] for s in S])
            ok = ~np.isnan(est)
            row[f"{split}_mae"] = round(float(np.abs(est[ok] - tv[ok]).mean()), 4)
            occ = ok & (tv < 1.0)
            row[f"{split}_mae_occluded"] = round(float(np.abs(est[occ] - tv[occ]).mean()), 4)
            row[f"{split}_corr"] = round(float(np.corrcoef(est[ok], tv[ok])[0, 1]), 4)
        d_rows.append(row)
    d_rows.sort(key=lambda r: r["train_mae"])
    best_d = d_rows[0]
    m_best, k_best = best_d["method"].split(":")
    k_best = None if k_best == "None" else float(k_best)
    c_best = best_d["shape_c"]
    for S in (tr, va):
        for s in S:
            r = s["raw"][best_d["method"]]
            s["est_vis"] = float(np.clip(r / c_best, 0, 1)) if r == r else 0.0
    report["d_variants"] = d_rows
    report["d_chosen"] = dict(method=m_best, edge_k=k_best, shape_c=c_best)
    print("D chosen", report["d_chosen"], "train MAE", best_d["train_mae"], "val MAE", best_d["val_mae"])

    # 참 가시율 구간별: 가림만으로 판정이 바뀌는 비율 (보류 없이)
    bins = [(0.25, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.98), (1.0, 1.01)]
    flip = []
    for lo, hi in bins:
        for split, S, base in (("train", tr, tr_base), ("val", va, va_base)):
            sel = [s for s in S if lo <= s["true_vis"] < hi]
            nr = [s for s in sel if not is_ripe_base(base[s["bi"]])]
            rp = [s for s in sel if is_ripe_base(base[s["bi"]])]
            flip.append(dict(split=split, true_vis=f"{lo:.2f}-{min(hi,1):.2f}", n=len(sel),
                             not_ripe_to_ripe=f"{sum(s['stage']=='ripe' for s in nr)}/{len(nr)}",
                             ripe_to_not=f"{sum(s['stage']!='ripe' for s in rp)}/{len(rp)}",
                             stage_changed=f"{sum(s['stage']!=base[s['bi']]['base'].stage for s in sel)}/{len(sel)}"))
    report["flip_by_visibility"] = flip

    # ---- 실험 2: 한 장 판정의 보류 기준
    v_rows = []
    for v in V_GRID:
        row = dict(v_star=float(v))
        for split, S, base in (("train", tr, tr_base), ("val", va, va_base)):
            items = [(is_ripe_base(base[s["bi"]]), s["est_vis"] >= v, s["stage"] == "ripe") for s in S]
            sc = jscore(items)
            row.update({f"{split}_{k}": (round(x, 4) if isinstance(x, float) else x) for k, x in sc.items()})
        v_rows.append(row)
    # 참고: 가시율을 정확히 안다면(참 가시율로 보류) — 가시율 추정을 개선할 가치가 있는지 보기 위한 상한
    oracle = []
    for v in V_GRID:
        items = [(is_ripe_base(tr_base[s["bi"]]), s["true_vis"] >= v, s["stage"] == "ripe") for s in tr]
        sc = jscore(items)
        oracle.append(dict(v_star=float(v), **{k: (round(x, 4) if isinstance(x, float) else x) for k, x in sc.items()}))
    report["single_hold_oracle_train"] = oracle
    # gate.py 의 임시 가림 보류 규칙(볼록도 < 0.70 또는 가장 큰 조각 < 0.94)
    gh = {}
    for split, S, base in (("train", tr, tr_base), ("val", va, va_base)):
        gh[split] = jscore([(is_ripe_base(base[s["bi"]]), not s["gate_hold"], s["stage"] == "ripe") for s in S])
    report["gate_occlusion_hold"] = gh
    print("gate hold rule J", gh["train"]["J"], gh["val"]["J"])
    best_v = sorted(v_rows, key=lambda r: (-r["train_J"], r["v_star"]))[0]
    v_star = best_v["v_star"]
    report["single_hold"] = dict(v_star=v_star, at=best_v)
    print("v* =", v_star, "train J", best_v["train_J"], "val J", best_v["val_J"])

    # ---- 실험 3: 여러 프레임
    def frames_for(base, seed):
        rng = np.random.default_rng(seed)
        F = []
        for bi, it in enumerate(base):
            fr = []
            while len(fr) < N_FRAMES:
                scale = rng.uniform(0.6, 1.4)
                if rng.random() < 0.2:
                    vm, tv = it["mask"], 1.0
                else:
                    vm, tv = occlude(it["mask"], rng)
                    if vm.sum() < B.MIN_AREA or tv < 0.25:
                        continue
                r = B.judge(it["img"], vm)
                rr = D.raw_ratio(vm, m_best, k_best)
                ev = float(np.clip(rr / c_best, 0, 1)) if rr == rr else 0.0
                fr.append(dict(area=vm.sum() * scale ** 2, est_vis=ev, true_vis=tv,
                               ratio=r.ripe_ratio, stage=r.stage))
            F.append(fr)
        return F

    def decide(fr, how, rng):
        if how == "random":
            f = fr[rng.integers(len(fr))]
            return True, f["stage"] == "ripe"
        if how == "max_area":
            f = max(fr, key=lambda f: f["area"])
            return True, f["stage"] == "ripe"
        if how == "max_vis":
            f = max(fr, key=lambda f: f["est_vis"])
            return True, f["stage"] == "ripe"
        if how.startswith("median_first"):
            fr = fr[:int(how.rsplit("_", 1)[1])]
            how = "median_vis"
        good = [f for f in fr if f["est_vis"] >= v_star and f["stage"] != "unknown"]
        if not good:
            return False, False
        rs = np.array([f["ratio"] for f in good])
        q = {"median_vis": 50, "q25_vis": 25}[how]
        return True, float(np.percentile(rs, q)) >= B.RIPE_MIN

    strategies = ["random", "max_area", "max_vis", "median_vis", "q25_vis",
                  "median_first_2", "median_first_3", "median_first_5"]
    mf = []
    Ftr, Fva = frames_for(tr_base, 10), frames_for(va_base, 11)
    for how in strategies:
        row = dict(strategy=how)
        for split, F, base in (("train", Ftr, tr_base), ("val", Fva, va_base)):
            rng = np.random.default_rng(99)
            items = []
            for it, fr in zip(base, F):
                k, p = decide(fr, how, rng)
                items.append((is_ripe_base(it), k, p))
            sc = jscore(items)
            row.update({f"{split}_{k}": (round(x, 4) if isinstance(x, float) else x) for k, x in sc.items()})
        mf.append(row)
        print(how, "train J", row["train_J"], "val J", row["val_J"])
    best_mf = sorted([r for r in mf if not r["strategy"].startswith("median_first")], key=lambda r: -r["train_J"])[0]
    report["multi_frame"] = mf
    report["multi_frame_chosen"] = best_mf["strategy"]

    (OUT / "sim_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=lambda o: o.item()), encoding="utf-8")
    for name, rows in (("d_variants.csv", d_rows), ("single_hold_curve.csv", v_rows), ("multi_frame.csv", mf),
                       ("flip_by_visibility.csv", flip)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    params = dict(d_method=m_best, d_edge_k=k_best, d_shape_c=c_best, hold_v_star=v_star,
                  multi_frame=best_mf["strategy"], note="학습셋 합성 가림으로 선택, 검증셋 확인. 테스트셋 미사용")
    (OUT / "view_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(params, ensure_ascii=False))


if __name__ == "__main__":
    main()
