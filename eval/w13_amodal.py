"""13주차 모듈 D — 타원 피팅으로 가려진 딸기 모양 되살리기 (합성 가림 실험). 테스트셋은 쓰지 않는다.

  python eval/w13_amodal.py tune     # 학습셋: 사전 정보·모양 학습 + TAU 고르기 → results/week13/d_amodal/params.json
  python eval/w13_amodal.py eval     # 검증셋: 확정한 값으로 1회 확인 (+ 학습셋 표) → results/week13/d_amodal/metrics.json
  python eval/w13_amodal.py figs     # 발표 그림

정답: '완전한 딸기'(사진 가장자리 X, 볼록도 ≥ 0.93, 한 덩어리 ≥ 0.99, 면적 ≥ 1500px)의 원래 마스크 = 전체 모양.
      학습은 절단점 라벨 사진 345장, 검증은 33장. 사진이 겹치지 않는다.
가림: 12주차 occlude(잎 모양 타원 / 직선) + 다른 딸기 마스크로 가리기, 세 종류를 같은 비율로. 참 가시율 0.25~0.98.
지표: 되살린 모양과 전체 모양의 IoU, 가려진 부분만의 IoU, 가시율 오차(평균 절대 오차), 긴 축 길이 오차(%).
      12주차 방식은 가시율만 썼으므로 같은 샘플로 다시 계산해 나란히 둔다.
고르는 기준 (결과 보기 전에 정함): 학습셋 IoU 평균이 가장 높은 설정. 검증셋은 확인만.
"""
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules import d_amodal as A  # noqa: E402
from modules import d_visibility as D  # noqa: E402

OUT = ROOT / "results" / "week13" / "d_amodal"
CLEAN = ROOT / "dataset" / "StrawDI_Db1_noflower"
PAD = 140
METHODS = ["none", "contour12", "hull12", "ellipse13", "shape13"]
KO = {"none": "복원 안 함", "contour12": "테두리 타원", "hull12": "볼록 껍질 타원 (12주차)", "ellipse13": "한쪽 벌점 타원 (13주차)",
      "shape13": "한쪽 벌점 딸기 모양 (13주차)"}


def images(split):
    import csv
    with open(ROOT / "labels" / "k0_labels.csv", encoding="utf-8") as fp:
        return sorted({r["image_path"] for r in csv.DictReader(fp) if r["split"] == split})


def full_berries(split):
    out = []
    for ip in images(split):
        lab = cv2.imread(str(CLEAN / split / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED)
        H, W = lab.shape
        for i in np.unique(lab):
            if i == 0:
                continue
            m = (lab == i)
            ys, xs = np.nonzero(m)
            if len(xs) < 1500 or xs.min() < 3 or ys.min() < 3 or xs.max() > W - 4 or ys.max() > H - 4:
                continue
            u = m.astype(np.uint8)
            n, _, st, _ = cv2.connectedComponentsWithStats(u, connectivity=8)
            if st[1:, 4].max() / len(xs) < 0.99:
                continue
            cs, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            hull = cv2.convexHull(np.vstack(cs))
            if len(xs) / max(cv2.contourArea(hull), 1) < 0.93:
                continue
            cr = np.zeros((ys.max() - ys.min() + 1 + 2 * PAD, xs.max() - xs.min() + 1 + 2 * PAD), bool)
            cr[PAD:-PAD, PAD:-PAD] = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            out.append(dict(image=ip, iid=int(i), mask=cr, x0=int(xs.min()) - PAD, y0=int(ys.min()) - PAD))
    return out


def occlude(m, rng, kind, bank):
    ys, xs = np.nonzero(m)
    cx, cy = xs.mean(), ys.mean()
    R = np.sqrt(m.sum() / np.pi)
    H, W = m.shape
    yy, xx = np.mgrid[0:H, 0:W]
    th = rng.uniform(0, 2 * np.pi)
    if kind == "leaf":
        d = rng.uniform(0.5, 1.6) * R
        ex, ey = cx + d * np.cos(th), cy + d * np.sin(th)
        a, b = rng.uniform(0.6, 1.6) * R, rng.uniform(0.3, 0.9) * R
        ph = rng.uniform(0, np.pi)
        dx, dy = xx - ex, yy - ey
        u, v = dx * np.cos(ph) + dy * np.sin(ph), -dx * np.sin(ph) + dy * np.cos(ph)
        occ = (u / a) ** 2 + (v / b) ** 2 <= 1
    elif kind == "edge":
        occ = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th) > rng.uniform(-0.2, 1.0) * R
    else:                                                   # 다른 딸기
        o = bank[rng.integers(len(bank))]
        oy, ox = np.nonzero(o)
        s = rng.uniform(0.8, 1.2) * R / np.sqrt(o.sum() / np.pi)
        d = rng.uniform(0.6, 1.7) * R
        M = np.array([[s, 0, cx + d * np.cos(th) - s * ox.mean()], [0, s, cy + d * np.sin(th) - s * oy.mean()]], np.float32)
        occ = cv2.warpAffine(o.astype(np.uint8), M, (W, H)) > 0
    return m & ~occ


def make_samples(base, seed, per=2):
    rng = np.random.default_rng(seed)
    bank = [b["mask"] for b in base]
    S = []
    for bi, b in enumerate(base):
        for kind in ("leaf", "edge", "berry"):
            n = t = 0
            while n < per and t < 60:
                t += 1
                v = occlude(b["mask"], rng, kind, bank)
                tv = v.sum() / b["mask"].sum()
                if 0.25 <= tv < 0.98 and v.sum() >= 400:
                    S.append(dict(bi=bi, kind=kind, vis=v, tv=float(tv)))
                    n += 1
        S.append(dict(bi=bi, kind="full", vis=b["mask"], tv=1.0))
    return S


def length(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (_, _), (w, h), _ = cv2.minAreaRect(np.vstack(cs))
    return max(w, h)


def restore(method, vis, p=None):
    if method == "none":
        return vis
    if method in ("contour12", "hull12"):
        e = D.fit_full_ellipse(vis, "contour" if method == "contour12" else "hull")
        if e is None:
            return vis
        m, _ = A.th_to_mask(A.ell_to_th(e), vis.shape)
        return m | vis
    return A.complete(vis, template=(method == "shape13"), p=p)[0]


def one(args):
    method, vis, full, tv, p = args
    t0 = time.perf_counter()
    r = restore(method, vis, p)
    ms = 1000 * (time.perf_counter() - t0)
    inter, uni = (r & full).sum(), (r | full).sum()
    hid = full & ~vis
    rh = r & ~vis
    hi = float((rh & hid).sum() / max((rh | hid).sum(), 1)) if hid.sum() > 50 else np.nan
    L = length(full)
    return dict(iou=float(inter / uni), hid=hi, est=float(vis.sum() / max(r.sum(), 1)), tv=tv, dlen=float(abs(length(r) - L) / L), ms=ms)


def run_all(S, base, methods, p=None, ex=None):
    res = {}
    for m in methods:
        jobs = [(m, s["vis"], base[s["bi"]]["mask"], s["tv"], p) for s in S]
        res[m] = list(ex.map(one, jobs, chunksize=32)) if ex else [one(j) for j in jobs]
    return res


BINS = [(0.25, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.98)]


def summarize(S, rs):
    occ = [i for i, s in enumerate(S) if s["kind"] != "full"]
    full = [i for i, s in enumerate(S) if s["kind"] == "full"]
    g = lambda k, ii: float(np.nanmean([rs[i][k] for i in ii]))  # noqa: E731
    out = dict(n=len(occ), n_full=len(full), iou=g("iou", occ), hid=g("hid", occ), dlen=g("dlen", occ), ms=g("ms", occ), iou_full=g("iou", full))
    c = float(np.median([rs[i]["est"] for i in full]))         # 완전한 딸기에서 추정 가시율이 1이 되게 하는 보정 (12주차 SHAPE_C 와 같은 역할)
    est = np.clip(np.array([rs[i]["est"] for i in occ]) / c, 0, 1)
    tv = np.array([rs[i]["tv"] for i in occ])
    out["vis_c"], out["vis_mae"], out["vis_r"] = c, float(np.abs(est - tv).mean()), float(np.corrcoef(est, tv)[0, 1]) if est.std() > 0 else None
    out["bins"] = []
    for a, b in BINS:
        ii = [i for i in occ if a <= S[i]["tv"] < b]
        e = np.clip(np.array([rs[i]["est"] for i in ii]) / c, 0, 1)
        out["bins"].append(dict(lo=a, hi=b, n=len(ii), iou=g("iou", ii), hid=g("hid", ii), dlen=g("dlen", ii),
                                vis_mae=float(np.abs(e - np.array([rs[i]["tv"] for i in ii])).mean())))
    out["kinds"] = {k: dict(n=sum(S[i]["kind"] == k for i in occ), iou=g("iou", [i for i in occ if S[i]["kind"] == k])) for k in ("leaf", "edge", "berry")}
    return out


def learn_shape(base, n_ang=72, n_modes=4):
    """완전한 딸기 → 타원으로 정규화한 윤곽 반지름(각도별) 평균과 주성분. 긴 축 = v 축, 좁은 쪽(끝)이 +v."""
    P, asp = [], []
    for b in base:
        cs, _ = cv2.findContours(b["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts = max(cs, key=len).reshape(-1, 2).astype(np.float64)
        th = A.ell_to_th(cv2.fitEllipse(cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)))
        if th[2] > th[3]:
            th = np.array([th[0], th[1], th[3], th[2], th[4] + np.pi / 2])
        asp.append(th[3] - th[2])
        c, s = np.cos(th[4]), np.sin(th[4])
        d = pts - th[:2]
        u, v = (d[:, 0] * c + d[:, 1] * s) / np.exp(th[2]), (-d[:, 0] * s + d[:, 1] * c) / np.exp(th[3])
        # 좁은 쪽이 +v 가 되게 뒤집기: 중심에서 위아래 절반의 폭 비교
        up, dn = np.abs(u[v > 0.4]).mean(), np.abs(u[v < -0.4]).mean()
        if up > dn:
            u, v = -u, -v
        a, r = np.arctan2(v, u) % (2 * np.pi), np.hypot(u, v)
        o = np.argsort(a)
        g = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
        prof = np.interp(g, np.r_[a[o] - 2 * np.pi, a[o], a[o] + 2 * np.pi], np.r_[r[o], r[o], r[o]])
        mir = np.interp((np.pi - g) % (2 * np.pi), g, prof, period=2 * np.pi)            # 좌우 대칭 사본
        P += [prof, mir]
    P = np.array(P)
    mean = P.mean(0)
    U, sv, Vt = np.linalg.svd(P - mean, full_matrices=False)
    sd = sv[:n_modes] / np.sqrt(len(P))
    return dict(mean=mean.tolist(), modes=Vt[:n_modes].tolist(), sd=sd.tolist()), float(np.mean(asp)), float(np.std(asp))


def to_np(p):
    p = dict(p)
    if "prof" in p:
        p["prof"] = {k: np.array(v) for k, v in p["prof"].items()}
    return p


def main(what):
    OUT.mkdir(parents=True, exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8")
    if what == "tune":
        base = full_berries("train")
        prof, mu, sd = learn_shape(base)
        S = make_samples(base, 0, per=1)
        rng = np.random.default_rng(1)
        sub = [S[i] for i in sorted(rng.choice(len(S), min(900, len(S)), replace=False))]
        print("full berries", len(base), "samples", len(S), "tune on", len(sub), "asp mu/sd", round(mu, 3), round(sd, 3), flush=True)
        log, par = [], dict(asp_mu=mu, asp_sd=sd, prof=prof)
        with ProcessPoolExecutor(4) as ex:
            for meth, key in (("ellipse13", "ellipse"), ("shape13", "shape")):
                best = None
                # 1차 격자(0.04~0.09 / 0.15~0.7 / 0.15~0.7)의 최적값이 끝값이라 학습셋에서 범위를 넓혀 다시 찾음 (검증셋 미사용)
                for tau in ((0.06, 0.09, 0.14, 0.2) if key == "ellipse" else (0.02, 0.03, 0.04, 0.06)):
                    for wa in ((0.7, 1.4, 2.8) if key == "ellipse" else (0.0, 0.07, 0.15)):
                        for wr in (0.7, 1.4, 2.8):
                            p = to_np(dict(tau=tau, w_asp=wa, w_area=wr, asp_mu=mu, asp_sd=sd, prof=prof))
                            q = summarize(sub, run_all(sub, base, [meth], p, ex)[meth])
                            log.append(dict(method=meth, tau=tau, w_asp=wa, w_area=wr, iou=q["iou"], vis_mae=q["vis_mae"], iou_full=q["iou_full"]))
                            if best is None or q["iou"] > best["iou"]:
                                best = log[-1]
                print("BEST", best, flush=True)
                par[key] = {k: best[k] for k in ("tau", "w_asp", "w_area")}
        (OUT / "params.json").write_text(json.dumps(par), encoding="utf-8")
        (OUT / "tune_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    elif what == "eval":
        par = to_np(json.loads((OUT / "params.json").read_text(encoding="utf-8")))
        M = {}
        for split, seed in (("train", 100), ("val", 200)):
            base = full_berries(split)
            S = make_samples(base, seed, per=1 if split == "train" else 6)
            with ProcessPoolExecutor(4) as ex:
                rs = run_all(S, base, METHODS, par, ex)
            M[split] = dict(n_berries=len(base), methods={m: summarize(S, rs[m]) for m in METHODS})
            for m in METHODS:
                q = M[split]["methods"][m]
                print(split, m, {k: round(q[k], 3) for k in ("iou", "hid", "dlen", "vis_mae", "iou_full", "ms")}, [round(b["iou"], 3) for b in q["bins"]], flush=True)
        (OUT / "metrics.json").write_text(json.dumps(M, ensure_ascii=False, indent=1), encoding="utf-8")
    elif what == "ci":
        # 검증셋 같은 표본(시드 200)에서 방법끼리 짝지은 차이 — 딸기 단위 부트스트랩 2,000번 95%
        par = to_np(json.loads((OUT / "params.json").read_text(encoding="utf-8")))
        base = full_berries("val")
        S = make_samples(base, 200, per=6)
        meths = ["none", "hull12", "ellipse13", "shape13"]
        with ProcessPoolExecutor(4) as ex:
            rs = run_all(S, base, meths, par, ex)
        occ = [i for i, s in enumerate(S) if s["kind"] != "full"]
        groups = defaultdict(list)
        for i in occ:
            groups[S[i]["bi"]].append(i)
        keys = sorted(groups)
        rng = np.random.default_rng(0)
        boots = [np.concatenate([groups[keys[j]] for j in rng.integers(len(keys), size=len(keys))]) for _ in range(2000)]
        I = {m: np.array([r["iou"] for r in rs[m]]) for m in meths}
        C = {}
        for a, b in (("shape13", "hull12"), ("ellipse13", "hull12"), ("shape13", "ellipse13"), ("hull12", "none")):
            for lo, hi in [(0.25, 0.98)] + BINS:
                q = np.array([i for i in occ if lo <= S[i]["tv"] < hi])
                d = [float(I[a][bq[np.isin(bq, q)]].mean() - I[b][bq[np.isin(bq, q)]].mean()) for bq in boots]
                C[f"{a}-{b}@{lo}-{hi}"] = dict(n=len(q), diff=float(I[a][q].mean() - I[b][q].mean()), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
        (OUT / "ci.json").write_text(json.dumps(dict(n_berries=len(base), n_occluded=len(occ), means={m: float(I[m][occ].mean()) for m in meths}, pairs=C),
                                                ensure_ascii=False, indent=1), encoding="utf-8")
        for k, v in C.items():
            print(k, v["n"], round(v["diff"], 3), [round(x, 3) for x in v["ci"]])
    elif what == "trials":
        # 발표 그림의 근거용: 'ci' 와 같은 표본(검증셋 시드 200)의 시험별 값 + 방법별 평균의 95% 구간(딸기 단위 부트스트랩 2,000번)
        par = to_np(json.loads((OUT / "params.json").read_text(encoding="utf-8")))
        base = full_berries("val")
        S = make_samples(base, 200, per=6)
        meths = ["none", "hull12", "ellipse13", "shape13"]
        with ProcessPoolExecutor(4) as ex:
            rs = run_all(S, base, meths, par, ex)
        occ = [i for i, s in enumerate(S) if s["kind"] != "full"]
        full = [i for i, s in enumerate(S) if s["kind"] == "full"]
        groups = defaultdict(list)
        for i in occ:
            groups[S[i]["bi"]].append(i)
        keys = sorted(groups)
        rng = np.random.default_rng(0)
        boots = [np.concatenate([groups[keys[j]] for j in rng.integers(len(keys), size=len(keys))]) for _ in range(2000)]
        tv = np.array([s["tv"] for s in S])
        T = dict(n_berries=len(base), n_occluded=len(occ), bi=[s["bi"] for s in S], kind=[s["kind"] for s in S], tv=tv.tolist(), methods={})
        for m in meths:
            iou = np.array([r["iou"] for r in rs[m]])
            c = float(np.median([rs[m][i]["est"] for i in full]))
            err = np.abs(np.clip(np.array([r["est"] for r in rs[m]]) / c, 0, 1) - tv)
            q = dict(iou=iou.tolist(), vis_err=err.tolist(), dlen=[r["dlen"] for r in rs[m]], vis_c=c)

            def ci(a, idx):
                v = [float(a[b[np.isin(b, idx)]].mean()) for b in boots]
                return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            oc = np.array(occ)
            q["iou_mean"], q["iou_ci"] = float(iou[oc].mean()), ci(iou, oc)
            q["vis_mean"], q["vis_ci"] = float(err[oc].mean()), ci(err, oc)
            q["iou_full"] = float(iou[full].mean())
            q["bins"] = []
            for lo, hi in BINS:
                ii = np.array([i for i in occ if lo <= tv[i] < hi])
                q["bins"].append(dict(lo=lo, hi=hi, n=len(ii), iou=float(iou[ii].mean()), iou_ci=ci(iou, ii)))
            T["methods"][m] = q
        a, b = np.array(T["methods"]["shape13"]["iou"])[occ], np.array(T["methods"]["hull12"]["iou"])[occ]
        T["shape13_beats_hull12"] = dict(n=len(occ), better=int((a > b).sum()), same=int((a == b).sum()), worse=int((a < b).sum()))
        (OUT / "trials.json").write_text(json.dumps(T, ensure_ascii=False), encoding="utf-8")
        for m in meths:
            q = T["methods"][m]
            print(m, round(q["iou_mean"], 3), [round(x, 3) for x in q["iou_ci"]], "vis", round(q["vis_mean"], 3), [round(x, 3) for x in q["vis_ci"]],
                  [(bb["n"], round(bb["iou"], 3), [round(x, 3) for x in bb["iou_ci"]]) for bb in q["bins"]])
        print("shape13 vs hull12", T["shape13_beats_hull12"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tune")
