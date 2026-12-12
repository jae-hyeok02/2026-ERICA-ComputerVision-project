"""14주차 ③ — 가시율 기준(τ = 60%, Gené-Mola 외 2023)으로 거르면 수확이 나아지나. 학습 사진 완숙 후보 500개, 3-fold 예측.

  python eval/w14_vis_gate.py   # → results/week14/vis_gate.json, vis_gate_per_berry.csv

미리 정한 규칙은 results/week14/summary.md 4-2 (2026-12-05, 결과 보기 전):
- 가시율 = 보이는 정답 마스크 면적 ÷ U-Net(runs/w13_amodal_net/all.pt)으로 되살린 전체 면적
- 절단점 = 크롭 모델 R0 의 3-fold 예측(k0_v2 박스). '줄기 안 보임' 보류 = K0 신뢰도 < t95 (안 보임 딸기의 95% 를 보류하는 값)
- 자르기로 함 = 가시율 ≥ τ ∧ 신뢰도 ≥ t95 / 성공 = 자르기로 함 ∧ 정답 줄기 보임(2) ∧ 오차 ≤ 0.2
- 주 τ = 0.6 (선례), 비교 0.5, 0.3~0.9 곡선은 확인용. 판정 = τ 0.6 vs 거르기 없음의 '자른 것 중 성공률' 차이, 사진 단위 bootstrap 95%
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_ablation as W  # noqa: E402
import w13_amodal_net as AN  # noqa: E402
import w14_lr as L  # noqa: E402

OUT = L.OUT
TAU_MAIN, TAU_CMP = 0.6, 0.5
TAUS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
BINS = [(0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]


def visibility(rows):
    import torch
    m = AN.net().cuda()
    m.load_state_dict(torch.load(ROOT / "runs" / "w13_amodal_net" / "all.pt", map_location="cuda"))
    win = json.loads((OUT / "d_net_repro.json").read_text(encoding="utf-8"))["win"]
    vis, cache = [], {}
    for r in rows:
        ip = r["image_path"]
        if ip not in cache:
            cache = {ip: cv2.imread(str(W.CLEAN / "train" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED)}
        vis.append(cache[ip] == int(r["instance_id"]))
    full = AN.predict(m, vis, win)
    return np.array([v.sum() / max(f.sum(), 1) for v, f in zip(vis, full)])


def crop_preds(rows, fo, arm="R0"):
    from ultralytics import YOLO
    det = {int(i): tuple(v) for i, v in json.loads(L.BOXES.read_text())["boxes"].items()}
    e = dict(kind="crop", size=L.SIZE, mode="resize", imgsz=L.SIZE)
    P = {}
    for k in range(W.K):
        idx = [i for i, r in enumerate(rows) if fo[r["image_path"]] == k]
        P.update(W.predict_fold(YOLO(str(L.RUNS / f"{arm}_f{k}" / "weights" / "last.pt")), e, rows, idx, det))
    return P


def fname(base, arm, ext):
    return f"{base}.{ext}" if arm == "R0" else f"{base}_{arm}.{ext}"


def main(arm="R0"):
    rows, fo, norms = L.setup()
    n = len(rows)
    v = visibility(rows)
    P = crop_preds(rows, fo, arm)
    kv = np.array([int(r["k0_v"]) for r in rows])
    found = np.array([i in P for i in range(n)])
    conf = np.array([P[i]["c0"] if i in P else 0.0 for i in range(n)])
    err = np.array([np.hypot(P[i]["k0"][0] - float(rows[i]["k0_x"]), P[i]["k0"][1] - float(rows[i]["k0_y"])) / norms[i] if i in P else np.inf
                    for i in range(n)])
    t95 = float(np.percentile(conf[(kv == 0) & found], 95))
    good = (kv == 2) & (err <= 0.2)                       # 잘랐다면 성공했을 딸기
    cpass = found & (conf >= t95)

    def stats(mask_att, idx=None):
        idx = np.arange(n) if idx is None else idx
        a, g = mask_att[idx], good[idx]
        na = int(a.sum())
        return dict(n=len(idx), attempts=na, attempt_rate=na / len(idx), success=int((a & g).sum()),
                    success_rate=float((a & g).sum() / na) if na else float("nan"), overall=float((a & g).sum() / len(idx)))

    res = dict(n=n, t95=t95, vis_quantiles={q: float(np.percentile(v, q)) for q in (5, 10, 25, 50, 75, 90)},
               frac_below={str(t): float((v < t).mean()) for t in (0.5, 0.6, 0.7)})
    res["taus"] = [dict(tau=t, **stats(cpass & (v >= t))) for t in TAUS]
    res["bins"] = []
    for lo, hi in BINS:
        idx = np.where((v >= lo) & (v < hi))[0]
        if not len(idx):
            continue
        vis2 = idx[kv[idx] == 2]
        res["bins"].append(dict(lo=lo, hi=min(hi, 1.0), n=len(idx), stem_visible=float((kv[idx] == 2).mean()),
                                pck20_visible=float((err[vis2] <= 0.2).mean()) if len(vis2) else float("nan"),
                                median_err_visible=float(np.median(err[vis2])) if len(vis2) else float("nan"),
                                **{f"c_{k}": x for k, x in stats(cpass, idx).items() if k in ("attempts", "success_rate")}))
    # 판정: τ 0.6 vs 거르기 없음, 사진 단위 bootstrap
    ims = defaultdict(list)
    for i, r in enumerate(rows):
        ims[r["image_path"]].append(i)
    keys = sorted(ims)
    rng = np.random.default_rng(0)

    def sr(att, ii):
        a = att[ii]
        return (a & good[ii]).sum() / max(a.sum(), 1), a.mean()
    a0, a6, a5 = cpass, cpass & (v >= TAU_MAIN), cpass & (v >= TAU_CMP)
    D = []
    for _ in range(2000):
        ii = np.concatenate([ims[keys[j]] for j in rng.integers(len(keys), size=len(keys))])
        s0, r0 = sr(a0, ii)
        s6, r6 = sr(a6, ii)
        s5, r5 = sr(a5, ii)
        D.append((s6 - s0, r6 - r0, s5 - s0, r5 - r0))
    D = np.array(D)
    ci = lambda c: [float(np.percentile(D[:, c], 2.5)), float(np.percentile(D[:, c], 97.5))]  # noqa: E731
    s0, r0 = sr(a0, np.arange(n))
    s6, r6 = sr(a6, np.arange(n))
    s5, r5 = sr(a5, np.arange(n))
    verdict = lambda c: "올림" if ci(c)[0] > 0 else "내림" if ci(c)[1] < 0 else "차이 없음"  # noqa: E731
    res["verdict"] = {
        "tau0.6_minus_none": dict(success_rate=dict(diff=float(s6 - s0), ci=ci(0), verdict=verdict(0)), attempt_rate=dict(diff=float(r6 - r0), ci=ci(1))),
        "tau0.5_minus_none": dict(success_rate=dict(diff=float(s5 - s0), ci=ci(2), verdict=verdict(2)), attempt_rate=dict(diff=float(r5 - r0), ci=ci(3))),
    }
    # 우선순위: 사진마다 가시율 1등(자르기로 한 딸기 중) vs 나머지
    first, rest = [], []
    for ip, ii in ims.items():
        cand = [i for i in ii if a6[i]]
        if not cand:
            continue
        cand.sort(key=lambda i: -v[i])
        first.append(good[cand[0]])
        rest += [good[i] for i in cand[1:]]
    res["priority"] = dict(first_n=len(first), first_success=float(np.mean(first)), rest_n=len(rest),
                           rest_success=float(np.mean(rest)) if rest else float("nan"))
    res["model"] = arm
    (OUT / fname("vis_gate", arm, "json")).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(OUT / fname("vis_gate_per_berry", arm, "csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["row", "image_path", "instance_id", "fold", "k0_v", "visibility", "found", "k0_conf", "k0_err"])
        for i, r in enumerate(rows):
            w.writerow([i, r["image_path"], r["instance_id"], fo[r["image_path"]], kv[i], f"{v[i]:.4f}", int(found[i]), f"{conf[i]:.4f}",
                        f"{err[i]:.4f}" if np.isfinite(err[i]) else ""])
    print(json.dumps(res, ensure_ascii=False, indent=1))


def compare(a0, a1, tau=TAU_MAIN, n_boot=2000):
    """두 모델(각자의 t95)로 낸 수확 판단 비교: 자른 것 중 성공률 · 시도 수 · 성공 수, 사진 단위 bootstrap."""
    def load(a):
        R = list(csv.DictReader(open(OUT / fname("vis_gate_per_berry", a, "csv"), encoding="utf-8")))
        t = json.loads((OUT / fname("vis_gate", a, "json")).read_text(encoding="utf-8"))["t95"]
        kv = np.array([int(r["k0_v"]) for r in R])
        v = np.array([float(r["visibility"]) for r in R])
        c = np.array([float(r["k0_conf"]) for r in R])
        e = np.array([float(r["k0_err"]) if r["k0_err"] else np.inf for r in R])
        att = (v >= tau) & (c >= t)
        return [r["image_path"] for r in R], kv, att, att & (kv == 2) & (e <= 0.2), t
    ims, kv, at0, s0, t0 = load(a0)
    _, _, at1, s1, t1 = load(a1)
    by = defaultdict(list)
    for i, ip in enumerate(ims):
        by[ip].append(i)
    keys = sorted(by)
    rng = np.random.default_rng(0)

    def f(at, s, ii):
        return s[ii].sum() / max(at[ii].sum(), 1), at[ii].sum(), s[ii].sum()
    D = []
    for _ in range(n_boot):
        ii = np.concatenate([by[keys[j]] for j in rng.integers(len(keys), size=len(keys))])
        x0, x1 = f(at0, s0, ii), f(at1, s1, ii)
        D.append([x1[q] - x0[q] for q in range(3)])
    D = np.array(D)
    al = np.arange(len(ims))
    b0, b1 = f(at0, s0, al), f(at1, s1, al)

    def desc(t, b, at):
        return dict(t95=t, success_rate=float(b[0]), attempts=int(b[1]), success=int(b[2]),
                    fail_hidden=int((at & (kv == 0)).sum()), fail_ambig=int((at & (kv == 1)).sum()),
                    fail_err=int((at & (kv == 2)).sum() - b[2]))
    out = dict(tau=tau, models={a0: desc(t0, b0, at0), a1: desc(t1, b1, at1)})
    for q, name in enumerate(("success_rate", "attempts", "success")):
        lo, hi = float(np.percentile(D[:, q], 2.5)), float(np.percentile(D[:, q], 97.5))
        out[f"{name}_diff"] = dict(diff=float(b1[q] - b0[q]), ci=[lo, hi], verdict="올라감" if lo > 0 else "내려감" if hi < 0 else "차이 없음")
    (OUT / f"vis_gate_cmp_{a0}_{a1}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "R0")
