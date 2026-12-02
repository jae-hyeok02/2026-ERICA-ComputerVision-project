"""13주차 모듈 D — 딸기 모양 사전의 주성분 개수(K) 민감도 (사후 점검) — 학습셋만 쓴다 (검증셋·테스트셋 안 씀).

- 설명 분산: 학습셋 완전한 딸기 1,005개(좌우 대칭 사본 포함)의 윤곽 반지름 PCA, 주성분별 누적 비율
- K 별 모양 IoU: tune 과 같은 학습셋 표본 900개(seed 1), 다른 값(tau·w_asp·w_area)은 K=4 로 고른 params.json 그대로
  → K=4 에 조금 유리한 비교다(다른 K 에 맞춰 다시 고르지 않음).
왜: learn_shape 의 n_modes=4 는 근거 없이 둔 기본값이었다(문헌·설명 분산 기준 아님). 사용자 질문(2026-11-28)으로 뒤늦게 잰다.
  python eval/w13_amodal_k.py   # → results/week13/d_amodal/pca_k.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_amodal as M  # noqa: E402

KS = [0, 1, 2, 3, 4, 6, 8, 12]

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    base = M.full_berries("train")
    # 설명 분산 (learn_shape 의 sd = sv/sqrt(N) → 분산 ∝ sd^2). 전체 분산은 72차원 전부로 다시 계산
    full, mu, sd = M.learn_shape(base, n_modes=72)
    var = np.array(full["sd"]) ** 2
    cum = np.cumsum(var) / var.sum()
    par = json.loads((M.OUT / "params.json").read_text(encoding="utf-8"))
    S = M.make_samples(base, 0, per=1)
    rng = np.random.default_rng(1)
    sub = [S[i] for i in sorted(rng.choice(len(S), min(900, len(S)), replace=False))]
    occ = [i for i, s in enumerate(sub) if s["kind"] != "full"]
    bi = np.array([sub[i]["bi"] for i in occ])
    res = {}
    with ProcessPoolExecutor(4) as ex:
        for K in KS:
            prof = dict(mean=full["mean"], modes=full["modes"][:K], sd=full["sd"][:K])
            p = M.to_np(dict(tau=par["shape"]["tau"], w_asp=par["shape"]["w_asp"], w_area=par["shape"]["w_area"], asp_mu=par["asp_mu"], asp_sd=par["asp_sd"], prof=prof))
            if K == 0:
                p["prof"]["modes"] = np.zeros((0, len(full["mean"])))
                p["prof"]["sd"] = np.zeros(0)
            rs = M.run_all(sub, base, ["shape13"], p, ex)["shape13"]
            iou = np.array([rs[i]["iou"] for i in occ])
            hid = np.array([rs[i]["hid"] for i in occ], dtype=float)
            res[K] = dict(iou=iou, hid=hid)
            print("K", K, "iou", round(float(iou.mean()), 4), "hid", round(float(np.nanmean(hid)), 4), flush=True)
    ub = np.unique(bi)
    grp = {b: np.nonzero(bi == b)[0] for b in ub}
    brng = np.random.default_rng(0)
    draws = [np.concatenate([grp[b] for b in brng.choice(ub, len(ub))]) for _ in range(2000)]
    out = dict(n_berries=len(base), n_samples=len(occ), cum_var={int(k + 1): float(cum[k]) for k in range(12)}, k={})
    for K in KS:
        d = res[K]["iou"] - res[4]["iou"]
        ci = [float(np.percentile([d[q].mean() for q in draws], p)) for p in (2.5, 97.5)]
        out["k"][K] = dict(iou=float(res[K]["iou"].mean()), hid=float(np.nanmean(res[K]["hid"])), diff_vs_k4=float(d.mean()), ci=ci)
    (M.OUT / "pca_k.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
