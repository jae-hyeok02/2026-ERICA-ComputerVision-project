"""14주차 ③-2 — 가시율 기준 τ 를 우리 데이터로 고르면 어디인가 (사용자 요청 2026-12-12, 다른 논문처럼 '최적 기준' 찾기).

  python eval/w14_vis_opt.py   # 입력 results/week14/vis_gate_per_berry.csv · vis_gate.json → vis_opt.json

계산 전에 정한 규칙:
- 자르기 = 가시율 ≥ τ ∧ K0 신뢰도 ≥ t95(vis_gate.json, 0.80) / 성공 = 자르기 ∧ 정답 줄기 보임 ∧ 오차 ≤ 0.2 (4-2 와 같음)
- 최적 = F1 최대. 정밀도 = 성공 ÷ 자르기, 재현율 = 성공 ÷ '잘랐다면 성공했을 딸기'(줄기 보임 ∧ 오차 ≤ 0.2) 전체
- τ = 0.00 ~ 1.00, 0.01 간격. F1 이 같으면 '같은 최고 구간'으로 보고 구간 전체를 보고한다
- 공정한 평가: fold 2개에서 τ 를 골라(같은 최고 구간이면 가운데 값) 나머지 fold 에 적용, 3번 → 고정 60% 와 비교
- 흔들림: 사진 단위 bootstrap 2000번, 매번 최고 구간의 가운데 τ
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results" / "week14"
TAUS = np.round(np.arange(0, 1.001, 0.01), 2)

R = list(csv.DictReader(open(OUT / "vis_gate_per_berry.csv", encoding="utf-8")))
t95 = json.loads((OUT / "vis_gate.json").read_text(encoding="utf-8"))["t95"]
img = np.array([r["image_path"] for r in R])
fold = np.array([int(r["fold"]) for r in R])
kv = np.array([int(r["k0_v"]) for r in R])
v = np.array([float(r["visibility"]) for r in R])
c = np.array([float(r["k0_conf"]) for r in R])
e = np.array([float(r["k0_err"]) if r["k0_err"] else np.inf for r in R])
good = (kv == 2) & (e <= 0.2)
cpass = c >= t95


def score(ii, t):
    a = cpass[ii] & (v[ii] >= t)
    s = int((a & good[ii]).sum())
    na, ng = int(a.sum()), int(good[ii].sum())
    p = s / na if na else 0.0
    rc = s / ng if ng else 0.0
    return dict(tau=float(t), attempts=na, success=s, fail=na - s, precision=p, recall=rc,
                f1=2 * p * rc / (p + rc) if p + rc else 0.0)


def best(ii):
    f = np.array([score(ii, t)["f1"] for t in TAUS])
    top = TAUS[np.isclose(f, f.max())]
    return float(top.min()), float(top.max()), float(np.median(top))


def main():
    al = np.arange(len(R))
    curve = [score(al, t) for t in TAUS]
    lo, hi, mid = best(al)
    # 공정한 평가: 2 fold 로 고르고 1 fold 에 적용
    cv = []
    for k in range(3):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        _, _, tk = best(tr)
        cv.append(dict(fold=k, tau_chosen=tk, chosen=score(te, tk), fixed60=score(te, 0.6), none=score(te, 0.0)))
    agg = lambda key, t_of: (lambda xs: dict(attempts=sum(x["attempts"] for x in xs), success=sum(x["success"] for x in xs)))(  # noqa: E731
        [x[key] for x in cv])
    sums = {k: agg(k, None) for k in ("chosen", "fixed60", "none")}
    for s in sums.values():
        s["success_rate"] = s["success"] / s["attempts"]
    # 흔들림
    by = defaultdict(list)
    for i, ip in enumerate(img):
        by[ip].append(i)
    keys = sorted(by)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(2000):
        ii = np.concatenate([by[keys[j]] for j in rng.integers(len(keys), size=len(keys))])
        boot.append(best(ii)[2])
    boot = np.array(boot)
    # 걸러지는 딸기 (줄기 보임 판정 통과한 것 중 가시율 낮은 순)
    low = sorted([i for i in al if cpass[i]], key=lambda i: v[i])[:12]
    res = dict(
        t95=t95, n=len(R), n_good=int(good.sum()),
        best_range=[lo, hi], best_mid=mid, best=score(al, mid), at60=score(al, 0.6), none=score(al, 0.0),
        curve=[x for x in curve if x["tau"] in (0.0, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)],
        cv_folds=cv, cv_sum=sums,
        boot_tau=dict(p2_5=float(np.percentile(boot, 2.5)), median=float(np.median(boot)), p97_5=float(np.percentile(boot, 97.5))),
        lowest_passed=[dict(vis=round(float(v[i]), 3), stem=int(kv[i]), err=None if not np.isfinite(e[i]) else round(float(e[i]), 3),
                            success=bool(good[i])) for i in low],
    )
    (OUT / "vis_opt.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
