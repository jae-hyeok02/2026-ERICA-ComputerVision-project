"""13주차 재실험 집계 — eval/w13_ablation.py 결과(runs/w13_abl/*/done.json)를 모아 표와 그림을 만든다.

  python eval/w13_report.py        # → results/week13/ablation.json

집계 규칙 (미리 정함)
- 세 fold 의 '학습에 안 쓴 사진' 예측을 합쳐 500개(보임 221 · 애매 41 · 안 보임 238)로 잰다.
- 못 찾은 딸기: 위치는 틀린 것(오차 무한대), '보임' 점수는 0(= 보류)으로 센다.
- 구간은 사진 단위 부트스트랩 2,000번 95%. 두 방법 비교는 같은 사진을 함께 뽑는 짝지은 부트스트랩.
- 안전 조건: 안 보이는 줄기를 95% 이상 '안 보임'으로 잡는 가장 낮은 임계값에서, 보이는 줄기(보임+애매)를 보류하는 비율.
  F1 처럼 두 실수를 같은 값으로 치지 않고, 위험한 실수(안 보이는데 자름)를 5% 이하로 고정한 뒤 손해(보류)를 비교한다.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_ablation as W  # noqa: E402

OUT = ROOT / "results" / "week13"
KO = {"p12e40": "가중치 12 · 40 epoch", "p12e100": "가중치 12 · 100 epoch", "p24e40": "가중치 24 · 40 epoch", "p24e100": "가중치 24 · 100 epoch",
      "full_cr": "전체 사진 1024 (크롭과 같은 증강)", "c384": "크롭 384 (12주차)", "c384half": "크롭 384, 화질 절반", "n576": "크롭 원본 픽셀 576",
      "c576": "크롭 576 확대", "c384s01": "크롭 384 + σ 0.1", "tile512": "타일 512 (확대 없음)", "tile768": "타일 512→768 확대"}


def load(name, rows):
    p, meta = {}, []
    for k in range(W.K):
        f = W.RUNS / f"{name}_f{k}" / "done.json"
        if not f.exists():
            return None
        d = json.loads(f.read_text(encoding="utf-8"))
        p.update({int(i): v for i, v in d["preds"].items()})
        meta.append(d)
    n = len(rows)
    e0, e1, c0 = np.full(n, np.inf), np.full(n, np.inf), np.zeros(n)
    for i, v in p.items():
        r, s = rows[i], float(np.sqrt(float(rows[i]["mask_area"])))
        c0[i] = v["c0"]
        if int(r["k0_v"]) > 0:
            e0[i] = np.hypot(v["k0"][0] - float(r["k0_x"]), v["k0"][1] - float(r["k0_y"])) / s
        if int(r["k1_v"]) > 0:
            e1[i] = np.hypot(v["k1"][0] - float(r["k1_x"]), v["k1"][1] - float(r["k1_y"])) / s
    det = np.zeros(n, bool)
    det[list(p)] = True
    return dict(e0=e0, e1=e1, c0=c0, det=det, meta=meta)


def stats(d, V, K1, idx):
    v2 = idx[V[idx] == 2]
    v12 = idx[V[idx] > 0]
    h = idx[V[idx] == 0]
    k1 = idx[K1[idx] > 0]
    y = np.r_[np.ones(len(h)), np.zeros(len(v12))]
    s = np.r_[d["c0"][h], d["c0"][v12]]
    # 안 보임 재현율 ≥ 95% 가 되는 가장 낮은 임계값 (점수 < t 이면 안 보임)
    hs = np.sort(d["c0"][h])
    t = np.nextafter(hs[int(np.ceil(0.95 * len(hs))) - 1], 2)
    e2 = d["e0"][v2]
    return dict(median=float(np.median(e2)), pck10=float((e2 <= .1).mean()), pck20=float((e2 <= .2).mean()),
                k1_pck10=float((d["e1"][k1] <= .1).mean()), auc=float(roc_auc_score(y, -s)),
                hold95=float((d["c0"][v12] < t).mean()), t95=float(t), det=float(d["det"][idx].mean()))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = W.rows_train()
    V = np.array([int(r["k0_v"]) for r in rows])
    K1 = np.array([int(r["k1_v"]) for r in rows])
    ims = [r["image_path"] for r in rows]
    uniq = sorted(set(ims))
    by = {u: np.array([i for i, x in enumerate(ims) if x == u]) for u in uniq}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([by[uniq[j]] for j in rng.integers(len(uniq), size=len(uniq))]) for _ in range(2000)]
    D = {n: d for n in W.ORDER if (d := load(n, rows)) is not None}
    R = {}
    keys = ["median", "pck10", "pck20", "k1_pck10", "auc", "hold95"]
    B = {}
    for n, d in D.items():
        B[n] = [stats(d, V, K1, b) for b in boots]
        R[n] = dict(**stats(d, V, K1, np.arange(len(rows))), ci={k: [float(np.percentile([b[k] for b in B[n]], q)) for q in (2.5, 97.5)] for k in keys},
                    fold=[m["quick"] for m in d["meta"]], minutes=float(np.mean([m["minutes"] for m in d["meta"]])),
                    sec_per_100=float(100 * np.sum([m["predict_s"] for m in d["meta"]]) / len(rows)), curve=[m["curve"] for m in d["meta"]])
    P = {}
    for a, b in [("p24e100", "p12e100"), ("p24e40", "p12e40"), ("p12e100", "p12e40"), ("p24e100", "p24e40"), ("p24e40", "p12e100"),
                 ("c384", "p24e100"), ("c384", "full_cr"), ("full_cr", "p24e100"), ("c576", "c384"), ("n576", "c384"), ("c384half", "c384"), ("c384s01", "c384"),
                 ("tile512", "full_cr"), ("tile768", "full_cr"), ("c384", "tile768"), ("n576", "c576")]:
        if a in D and b in D:
            P[f"{a}-{b}"] = {k: dict(diff=R[a][k] - R[b][k], lo=float(np.percentile([x[k] - y[k] for x, y in zip(B[a], B[b])], 2.5)),
                                     hi=float(np.percentile([x[k] - y[k] for x, y in zip(B[a], B[b])], 97.5))) for k in keys}
    (OUT / "ablation.json").write_text(json.dumps(dict(runs=R, pairs=P), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{'':10s} n보임221 | 오차중앙 [95%]         PCK@.1 [95%]        PCK@.2  K1@.1  AUC [95%]           보류@95%  검출  학습분")
    for n, r in R.items():
        c = r["ci"]
        print(f"{n:9s} | {r['median']:.3f} [{c['median'][0]:.3f},{c['median'][1]:.3f}]  {100 * r['pck10']:4.1f}% [{100 * c['pck10'][0]:.0f},{100 * c['pck10'][1]:.0f}]  "
              f"{100 * r['pck20']:4.1f}%  {100 * r['k1_pck10']:4.1f}%  {r['auc']:.3f} [{c['auc'][0]:.3f},{c['auc'][1]:.3f}]  {100 * r['hold95']:4.1f}%  {100 * r['det']:.1f}%  {r['minutes']:.1f}")
    print("\n짝지은 차이 (앞 - 뒤) [95%]")
    for k, v in P.items():
        print(f"{k:18s} 오차 {v['median']['diff']:+.3f} [{v['median']['lo']:+.3f},{v['median']['hi']:+.3f}]  PCK@.1 {100 * v['pck10']['diff']:+.1f}p [{100 * v['pck10']['lo']:+.1f},{100 * v['pck10']['hi']:+.1f}]"
              f"  AUC {v['auc']['diff']:+.3f} [{v['auc']['lo']:+.3f},{v['auc']['hi']:+.3f}]")


if __name__ == "__main__":
    main()
