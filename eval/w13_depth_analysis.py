"""깊이 모델 비교 분석 — eval/w13_depth_compare.py 의 예측(runs/w13_depth/<모델>.json)으로 기준선과 견준다.

  python eval/w13_depth_analysis.py    # → results/week13/depth_analysis.json

기준선 (모델이 이것보다 나아야 쓸모가 있다)
  const  보정 장면의 중앙 거리를 늘 답함
  offset 딸기 깊이는 깊이 카메라 값을 쓰고, 줄기는 '딸기보다 늘 N mm 뒤'(N = 보정 장면 중앙값)로 답함
상대 깊이 = 딸기 깊이를 깊이 카메라 값에 맞춘 뒤 모델이 본 (줄기 - 딸기) 차이. 깊이 카메라가 얇은 줄기를 놓칠 때 보완할 수 있는지 본다.
장면 30% 로 배율·N 을 정하고 나머지 70% 로만 잰다 (시드 0, w13_depth_compare.report 와 같은 나눔).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import w13_depth_compare as D  # noqa: E402


def st(e):
    e = np.abs(np.asarray(e)) * 1000
    return dict(mae=float(e.mean()), med=float(np.median(e)), le10=float((e <= 10).mean()), le20=float((e <= 20).mean()), n=len(e))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    R = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(D.OUT.glob("*.json")) if p.stem not in ("summary", "analysis")}
    n = next(iter(R.values()))["n_scenes"]
    cal = set(np.random.default_rng(0).choice(n, int(0.3 * n), replace=False).tolist())
    A = {"models": {}}

    def pairs(rows, inside):
        z = [(b["z"], b["p"]) for i, q in enumerate(rows) if (i in cal) == inside for b in q["berries"]]
        r = [(b["pp"]["z"] - b["z"], b["z"] / b["p"] * (b["pp"]["p"] - b["p"])) for i, q in enumerate(rows) if (i in cal) == inside
             for b in q["berries"] if b["pp"]]
        return np.array(z), np.array(r)
    for name, r in R.items():
        for m, v in r["modes"].items():
            zc, _ = pairs(v["rows"], True)
            ze, re = pairs(v["rows"], False)
            s = float(np.median(zc[:, 0] / zc[:, 1]))
            A["models"].setdefault(name, {})[m] = dict(
                raw=st(ze[:, 1] - ze[:, 0]), bias=float(np.mean(ze[:, 1] / ze[:, 0] - 1)), scale=s, cal=st(ze[:, 1] * s - ze[:, 0]),
                rho=float(spearmanr(ze[:, 1], ze[:, 0])[0]), rel=st(re[:, 1] - re[:, 0]), rel_rho=float(spearmanr(re[:, 1], re[:, 0])[0]),
                ms=v["ms_median"], peak_mb=v["peak_mb"])
    first = next(iter(R.values()))["modes"]["known"]["rows"]
    zc, rc = pairs(first, True)
    ze, re = pairs(first, False)
    c, off = float(np.median(zc[:, 0])), float(np.median(rc[:, 0]))
    pct = np.percentile(ze[:, 0], [5, 25, 50, 75, 95]).tolist()
    A["baseline"] = dict(const_m=c, const=st(ze[:, 0] - c), offset_mm=1000 * off, offset=st(re[:, 0] - off), same=st(re[:, 0]),
                         z_pct=dict(zip(["p5", "p25", "p50", "p75", "p95"], pct)))
    tot = ok = inv = 0
    diam = []
    for b in D.scenes():
        d = np.load(b + "_rdepth.npy").astype(np.float32) / 1000
        for a in json.load(open(b + ".json"))["annotations"]:
            m = np.zeros(d.shape, np.uint8)
            for seg in a.get("segmentation", []):
                p = np.array(seg, np.float32).reshape(-1, 2)
                if len(p) >= 3:
                    cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
            e = cv2.erode(m, np.ones((5, 5), np.uint8)).astype(bool)
            v = e & (d > D.LO) & (d < D.HI)
            if e.sum() < 200 or v.sum() < 0.5 * e.sum():
                continue
            g = np.median(d[v])
            diam.append(2000 * np.sqrt(m.sum() / np.pi) * g / D.FX)
            x, y, k = (a.get("keypoints") or [[0, 0, -1]])[0]
            if k not in (1, 2) or not (4 <= x < 636 and 4 <= y < 476):
                continue
            tot += 1
            w = d[int(y) - 3:int(y) + 4, int(x) - 3:int(x) + 4]
            if ((w > D.LO) & (np.abs(w - g) < 0.06)).sum() >= 8:
                ok += 1
            elif (w > D.LO).sum() < 8:
                inv += 1
    A["camera"] = dict(stems=tot, ok=ok, empty=inv, background=tot - ok - inv, berry_diam_mm_median=float(np.median(diam)))
    (ROOT / "results" / "week13" / "depth_analysis.json").write_text(json.dumps(A, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(A["baseline"], ensure_ascii=False), A["camera"])


if __name__ == "__main__":
    main()
