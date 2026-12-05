"""14주차 ③ 준비 — 모듈 D U-Net('all' 가중치)을 이 PC 에서 13주차와 같은 설정으로 다시 학습하고, 13주차 값이 다시 나오는지 확인.

  python eval/w14_amodal_repro.py     # → runs/w13_amodal_net/all.pt (git 제외), results/week14/d_net_repro.json

13주차 eval/w13_amodal_net.py 의 main() 은 가림 종류를 하나씩 뺀 모델 3개까지 학습하고 results/week13/d_amodal/net.json 을 덮어쓰므로,
여기서는 'all' 모델 하나만 같은 함수·같은 시드로 학습한다 (학습 표본 시드 1000 · 딸기당 4개 · 창 크기는 학습 표본으로 정함 · 30 epoch).
확인: 13주차와 같은 검증 표본(검증 사진 완전한 딸기 95개 × 가림 18가지, 시드 200)의 모양 IoU · 가시율 오차를 13주차 net.json 과 나란히 적는다.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_amodal as AM  # noqa: E402
import w13_amodal_net as AN  # noqa: E402

OUT = ROOT / "results" / "week14" / "d_net_repro.json"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tb = AM.full_berries("train")
    T = AN.gen_train(tb, 1000, 4, AN.KINDS)
    win = {}
    for w in (2.0, 2.5, 3.0):
        f = [AN.outside_frac(tb[bi]["mask"], AN.window(v, w)[1]) for bi, k, v in T]
        win[str(w)] = float(np.mean(f))
    WIN = next((w for w in (2.0, 2.5, 3.0) if win[str(w)] <= 0.001), 3.0)
    print("train samples", len(T), "-> WIN", WIN, flush=True)
    X = np.empty((len(T), AN.N, AN.N), np.uint8)
    Y = np.empty((len(T), AN.N, AN.N), np.uint8)
    for q, (bi, k, v) in enumerate(T):
        M = AN.window(v, WIN)[0]
        X[q] = np.round(255 * AN.to_win(v, M))
        Y[q] = np.round(255 * AN.to_win(tb[bi]["mask"], M))
    t0 = time.time()
    m = AN.train(X, Y, "all")                      # → runs/w13_amodal_net/all.pt
    mins = (time.time() - t0) / 60
    vb = AM.full_berries("val")
    S = AM.make_samples(vb, 200, per=6)
    pr = AN.predict(m, [s["vis"] for s in S], WIN)
    rs = [AN.metric(r, s["vis"], vb[s["bi"]]["mask"], s["tv"]) for r, s in zip(pr, S)]
    now = AM.summarize(S, rs)
    w13 = json.loads((ROOT / "results" / "week13" / "d_amodal" / "net.json").read_text(encoding="utf-8"))["val"]["net"]
    keys = ("iou", "hid", "dlen", "vis_mae", "iou_full")
    out = dict(win=WIN, train_samples=len(T), minutes=mins, weights="runs/w13_amodal_net/all.pt",
               w14={k: now[k] for k in keys}, w13={k: w13[k] for k in keys},
               bins_w14=[dict(lo=b["lo"], hi=b["hi"], iou=b["iou"], vis_mae=b["vis_mae"]) for b in now["bins"]])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
