"""14주차 ② 보조 — 타일 v3 vs 크롭: PCK@0.1 차이 95% 구간, 사진 한 장 처리 시간. → results/week14/tile_v3_extra.json

  python eval/w14_tile_extra.py
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_ablation as W  # noqa: E402
import w14_lr as L  # noqa: E402
import w14_tile as TT  # noqa: E402


def load(a):
    E = {}
    for k in range(W.K):
        E.update({int(i): v for i, v in json.loads((L.RUNS / f"{a}_f{k}" / "score_cache.json").read_text())["last"].items()})
    return E


def boot_pck(rows, ea, eb, n=2000, seed=0):
    ims = defaultdict(list)
    for i in ea:
        ims[rows[i]["image_path"]].append(i)
    keys = sorted(ims)
    rng = np.random.default_rng(seed)
    f = lambda E, ii: np.mean([E[i] <= 0.1 for i in ii])  # noqa: E731
    d = [f(eb, ii) - f(ea, ii) for ii in ([i for kk in rng.choice(len(keys), len(keys)) for i in ims[keys[kk]]] for _ in range(n))]
    return dict(diff=float(f(eb, list(ea)) - f(ea, list(ea))), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])


def timing(rows, fo, n_img=60):
    """fold 0 사진 n_img 장: 크롭(k0_v2 1024 검출 + 딸기마다 크롭 pose) vs 타일(10조각 pose + 고르기). 첫 장은 예열로 버림."""
    from ultralytics import YOLO
    ims = sorted({r["image_path"] for r in rows if fo[r["image_path"]] == 0})[:n_img + 1]
    det = YOLO(str(L.K0V2))
    crop = YOLO(str(L.RUNS / "R0_f0" / "weights" / "last.pt"))
    tile = YOLO(str(L.RUNS / "tile3_f0" / "weights" / "last.pt"))
    tc, tt, nb = [], [], []
    for j, ip in enumerate(ims):
        img = cv2.imread(str(ROOT / ip))
        t0 = time.perf_counter()
        b, s, _, _ = W.dets_full(det, img, 1024)
        for bb in b:
            cr, _ = W.crop_img(img, bb, 384, "resize")
            crop.predict(cr, imgsz=384, conf=0.1, verbose=False)
        t1 = time.perf_counter()
        TT.V2.merge_ctx(TT.V2.raw_dets(tile, img, TT.TILES), TT.TILES)
        t2 = time.perf_counter()
        if j:
            tc.append(t1 - t0)
            tt.append(t2 - t1)
            nb.append(len(b))
    return dict(n_images=len(tc), berries_per_image_mean=float(np.mean(nb)),
                crop_ms_median=float(np.median(tc) * 1000), tile_ms_median=float(np.median(tt) * 1000),
                note="크롭 = k0_v2(1024) 검출 + 찾은 딸기마다 384 크롭 pose 1번 / 타일 = 704 조각 10장 pose + 고르기. RTX 4060 Ti, batch 1")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows, fo, _ = L.setup()
    R0, R0b8, T3 = load("R0"), load("R0b8"), load("tile3")
    out = dict(pck10=dict(tile3_minus_R0=boot_pck(rows, R0, T3), tile3_minus_R0b8=boot_pck(rows, R0b8, T3), R0b8_minus_R0=boot_pck(rows, R0, R0b8)),
               missed=dict(R0=int(sum(np.isinf(list(R0.values())))), tile3=int(sum(np.isinf(list(T3.values()))))),
               timing=timing(rows, fo))
    (L.OUT / "tile_v3_extra.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
