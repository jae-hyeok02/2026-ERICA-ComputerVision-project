"""14주차 ② — 타일 v3: 딸기 + 줄기가 통째로 들어가는 크기(704)로 타일링해 크롭과 공정하게 비교. 학습셋 사진 단위 3-fold.

  python eval/w14_tile.py train [--fold K] [--epochs N]   # 학습 (끝난 fold 는 건너뜀, --epochs 는 시험용 _quick)
  python eval/w14_tile.py score                           # → results/week14/tile_v3.json

미리 정한 규칙 (2026-12-04, 결과 보기 전 — results/week14/summary.md 3번)
- 타일 크기 704: 크롭과 같은 영역(박스 + 위 1.0h · 양옆 0.5w · 아래 0.2h)의 한 변이 학습셋 줄기 보이는 딸기 221개에서
  최대 645px(p99 615) → 이 영역을 221개 모두(100%) 통째로 담는 가장 작은 크기 (results/week14/tile_diag.json). 격자 5×2 = 10장.
- 입력 크기 imgsz 704 = 원본 픽셀 그대로 (줄이거나 키우지 않음). batch 8 (GPU 8GB). nbs 64 누적이라 크롭(32×2)과 같이 64장마다 갱신.
- 나머지는 크롭 R0 과 같다: 100 epoch · AdamW 0.002 → 선형 감소 · σ 0.1 · 점 가중치 24 · 증강(mosaic 0, scale 0.2, translate 0.05) · seed 0 ·
  last.pt · 같은 fold · 학습 fold 사진의 같은 85%(내부 검증 15% 는 학습에서 뺌, eval/w14_lr.py 와 같은 분할).
- 라벨·조각 고르기는 13주차 타일 v2 와 같다 (eval/w13_tile_v2.py): 박스가 50% 이상 들어온 딸기만, 보임 키포인트가 조각 밖이면 그 딸기는
  학습에서 빼고 회색으로 칠함, 예측은 맥락 창을 통째로 담은 조각의 답을 고름. 타일 모델은 딸기를 스스로 찾는다(크롭은 k0_v2 박스).
- 판정: 차이 = 타일 v3 − 크롭의 K0 보임 오차 중앙값, 사진 단위 bootstrap 95% 구간. 0 을 걸치면 "차이 없음", 0 위면 "크롭이 나음", 0 아래면 "타일이 나음".
  크롭 기준은 R0(batch 32). 대조 R0b8(크롭 batch 8)이 R0 과 "차이 남"이면 타일 v3 는 R0b8 과 비교한다.
"""
import argparse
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
import w13_tile_v2 as V2  # noqa: E402
import w14_lr as L  # noqa: E402

T = 704
V2.T = T                                  # v2 의 라벨·고르기 함수가 이 값을 쓴다
V2.E = dict(V2.E, imgsz=T)
TILES = V2.tiles_of(5, 2)
DATA = ROOT / "dataset" / "w14_tile_tmp"
RUNS = L.RUNS
NAME = "tile3"
TRAIN = dict(L.COMMON, imgsz=T, batch=8)
OUT = L.OUT / "tile_v3.json"


def build(rows, fo):
    if (DATA / "ok").exists():
        return json.loads((DATA / "ok").read_text())
    labs = {(r["image_path"], r["instance_id"]): r for r in rows}
    (DATA / "images").mkdir(parents=True, exist_ok=True)
    (DATA / "labels").mkdir(exist_ok=True)
    by = defaultdict(list)
    stat = dict(tiles=0, dropped=0, kept=0, grid=TILES)
    k7 = np.ones((7, 7), np.uint8)
    for ip in sorted(fo):
        img = cv2.imread(str(ROOT / ip))
        assert img.shape[:2] == (V2.IMH, V2.IMW), (ip, img.shape)
        lab = cv2.imread(str(W.CLEAN / "train" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED)
        for tx, ty in TILES:
            ls, drop = V2.label_tile(lab, labs, ip, tx, ty)
            stat["dropped"] += len(drop)
            if not ls:
                continue
            tile = img[ty:ty + T, tx:tx + T].copy()
            for iid in drop:
                tile[cv2.dilate((lab[ty:ty + T, tx:tx + T] == iid).astype(np.uint8), k7) > 0] = 114
            st = f"{Path(ip).stem}_{tx}_{ty}"
            cv2.imwrite(str(DATA / "images" / f"{st}.png"), tile)
            (DATA / "labels" / f"{st}.txt").write_text("\n".join(ls) + "\n", encoding="utf-8")
            stat["tiles"] += 1
            stat["kept"] += len(ls)
            by[ip].append((DATA / "images" / f"{st}.png").as_posix())
    for k in range(W.K):
        tr, iv = L.inner_split(fo, k)
        lt = [p for im in sorted(tr) for p in by[im]]
        lv = [p for im in sorted(iv) for p in by[im]]
        (DATA / f"f{k}_train.txt").write_text("\n".join(lt) + "\n", encoding="utf-8")
        (DATA / f"f{k}_inner.txt").write_text("\n".join(lv) + "\n", encoding="utf-8")
        W.yaml_write(DATA / f"f{k}.yaml", DATA, DATA / f"f{k}_train.txt", DATA / f"f{k}_inner.txt", 0.1)
        stat[f"f{k}_train_tiles"] = len(lt)
    (DATA / "ok").write_text(json.dumps(stat))
    print("build", stat, flush=True)
    return stat


def train(k, epochs=None):
    import torch
    from ultralytics import YOLO
    name = f"{NAME}_f{k}" + ("_quick" if epochs else "")
    rd = RUNS / name
    if (rd / "train_done.json").exists():
        print("skip", name)
        return
    rows, fo, _ = L.setup()
    stat = build(rows, fo)
    ep = epochs or 100
    t0 = time.time()
    YOLO(str(ROOT / "yolo11s-pose.pt")).train(data=str(DATA / f"f{k}.yaml"), epochs=ep, patience=ep, lrf=0.01, project=str(RUNS), name=name, **TRAIN)
    mins = (time.time() - t0) / 60
    torch.cuda.empty_cache()
    (rd / "weights" / "best.pt").unlink(missing_ok=True)
    (rd / "train_done.json").write_text(json.dumps(dict(fold=k, minutes=mins, epochs=ep, build=stat)), encoding="utf-8")
    print(f"[{time.strftime('%H:%M')}] {name} {mins:.1f}min", flush=True)


def score():
    import torch
    from ultralytics import YOLO
    rows, fo, norms = L.setup()
    et, folds = {}, []
    for k in range(W.K):
        rd = RUNS / f"{NAME}_f{k}"
        idx = [i for i, r in enumerate(rows) if fo[r["image_path"]] == k]
        cache = rd / "score_cache.json"
        if cache.exists():
            e = {int(i): v for i, v in json.loads(cache.read_text())["last"].items()}
        else:
            m = YOLO(str(rd / "weights" / "last.pt"))
            t0 = time.time()
            e = L.errors(rows, norms, V2.predict(m, rows, idx, TILES), idx)
            sec = time.time() - t0
            cache.write_text(json.dumps(dict(last={str(i): v for i, v in e.items()}, predict_s=sec)), encoding="utf-8")
            del m
            torch.cuda.empty_cache()
        td = json.loads((rd / "train_done.json").read_text())
        folds.append(dict(fold=k, minutes=td["minutes"], **L.summ(e)))
        et.update(e)

    def arm(a):
        E = {}
        for k in range(W.K):
            c = RUNS / f"{a}_f{k}" / "score_cache.json"
            if not c.exists():
                return None
            E.update({int(i): v for i, v in json.loads(c.read_text())["last"].items()})
        return E
    out = dict(rule=__doc__.split("미리 정한 규칙")[1].strip(), tile=T, grid=TILES, runs={"tile3": dict(**L.summ(et), folds=folds)}, cmp={})
    for a in ("R0", "R0b8"):
        E = arm(a)
        if E is None:
            continue
        out["runs"][a] = L.summ(E)
        d = L.boot_diff(rows, E, et)
        lo, hi = d["ci"]
        out["cmp"][f"tile3_minus_{a}"] = dict(median=d, verdict="크롭이 나음" if lo > 0 else "타일이 나음" if hi < 0 else "차이 없음")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rule"}, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "score"])
    ap.add_argument("--fold", type=int)
    ap.add_argument("--epochs", type=int)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.cmd == "train":
        for k in ([a.fold] if a.fold is not None else range(W.K)):
            train(k, a.epochs)
        print("ALL DONE", flush=True)
    else:
        score()


if __name__ == "__main__":
    main()
