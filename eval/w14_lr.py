"""14주차 ① — 모듈 C 2단계(크롭 pose) 를 ReduceLROnPlateau 로 다시 학습해 보기. 학습셋 사진 단위 3-fold. 검증셋·테스트셋은 쓰지 않는다.

  python eval/w14_lr.py boxes                      # 12주차 1단계 모델(k0_v2) 박스를 학습셋 전체에 대해 한 번 구해 둠
  python eval/w14_lr.py train --arm R0 --fold 0    # 하나 학습 (끝난 것은 건너뜀)
  python eval/w14_lr.py train --all                # R0·R1 × fold 0~2 남은 것 모두
  python eval/w14_lr.py score [--curve]            # 채점 → results/week14/lr.json
  python eval/w14_lr.py status

미리 정한 규칙 (결과 보기 전, docs/week14_plan.md 2-2)
- 레시피는 13주차 c384s01 과 같다: 크롭 384 · σ 0.1 · 점 손실 가중치 24 · batch 32 · 증강(mosaic 0, scale 0.2, translate 0.05) · seed 0.
  optimizer=auto 는 lr0 를 무시하므로 같은 값을 명시한다: AdamW, lr0 0.002, momentum 0.9, warmup_bias_lr 0.
- R0 = 선형 감소(lrf 0.01), 100 epoch.
  R1 = ReduceLROnPlateau: 학습률 0.002 고정에서 시작 → 정체 판정 손실이 10 epoch 동안 (상대 1e-4 넘게) 안 내려가면 ×0.1,
       최대 3번(0.000002 까지), 그 뒤 다시 10 epoch 정체면 멈춤. 최대 300 epoch.
- 정체 판정 손실 = 내부 검증 손실(val/pose_loss). 내부 검증 = 각 fold 의 학습 사진 중 15%(seed 0)를 떼어 둔 것.
  채점 fold 는 학습률 결정에 쓰지 않는다. R0·R1 모두 같은 85% 로 학습한다 (학습 데이터 양을 같게).
- 체크포인트는 last.pt (채점 fold 로 best 를 고르지 않음). 10 epoch 마다 저장해 오차 곡선을 그린다.
- 채점용 딸기 박스 = 12주차 1단계 모델 runs/pose/k0_v2 박스 (2026-12-03 결정). R0·R1 이 같은 박스를 쓴다.
  k0_v2 는 학습셋 전체로 학습했으므로 박스가 실제보다 조금 정확할 수 있다 → 13주차 0.042 와 숫자를 바로 잇지 않고 R0 을 기준으로 한다.
- 주 지표: K0 보임(2) 오차 중앙값 · PCK@0.1 (못 찾음 = 틀림). 판정: R1 − R0 중앙값 차이의 사진 단위 bootstrap 95% 구간이
  0 아래면 "나아짐", 0 을 걸치면 "차이 없음", 0 위면 "나빠짐".
"""
import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "tools"))
import w13_ablation as W  # noqa: E402

RUNS = ROOT / "runs" / "w14_lr"
DATA = ROOT / "dataset" / "w14_lr_tmp"
OUT = ROOT / "results" / "week14"
BOXES = OUT / "k0v2_boxes_train.json"
K0V2 = ROOT / "runs" / "pose" / "k0_v2" / "weights" / "best.pt"
K = W.K
INNER = 0.15
SIZE = 384

COMMON = dict(imgsz=384, batch=32, pose=24, optimizer="AdamW", lr0=0.002, momentum=0.9, warmup_bias_lr=0.0,
              save_period=10, **W.AUG_CROP, **W.BASE)
PLATEAU = dict(patience=10, factor=0.1, max_reduce=3, rel=1e-4, key="val/pose_loss", start=0)
ARMS = {
    "R0": dict(epochs=100, lrf=0.01, plateau=None),
    "R1": dict(epochs=300, lrf=1.0, plateau=PLATEAU),    # lrf 1.0 = 선형 감소 없음(학습률은 콜백이 정함)
    # 2차 (2026-12-04, R1 결과를 본 뒤 정함 — R1b 는 사후 실험)
    "R2": dict(epochs=200, lrf=0.01, plateau=None),      # 선형 감소를 200 epoch 에 걸쳐
    "R1b": dict(epochs=300, lrf=1.0, plateau=dict(PLATEAU, patience=20, start=100)),   # 100 epoch 까지는 정체 판정 안 함
    # 3차 (2026-12-04) — 타일 v3(batch 8) 비교용 대조: R0 에서 batch 만 32 → 8
    "R0b8": dict(epochs=100, lrf=0.01, plateau=None, over=dict(batch=8)),
    # 4차 (2026-12-05) — R0 에서 학습 라벨만: K0 '애매' → '안 보임'
    "A1": dict(epochs=100, lrf=0.01, plateau=None, amb_hidden=True),
}
COMPARE = [("R0", "R1"), ("R0", "R2"), ("R2", "R1b"), ("R0", "R1b"), ("R0", "R0b8"), ("R0", "A1")]   # (기준, 비교 대상)


def setup():
    rows = W.rows_train()
    fo = W.folds(rows)
    norms = [float(np.sqrt(float(r["mask_area"]))) for r in rows]
    return rows, fo, norms


def inner_split(fo, k):
    ims = sorted(im for im, f in fo.items() if f != k)
    random.Random(100 + k).shuffle(ims)
    n = round(len(ims) * INNER)
    return set(ims[n:]), set(ims[:n])          # (학습, 내부 검증)


def build_lists(rows, fo, DATA=DATA):  # noqa: N803
    src = W.build_crop(rows, fo, SIZE, "resize")    # 13주차와 같은 크롭 (정답 박스 + 흔든 박스 2개, seed 0)
    stem2im = {Path(r["image_path"]).stem: r["image_path"] for r in rows}
    by = defaultdict(list)
    for p in sorted((src / "images").glob("*.png")):
        stem, _iid, j = p.stem.rsplit("_", 2)
        by[stem2im[stem]].append((p.as_posix(), int(j)))
    DATA.mkdir(parents=True, exist_ok=True)
    for k in range(K):
        tr, iv = inner_split(fo, k)
        lt = [p for im in sorted(tr) for p, _ in by[im]]
        lv = [p for im in sorted(iv) for p, j in by[im] if j == 0]
        (DATA / f"f{k}_train.txt").write_text("\n".join(lt) + "\n", encoding="utf-8")
        (DATA / f"f{k}_inner.txt").write_text("\n".join(lv) + "\n", encoding="utf-8")
        W.yaml_write(DATA / f"f{k}.yaml", src, DATA / f"f{k}_train.txt", DATA / f"f{k}_inner.txt", 0.1)
    return src


# ------------------------------------------------------------------ ReduceLROnPlateau
def add_plateau(model, log, P):
    import torch.optim as optim
    st = dict(f=1.0, best=float("inf"), bad=0, n=0)
    PLATEAU = P  # noqa: N806  (아래 코드가 이 이름을 씀)

    def on_train_start(tr):
        tr.lf = lambda _e: st["f"]                     # 워밍업도 같은 값을 목표로 쓴다
        tr.scheduler = optim.lr_scheduler.LambdaLR(tr.optimizer, lr_lambda=lambda _e: st["f"])

    def on_fit_epoch_end(tr):
        v = float(tr.metrics.get(PLATEAU["key"], float("nan")))
        ep = tr.epoch + 1
        if not np.isfinite(v) or (log and log[-1]["epoch"] == ep):   # 학습 끝 final_eval 에서 한 번 더 불림 → 무시
            return
        if ep <= PLATEAU["start"]:                     # 이 epoch 까지는 학습률 고정, 판정 안 함 (가장 낮은 손실만 기억)
            st["best"] = min(st["best"], v)
            log.append(dict(epoch=ep, loss=v, best=st["best"], bad=0, factor=st["f"], event=None))
            return
        if v < st["best"] * (1 - PLATEAU["rel"]):
            st["best"], st["bad"] = v, 0
        else:
            st["bad"] += 1
        ev = None
        if st["bad"] >= PLATEAU["patience"]:
            if st["n"] < PLATEAU["max_reduce"]:
                st["f"] *= PLATEAU["factor"]
                st["n"] += 1
                st["bad"] = 0
                ev = f"reduce→{st['f']:g}"
            else:
                tr.stop = True
                ev = "stop"
        log.append(dict(epoch=ep, loss=v, best=st["best"], bad=st["bad"], factor=st["f"], event=ev))
        if ev:
            print(f"  [plateau] epoch {ep} {ev} (loss {v:.5f}, best {st['best']:.5f})", flush=True)

    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)


def train(arm, k, epochs=None, tag=""):
    import torch
    from ultralytics import YOLO
    name = f"{arm}_f{k}{tag}"
    rd = RUNS / name
    if (rd / "train_done.json").exists():
        print("skip", name)
        return False
    rows, fo, _ = setup()
    a = ARMS[arm]
    yml = DATA / f"f{k}.yaml"
    if a.get("amb_hidden"):                            # 학습 라벨에서 K0 '애매(1)' → '안 보임(0)' (크롭 사진은 같음)
        rows_b = [dict(r, k0_v="0", k0_x="0", k0_y="0") if r["k0_v"] == "1" else r for r in rows]
        old = W.DATA
        W.DATA = ROOT / "dataset" / "w14_amb_tmp"
        try:
            build_lists(rows_b, fo, W.DATA / "lists")
        finally:
            yml = W.DATA / "lists" / f"f{k}.yaml"
            W.DATA = old
    else:
        build_lists(rows, fo)
    model = YOLO(str(ROOT / "yolo11s-pose.pt"))
    log = []
    if a["plateau"]:
        add_plateau(model, log, a["plateau"])
    ep = epochs or a["epochs"]
    t0 = time.time()
    model.train(data=str(yml), epochs=ep, patience=ep, lrf=a["lrf"], project=str(RUNS), name=name, **{**COMMON, **a.get("over", {})})
    mins = (time.time() - t0) / 60
    del model
    torch.cuda.empty_cache()
    (rd / "weights" / "best.pt").unlink(missing_ok=True)
    (rd / "train_done.json").write_text(json.dumps(dict(arm=arm, fold=k, minutes=mins, epochs_max=ep, plateau_log=log), ensure_ascii=False), encoding="utf-8")
    print(f"[{time.strftime('%H:%M')}] {name} {mins:.1f}min", flush=True)
    return True


# ------------------------------------------------------------------ 박스 · 채점
def boxes():
    from ultralytics import YOLO
    if BOXES.exists():
        print("exists", BOXES)
        return
    rows, _, _ = setup()
    m = YOLO(str(K0V2))
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["image_path"]].append(i)
    out = {}
    for ip, ii in by.items():
        img = cv2.imread(str(ROOT / ip))
        b, s, _, _ = W.dets_full(m, img, 1024)
        lab = cv2.imread(str(W.CLEAN / "train" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED)
        mt = W.match(lab, b, s)
        for i in ii:
            p = mt.get(int(rows[i]["instance_id"]))
            if p is not None:
                out[str(i)] = [float(v) for v in b[p]]
    OUT.mkdir(parents=True, exist_ok=True)
    BOXES.write_text(json.dumps(dict(model=str(K0V2.relative_to(ROOT)), imgsz=1024, conf=0.25, n_rows=len(rows), found=len(out), boxes=out)), encoding="utf-8")
    print(f"boxes {len(out)}/{len(rows)}")


def errors(rows, norms, preds, idx):
    v = [i for i in idx if int(rows[i]["k0_v"]) == 2]
    return {i: (np.hypot(preds[i]["k0"][0] - float(rows[i]["k0_x"]), preds[i]["k0"][1] - float(rows[i]["k0_y"])) / norms[i]
                if i in preds else np.inf) for i in v}


def summ(e):
    a = np.array(list(e.values()))
    return dict(n=len(a), median=float(np.median(a)), pck10=float((a <= .1).mean()), pck20=float((a <= .2).mean()))


def boot_diff(rows, ea, eb, n=2000, seed=0):
    """중앙값(b) − 중앙값(a), 사진 단위로 다시 뽑기."""
    ims = defaultdict(list)
    for i in ea:
        ims[rows[i]["image_path"]].append(i)
    keys = sorted(ims)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        ii = [i for kk in rng.choice(len(keys), len(keys)) for i in ims[keys[kk]]]
        d.append(np.median([eb[i] for i in ii]) - np.median([ea[i] for i in ii]))
    base = float(np.median(list(eb.values())) - np.median(list(ea.values())))
    return dict(diff=base, ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])


def score(curve=False):
    import torch
    from ultralytics import YOLO
    rows, fo, norms = setup()
    det = {int(i): tuple(v) for i, v in json.loads(BOXES.read_text())["boxes"].items()}
    e_crop = dict(kind="crop", size=SIZE, mode="resize", imgsz=SIZE)
    res, errs = {}, {}
    for arm in ARMS:
        if not all((RUNS / f"{arm}_f{k}" / "train_done.json").exists() for k in range(K)):
            continue
        ea, folds, crv = {}, [], defaultdict(dict)
        for k in range(K):
            rd = RUNS / f"{arm}_f{k}"
            idx = [i for i, r in enumerate(rows) if fo[r["image_path"]] == k]
            cache = rd / "score_cache.json"                # 한 번 채점한 fold 는 다시 예측하지 않음
            C = json.loads(cache.read_text()) if cache.exists() else {}
            if "last" not in C:
                m = YOLO(str(rd / "weights" / "last.pt"))
                C["last"] = {str(i): v for i, v in errors(rows, norms, W.predict_fold(m, e_crop, rows, idx, det), idx).items()}
                del m
            if curve and "curve" not in C:
                C["curve"] = {}
                for ck in sorted((rd / "weights").glob("epoch*.pt"), key=lambda p: int(p.stem[5:])):
                    mm = YOLO(str(ck))
                    C["curve"][ck.stem[5:]] = {str(i): v for i, v in errors(rows, norms, W.predict_fold(mm, e_crop, rows, idx, det), idx).items()}
                    del mm
            torch.cuda.empty_cache()
            cache.write_text(json.dumps(C), encoding="utf-8")
            e = {int(i): v for i, v in C["last"].items()}
            ea.update(e)
            td = json.loads((rd / "train_done.json").read_text(encoding="utf-8"))
            ran = len((rd / "results.csv").read_text().strip().splitlines()) - 1
            folds.append(dict(fold=k, epochs_ran=ran, minutes=td["minutes"],
                              reduce_at=[p["epoch"] for p in td["plateau_log"] if p["event"] and p["event"].startswith("reduce")], **summ(e)))
            for ep, d in C.get("curve", {}).items():
                crv[int(ep)][k] = {int(i): v for i, v in d.items()}
        errs[arm] = ea
        res[arm] = dict(**summ(ea), folds=folds)
        if curve:
            res[arm]["curve"] = [dict(epoch=ep, **summ({i: v for d in fk.values() for i, v in d.items()}))
                                 for ep, fk in sorted(crv.items()) if len(fk) == K]
    out = dict(rule=__doc__.split("미리 정한 규칙")[1].strip(), boxes=str(BOXES.relative_to(ROOT)), runs=res)
    for a0, a1 in COMPARE:
        if a0 in errs and a1 in errs:
            d = boot_diff(rows, errs[a0], errs[a1])
            lo, hi = d["ci"]
            out[f"{a1}_minus_{a0}"] = dict(median=d, verdict="나아짐" if hi < 0 else "나빠짐" if lo > 0 else "차이 없음")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lr.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({a: {kk: v for kk, v in r.items() if kk not in ("folds", "curve")} for a, r in res.items()}, ensure_ascii=False))
    for kk, v in out.items():
        if "_minus_" in kk:
            print(kk, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["boxes", "train", "score", "status"])
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--fold", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--epochs", type=int, help="시험용 짧은 학습 (이름에 _quick 이 붙음)")
    ap.add_argument("--curve", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.cmd == "boxes":
        boxes()
    elif a.cmd == "status":
        for arm in ARMS:
            print(arm, [(RUNS / f"{arm}_f{k}" / "train_done.json").exists() for k in range(K)])
    elif a.cmd == "train":
        todo = [(arm, k) for arm in ARMS for k in range(K)] if a.all else [(a.arm, a.fold)]
        for arm, k in todo:
            train(arm, k, a.epochs, "_quick" if a.epochs else "")
        print("ALL DONE", flush=True)
    else:
        score(a.curve)


if __name__ == "__main__":
    main()
