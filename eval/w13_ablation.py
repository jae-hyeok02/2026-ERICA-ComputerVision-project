"""13주차 재실험 — 조건을 맞춘 절단점(모듈 C) 비교. 학습셋 사진 단위 3-fold 교차검증. 검증셋·테스트셋은 쓰지 않는다.

  python eval/w13_ablation.py --minutes 110      # 남은 실험을 순서대로 실행 (끝난 것은 건너뜀, 시간이 다 되면 다음 실험 전에 멈춤)
  python eval/w13_ablation.py --status

왜 교차검증인가: 검증셋은 과경 '보임' 딸기가 22개뿐이라 1개 차이로 PCK가 4.5%p 움직인다. 학습셋을 사진 단위로 3등분해
돌아가며 평가하면 보임 221개·애매 41개·안 보임 238개를 모두 '학습에 안 쓴 사진'으로 잴 수 있다.

미리 정한 규칙 (결과 보기 전)
- 체크포인트는 모든 실험에서 last.pt (평가 fold 로 best 를 고르지 않는다). patience = epochs (조기 종료 없음), seed 0.
- 주 지표: K0 보임(2) 오차 중앙값, PCK@0.1 (못 찾은 딸기는 틀린 것으로 셈). 보조: PCK@0.2, K1, 안 보임 AUC,
  안 보임 재현율 95%를 지킬 때 '보이는데 보류' 비율.
- 차이는 같은 딸기끼리 짝지어 사진 단위 부트스트랩 95% 구간으로 본다 (eval/w13_report.py).

실험 묶음
 E1 손실 가중치 × epoch (전체 사진 1024, k0_v1 과 같은 증강): 점 가중치 {12, 24} × epoch {40, 100}
 E2 입력 방식 (점 가중치 24, 100 epoch, 증강 동일 = mosaic 0 · scale 0.2 · translate 0.05)
    full_cr  전체 사진 1024          tile512  512px 조각을 확대 없이     tile768  512px 조각을 768로 1.5배 확대
    c384     12주차 크롭(384)        c384half 192로 줄였다 384로 되돌린 크롭(화질 저하 시험)
    c576     같은 크롭을 576으로     n576     크기를 바꾸지 않고 원본 픽셀 그대로 576 창을 자름
 E3 손실 함수 폭 σ (c384, Ultralytics 기본 σ = 1/점 개수 = 0.5 → 0.1)
2단계(크롭) 평가의 딸기 박스는 같은 fold 의 전체 사진 모델(p24e100) 검출 박스를 쓴다 (정답 박스를 주지 않음).
"""
import argparse
import csv
import json
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from modules import c_rule as C  # noqa: E402
from val_c import gt_boxes, iou  # noqa: E402  (eval/ 폴더)

CLEAN = ROOT / "dataset" / "StrawDI_Db1_noflower"
POSE = ROOT / "dataset" / "k0_pose"
RUNS = ROOT / "runs" / "w13_abl"
DATA = ROOT / "dataset" / "w13_abl_tmp"          # 임시 학습 조각 (git 제외, 다 쓰면 지움)
K = 3
BASE = dict(seed=0, deterministic=True, plots=False, verbose=False, exist_ok=True, flipud=0.0, fliplr=0.5, hsv_h=0.0, hsv_s=0.0,
            workers=1, device=0)
AUG_FULL = dict(mosaic=1.0, scale=0.5, translate=0.1)          # k0_v1·k0_v2 와 같음
AUG_CROP = dict(mosaic=0.0, scale=0.2, translate=0.05)         # k0crop_v1 과 같음

EXP = {}
for e in (40, 100):
    for p in (12, 24):
        EXP[f"p{p}e{e}"] = dict(kind="full", imgsz=1024, batch=6, epochs=e, pose=p, aug=AUG_FULL, curve=True)
EXP["c384"] = dict(kind="crop", size=384, mode="resize", imgsz=384, batch=32, epochs=100, pose=24, aug=AUG_CROP, curve=True)
EXP["full_cr"] = dict(kind="full", imgsz=1024, batch=6, epochs=100, pose=24, aug=AUG_CROP, curve=False)
EXP["c384half"] = dict(kind="crop", size=384, mode="half", imgsz=384, batch=32, epochs=100, pose=24, aug=AUG_CROP)
EXP["n576"] = dict(kind="crop", size=576, mode="native", imgsz=576, batch=16, epochs=100, pose=24, aug=AUG_CROP)
EXP["c576"] = dict(kind="crop", size=576, mode="resize", imgsz=576, batch=16, epochs=100, pose=24, aug=AUG_CROP)
EXP["c384s01"] = dict(kind="crop", size=384, mode="resize", imgsz=384, batch=32, epochs=100, pose=24, aug=AUG_CROP, sigma=0.1)
EXP["tile512"] = dict(kind="tile", imgsz=512, batch=24, epochs=100, pose=24, aug=AUG_CROP)
EXP["tile768"] = dict(kind="tile", imgsz=768, batch=10, epochs=100, pose=24, aug=AUG_CROP)
ORDER = ["p24e100", "c384", "p12e100", "p12e40", "p24e40", "full_cr", "c384s01", "c384half", "n576", "c576", "tile512", "tile768"]

TILE, TX, TY = 512, (0, 248, 496), (0, 244)
MT, MS, MB = 1.0, 0.5, 0.2


# ------------------------------------------------------------------ 데이터
def rows_train():
    return C.load_rows("train")


def folds(rows):
    ims = sorted({r["image_path"] for r in rows})
    random.Random(0).shuffle(ims)
    return {im: i % K for i, im in enumerate(ims)}


def box_of(r):
    return (float(r["x1"]), float(r["y1"]), float(r["x2"]) + 1, float(r["y2"]) + 1)


def geom(box):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    s = max(bw * (1 + 2 * MS), bh * (1 + MT + MB))
    mx, my = (x1 + x2) / 2, ((y1 - MT * bh) + (y2 + MB * bh)) / 2
    return mx, my, s


def crop_img(img, box, size, mode):
    """→ (크롭, (x0, y0, s)). 원본 = x0 + 크롭좌표 * s / size"""
    mx, my, s = geom(box)
    if mode == "native":
        s = float(size)
        mx, my = round(mx), round(my)
    x0, y0 = mx - s / 2, my - s / 2

    def warp(n):
        M = np.array([[n / s, 0, -x0 * n / s], [0, n / s, -y0 * n / s]], np.float32)
        fl = cv2.INTER_NEAREST if mode == "native" else cv2.INTER_CUBIC
        return cv2.warpAffine(img, M, (n, n), flags=fl, borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    if mode == "half":
        big = warp(384)
        out = cv2.resize(cv2.resize(big, (192, 192), interpolation=cv2.INTER_AREA), (size, size), interpolation=cv2.INTER_CUBIC)
    else:
        out = warp(size)
    return out, (x0, y0, s)


def label_lines(lab, labs, img_path, x0, y0, s, size, min_vis):
    lines = []
    for iid, (a1, b1, a2, b2) in gt_boxes(lab).items():
        bx = [(a1 - x0) * size / s, (b1 - y0) * size / s, (a2 - x0) * size / s, (b2 - y0) * size / s]
        cx1, cy1, cx2, cy2 = max(bx[0], 0), max(bx[1], 0), min(bx[2], size), min(bx[3], size)
        if cx2 <= cx1 or cy2 <= cy1 or (cx2 - cx1) * (cy2 - cy1) < min_vis * (bx[2] - bx[0]) * (bx[3] - bx[1]):
            continue
        kp = [0.0, 0.0, 0, 0.0, 0.0, 0]
        r = labs.get((img_path, str(iid)))
        if r is not None:
            kp = []
            for x, y, v in ((r["k0_x"], r["k0_y"], r["k0_v"]), (r["k1_x"], r["k1_y"], r["k1_v"])):
                v = int(v)
                if v > 0:
                    px, py = (float(x) - x0) * size / s, (float(y) - y0) * size / s
                    if 0 <= px < size and 0 <= py < size:
                        kp += [px / size, py / size, v]
                        continue
                kp += [0.0, 0.0, 0]
        vals = [0, (cx1 + cx2) / 2 / size, (cy1 + cy2) / 2 / size, (cx2 - cx1) / size, (cy2 - cy1) / size] + kp
        lines.append(" ".join(str(v) if isinstance(v, int) else f"{v:.6f}" for v in vals))
    return lines


def yaml_write(path, root, tr, va, sigma=None):
    t = f"path: {Path(root).as_posix()}\ntrain: {Path(tr).as_posix()}\nval: {Path(va).as_posix()}\nkpt_shape: [2, 3]\nflip_idx: [0, 1]\nnames:\n  0: strawberry\n"
    if sigma:
        t += f"kpt_oks_sigmas: [{sigma}, {sigma}]\n"
    Path(path).write_text(t, encoding="utf-8")


def build_full(rows, fo):
    d = DATA / "full"
    d.mkdir(parents=True, exist_ok=True)
    for k in range(K):
        for part in ("train", "val"):
            ls = [(POSE / "images" / "train" / Path(im).name).as_posix() for im, f in sorted(fo.items()) if (f == k) == (part == "val")]
            (d / f"f{k}_{part}.txt").write_text("\n".join(ls) + "\n", encoding="utf-8")
        yaml_write(d / f"f{k}.yaml", d, d / f"f{k}_train.txt", d / f"f{k}_val.txt")


def build_crop(rows, fo, size, mode):
    d = DATA / f"crop_{mode}{size}"
    if (d / "ok").exists():
        return d
    if d.exists():
        shutil.rmtree(d)
    rng = np.random.default_rng(0)
    labs = {(r["image_path"], r["instance_id"]): r for r in rows}
    (d / "images").mkdir(parents=True)
    (d / "labels").mkdir()
    cache, lists = {}, defaultdict(list)
    for r in rows:
        ip = r["image_path"]
        if ip not in cache:
            cache.clear()
            cache[ip] = (cv2.imread(str(ROOT / ip)), cv2.imread(str(CLEAN / "train" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED))
        img, lab = cache[ip]
        b = box_of(r)
        w, h = b[2] - b[0], b[3] - b[1]
        js = [np.array(b) + rng.uniform(-0.08, 0.08, 4) * np.array([w, h, w, h]) for _ in range(2)]
        for j, bb in enumerate([b] + js):
            cr, (x0, y0, s) = crop_img(img, bb, size, mode)
            st = f"{Path(ip).stem}_{r['instance_id']}_{j}"
            cv2.imwrite(str(d / "images" / f"{st}.png"), cr)
            (d / "labels" / f"{st}.txt").write_text("\n".join(label_lines(lab, labs, ip, x0, y0, s, size, 0.3)) + "\n", encoding="utf-8")
            p = (d / "images" / f"{st}.png").as_posix()
            for k in range(K):
                if fo[ip] != k:
                    lists[(k, "train")].append(p)
                elif j == 0:
                    lists[(k, "val")].append(p)
    for (k, part), ls in lists.items():
        (d / f"f{k}_{part}.txt").write_text("\n".join(ls) + "\n", encoding="utf-8")
    for k in range(K):
        yaml_write(d / f"f{k}.yaml", d, d / f"f{k}_train.txt", d / f"f{k}_val.txt")
        yaml_write(d / f"f{k}_s01.yaml", d, d / f"f{k}_train.txt", d / f"f{k}_val.txt", 0.1)
    (d / "ok").write_text("1")
    return d


def build_tile(rows, fo):
    d = DATA / "tile"
    if (d / "ok").exists():
        return d
    if d.exists():
        shutil.rmtree(d)
    labs = {(r["image_path"], r["instance_id"]): r for r in rows}
    (d / "images").mkdir(parents=True)
    (d / "labels").mkdir()
    lists = defaultdict(list)
    for ip in sorted(fo):
        img = cv2.imread(str(ROOT / ip))
        lab = cv2.imread(str(CLEAN / "train" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED)
        for ty in TY:
            for tx in TX:
                ls = label_lines(lab, labs, ip, tx, ty, float(TILE), TILE, 0.5)
                if not ls:
                    continue
                st = f"{Path(ip).stem}_{tx}_{ty}"
                cv2.imwrite(str(d / "images" / f"{st}.png"), img[ty:ty + TILE, tx:tx + TILE])
                (d / "labels" / f"{st}.txt").write_text("\n".join(ls) + "\n", encoding="utf-8")
                p = (d / "images" / f"{st}.png").as_posix()
                for k in range(K):
                    lists[(k, "val" if fo[ip] == k else "train")].append(p)
    for (k, part), ls in lists.items():
        (d / f"f{k}_{part}.txt").write_text("\n".join(ls) + "\n", encoding="utf-8")
    for k in range(K):
        yaml_write(d / f"f{k}.yaml", d, d / f"f{k}_train.txt", d / f"f{k}_val.txt")
    (d / "ok").write_text("1")
    return d


# ------------------------------------------------------------------ 예측
def nms(b, s, t=0.5):
    keep = []
    for i in np.argsort(-s):
        if all(iou(b[i], b[j]) < t for j in keep):
            keep.append(i)
    return keep


def dets_full(model, img, imgsz):
    r = model.predict(img, imgsz=imgsz, conf=0.25, verbose=False)[0]
    if r.boxes is None or not len(r.boxes):
        return np.zeros((0, 4)), np.zeros(0), np.zeros((0, 2, 2)), np.zeros((0, 2))
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()


def dets_tile(model, img, imgsz):
    H, W = img.shape[:2]
    B, S, X, Q = [], [], [], []
    for ty in TY:
        for tx in TX:
            b, s, kx, kc = dets_full(model, img[ty:ty + TILE, tx:tx + TILE], imgsz)
            for i in range(len(b)):
                # 조각 안쪽 경계에 걸린(잘린) 박스는 버린다 — 겹친 옆 조각이 온전히 본다
                x1, y1, x2, y2 = b[i]
                cut = ((x1 < 2 and tx > 0) or (y1 < 2 and ty > 0) or (x2 > TILE - 2 and tx + TILE < W) or (y2 > TILE - 2 and ty + TILE < H))
                o = np.array([tx, ty, tx, ty], float)
                B.append(b[i] + o)
                S.append(s[i] * (0.5 if cut else 1.0))
                X.append(kx[i] + np.array([tx, ty]))
                Q.append(kc[i])
    if not B:
        return np.zeros((0, 4)), np.zeros(0), np.zeros((0, 2, 2)), np.zeros((0, 2))
    B, S, X, Q = np.array(B), np.array(S), np.array(X), np.array(Q)
    k = nms(B, S)
    return B[k], S[k], X[k], Q[k]


def match(lab, boxes, conf):
    gts, used, m = gt_boxes(lab), set(), {}
    for p in np.argsort(-conf):
        best, bid = 0.5, None
        for gid, gb in gts.items():
            if gid in used:
                continue
            v = iou(boxes[p], gb)
            if v >= best:
                best, bid = v, gid
        if bid is not None:
            used.add(bid)
            m[bid] = p
    return m


def predict_fold(model, e, rows, idx, det_boxes=None):
    out, by = {}, defaultdict(list)
    for i in idx:
        by[rows[i]["image_path"]].append(i)
    for ip, ii in by.items():
        img = cv2.imread(str(ROOT / ip))
        if e["kind"] in ("full", "tile"):
            b, s, kx, kc = (dets_full if e["kind"] == "full" else dets_tile)(model, img, e["imgsz"])
            lab = cv2.imread(str(CLEAN / "train" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED)
            m = match(lab, b, s)
            for i in ii:
                p = m.get(int(rows[i]["instance_id"]))
                if p is not None:
                    out[i] = dict(box=[float(v) for v in b[p]], k0=kx[p][0].tolist(), c0=float(kc[p][0]), k1=kx[p][1].tolist(), c1=float(kc[p][1]))
        else:
            for i in ii:
                box = det_boxes.get(i)
                if box is None:
                    continue
                cr, (x0, y0, s) = crop_img(img, box, e["size"], e["mode"])
                sz = e["size"]
                r = model.predict(cr, imgsz=e["imgsz"], conf=0.1, verbose=False)[0]
                if r.boxes is None or not len(r.boxes):
                    continue
                tb = [(box[0] - x0) * sz / s, (box[1] - y0) * sz / s, (box[2] - x0) * sz / s, (box[3] - y0) * sz / s]
                bx = r.boxes.xyxy.cpu().numpy()
                j = int(np.argmax([iou(q, tb) for q in bx]))
                kx, kc = r.keypoints.xy.cpu().numpy()[j], r.keypoints.conf.cpu().numpy()[j]
                o = lambda q: [float(x0 + q[0] * s / sz), float(y0 + q[1] * s / sz)]  # noqa: E731
                out[i] = dict(box=list(box), k0=o(kx[0]), c0=float(kc[0]), k1=o(kx[1]), c1=float(kc[1]))
    return out


def quick(rows, norms, preds, idx):
    """fold 하나의 K0 보임 오차 중앙값·PCK (못 찾음 = 틀림)."""
    v = [i for i in idx if int(rows[i]["k0_v"]) == 2]
    e = [np.hypot(preds[i]["k0"][0] - float(rows[i]["k0_x"]), preds[i]["k0"][1] - float(rows[i]["k0_y"])) / norms[i] if i in preds else np.inf
         for i in v]
    e = np.array(e)
    return dict(n=len(v), median=float(np.median(e)), pck10=float((e <= .1).mean()), pck20=float((e <= .2).mean()))


# ------------------------------------------------------------------ 실행
def run(name, k, rows, fo, norms):
    from ultralytics import YOLO
    import torch
    e = EXP[name]
    rd = RUNS / f"{name}_f{k}"
    done = rd / "done.json"
    if done.exists():
        return False
    idx = [i for i, r in enumerate(rows) if fo[r["image_path"]] == k]
    det_boxes = None
    if e["kind"] == "full":
        y = DATA / "full" / f"f{k}.yaml"
    elif e["kind"] == "tile":
        y = build_tile(rows, fo) / f"f{k}.yaml"
    else:
        y = build_crop(rows, fo, e["size"], e["mode"]) / (f"f{k}_s01.yaml" if e.get("sigma") else f"f{k}.yaml")
        base = json.loads((RUNS / f"p24e100_f{k}" / "done.json").read_text())["preds"]
        det_boxes = {int(i): tuple(v["box"]) for i, v in base.items()}
    if rd.exists():
        shutil.rmtree(rd)
    t0 = time.time()
    curve = []
    model = YOLO(str(ROOT / "yolo11s-pose.pt"))
    if e.get("curve"):
        def cb(tr):
            ep = tr.epoch + 1
            if ep % 10 == 0 or ep == tr.epochs:
                m2 = YOLO(str(tr.last))
                q = quick(rows, norms, predict_fold(m2, e, rows, idx, det_boxes), idx)
                curve.append(dict(epoch=ep, **q))
                del m2
                torch.cuda.empty_cache()
        model.add_callback("on_model_save", cb)
    model.train(data=str(y), epochs=e["epochs"], patience=e["epochs"], imgsz=e["imgsz"], batch=e["batch"], pose=e["pose"],
                project=str(RUNS), name=f"{name}_f{k}", **e["aug"], **BASE)
    mins = (time.time() - t0) / 60
    del model
    torch.cuda.empty_cache()
    m = YOLO(str(rd / "weights" / "last.pt"))
    t1 = time.time()
    preds = predict_fold(m, e, rows, idx, det_boxes)
    q = quick(rows, norms, preds, idx)
    done.write_text(json.dumps(dict(name=name, fold=k, minutes=mins, predict_s=time.time() - t1, n=len(idx), quick=q, curve=curve,
                                    preds={str(i): v for i, v in preds.items()})), encoding="utf-8")
    (rd / "weights" / "best.pt").unlink(missing_ok=True)      # 쓰지 않는 체크포인트 (디스크)
    print(f"[{time.strftime('%H:%M')}] {name} f{k} {mins:.1f}min {q}", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=110)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    todo = [(n, k) for n in (a.only or ORDER) for k in range(K)]
    if a.status:
        dn = [(n, k) for n, k in todo if (RUNS / f"{n}_f{k}" / "done.json").exists()]
        print(f"{len(dn)}/{len(todo)} done; next:", [t for t in todo if t not in dn][:3])
        return
    rows = rows_train()
    fo = folds(rows)
    norms = [float(np.sqrt(float(r["mask_area"]))) for r in rows]
    build_full(rows, fo)
    t0 = time.time()
    need = {"crop_resize384": ["c384", "c384s01"], "crop_half384": ["c384half"], "crop_native576": ["n576"], "crop_resize576": ["c576"], "tile": ["tile512", "tile768"]}
    for n, k in todo:
        if time.time() - t0 > a.minutes * 60:
            print("TIME", flush=True)
            return
        run(n, k, rows, fo, norms)
        for d, ns in need.items():                       # 다 쓴 학습 조각(임시 폴더)은 지운다 — 다시 만들 수 있음
            if (DATA / d).exists() and all((RUNS / f"{x}_f{q}" / "done.json").exists() for x in ns for q in range(K)):
                shutil.rmtree(DATA / d)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
