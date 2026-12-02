"""13주차 최종 후보 — σ 0.1 크롭 pose 를 학습셋 전체(500개)로 다시 학습하고, 지금 최종 모델(k0crop_v1)과 같은 방법으로 비교한다.

  python eval/w13_final_c.py train     # → runs/w13_final/c384s01_full/weights/last.pt
  python eval/w13_final_c.py eval      # → results/week13/c_final_candidate.json

학습 설정은 3-fold 의 c384s01 과 같다 (100 epoch, 점 가중치 24, mosaic 0 · scale 0.2 · translate 0.05, batch 32, seed 0, last.pt).
달라진 것은 학습 사진이 3분의 2 → 전체가 된 것 하나뿐이다. 검증셋은 학습 중 곡선을 그리는 데만 쓰고 체크포인트는 고르지 않는다.
k0crop_v1 과는 σ 말고도 epoch(120 vs 100)·체크포인트(best vs last)가 다르다 — 이 비교는 "어느 모델을 쓸까"이고, σ 만의 효과는 3-fold(c384 vs c384s01)가 답한다.
비교 (테스트셋은 쓰지 않는다)
  검증셋: k0_v2(전체 사진 모델)가 찾은 박스로 크롭 → 두 크롭 모델에 똑같이 넣는다. 못 찾은 딸기는 틀린 것으로 센다.
          k0crop_v1 은 검증셋으로 best.pt 를 골랐으므로 검증셋 비교는 k0crop_v1 에 유리하다.
          안 보임 임계값은 두 모델 모두 검증셋에서 '안 보임 재현율 95% 이상' 규칙으로 다시 정한다 (σ 를 바꾸면 신뢰도 크기가 달라져 0.92 를 그대로 못 쓴다).
  새 사진: eval/w13_external_c.py 와 같은 imanlab 완숙 딸기, 정답 박스 크롭.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_ablation as W  # noqa: E402
from modules import c_rule as C  # noqa: E402
from val_c import gt_boxes  # noqa: E402

NAME = "c384s01_full"
RUN = ROOT / "runs" / "w13_final"
DATA = ROOT / "dataset" / "w13_final_tmp"          # 임시 학습 조각 (git 제외, 학습 후 지움)
CAND = RUN / NAME / "weights" / "last.pt"
CUR = ROOT / "runs" / "pose" / "k0crop_v1" / "weights" / "best.pt"
DET = ROOT / "runs" / "pose" / "k0_v2" / "weights" / "best.pt"
OUT = ROOT / "results" / "week13" / "c_final_candidate.json"
E = W.EXP["c384s01"]


def label_dir(split):
    return W.CLEAN / split / "label"


def build():
    if (DATA / "ok").exists():
        return DATA
    rng = np.random.default_rng(0)
    (DATA / "images").mkdir(parents=True, exist_ok=True)
    (DATA / "labels").mkdir(exist_ok=True)
    lists = defaultdict(list)
    for split in ("train", "val"):
        rows = C.load_rows(split)
        labs = {(r["image_path"], r["instance_id"]): r for r in rows}
        for r in rows:
            ip = r["image_path"]
            img = cv2.imread(str(ROOT / ip))
            lab = cv2.imread(str(label_dir(split) / Path(ip).name), cv2.IMREAD_UNCHANGED)
            b = W.box_of(r)
            w, h = b[2] - b[0], b[3] - b[1]
            bbs = [b] + ([np.array(b) + rng.uniform(-0.08, 0.08, 4) * np.array([w, h, w, h]) for _ in range(2)] if split == "train" else [])
            for j, bb in enumerate(bbs):
                cr, (x0, y0, s) = W.crop_img(img, bb, E["size"], E["mode"])
                st = f"{split}_{Path(ip).stem}_{r['instance_id']}_{j}"
                cv2.imwrite(str(DATA / "images" / f"{st}.png"), cr)
                (DATA / "labels" / f"{st}.txt").write_text("\n".join(W.label_lines(lab, labs, ip, x0, y0, s, E["size"], 0.3)) + "\n", encoding="utf-8")
                lists[split].append((DATA / "images" / f"{st}.png").as_posix())
    for split, ls in lists.items():
        (DATA / f"{split}.txt").write_text("\n".join(ls) + "\n", encoding="utf-8")
    W.yaml_write(DATA / "s01.yaml", DATA, DATA / "train.txt", DATA / "val.txt", E["sigma"])
    (DATA / "ok").write_text("1")
    print("crops", {k: len(v) for k, v in lists.items()}, flush=True)
    return DATA


def train():
    import shutil
    from ultralytics import YOLO
    d = build()
    YOLO(str(ROOT / "yolo11s-pose.pt")).train(data=str(d / "s01.yaml"), epochs=E["epochs"], patience=E["epochs"], imgsz=E["imgsz"], batch=E["batch"],
                                              pose=E["pose"], project=str(RUN), name=NAME, **E["aug"], **W.BASE)
    (RUN / NAME / "weights" / "best.pt").unlink(missing_ok=True)      # 검증셋으로 고른 체크포인트는 쓰지 않는다
    shutil.rmtree(DATA)


def crop_pred(model, img, box):
    cr, (x0, y0, s) = W.crop_img(img, box, E["size"], E["mode"])
    sz = E["size"]
    r = model.predict(cr, imgsz=E["imgsz"], conf=0.1, verbose=False)[0]
    if r.boxes is None or not len(r.boxes):
        return None
    tb = [(box[0] - x0) * sz / s, (box[1] - y0) * sz / s, (box[2] - x0) * sz / s, (box[3] - y0) * sz / s]
    j = int(np.argmax([W.iou(q, tb) for q in r.boxes.xyxy.cpu().numpy()]))
    kx, kc = r.keypoints.xy.cpu().numpy()[j], r.keypoints.conf.cpu().numpy()[j]
    return [np.array([x0 + q[0] * s / sz, y0 + q[1] * s / sz]) for q in kx], float(kc[0])


def val_errors(models):
    """검증셋: k0_v2 박스 → 크롭 → 모델별 (e0, e1, c0)."""
    from ultralytics import YOLO
    rows = C.load_rows("val")
    det = YOLO(str(DET))
    n = len(rows)
    out = {k: dict(e0=np.full(n, np.inf), e1=np.full(n, np.inf), c0=np.zeros(n)) for k in models}
    found = np.zeros(n, bool)
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["image_path"]].append(i)
    for ip, ii in by.items():
        img = cv2.imread(str(ROOT / ip))
        lab = cv2.imread(str(label_dir("val") / Path(ip).name), cv2.IMREAD_UNCHANGED)
        b, s, _, _ = W.dets_full(det, img, 1024)
        m = W.match(lab, b, s)
        for i in ii:
            p = m.get(int(rows[i]["instance_id"]))
            if p is None:
                continue
            found[i] = True
            r, nrm = rows[i], float(np.sqrt(float(rows[i]["mask_area"])))
            for k, mdl in models.items():
                q = crop_pred(mdl, img, tuple(float(v) for v in b[p]))
                if q is None:
                    continue
                out[k]["c0"][i] = q[1]
                if int(r["k0_v"]) > 0:
                    out[k]["e0"][i] = np.hypot(*(q[0][0] - [float(r["k0_x"]), float(r["k0_y"])])) / nrm
                if int(r["k1_v"]) > 0:
                    out[k]["e1"][i] = np.hypot(*(q[0][1] - [float(r["k1_x"]), float(r["k1_y"])])) / nrm
    return rows, out, found


def vstats(d, V, K1, idx):
    """w13_report.stats 와 같은 정의 (안 보임 = v0, 보류율은 v1·v2 중 임계값 미만 비율)."""
    v2, v12, h, k1 = idx[V[idx] == 2], idx[V[idx] > 0], idx[V[idx] == 0], idx[K1[idx] > 0]
    hs = np.sort(d["c0"][h])
    t = np.nextafter(hs[int(np.ceil(0.95 * len(hs))) - 1], 2)
    e2 = d["e0"][v2]
    return dict(median=float(np.median(e2)), pck10=float((e2 <= .1).mean()), pck20=float((e2 <= .2).mean()),
                k1_median=float(np.median(d["e1"][k1])), k1_pck10=float((d["e1"][k1] <= .1).mean()),
                auc=float(roc_auc_score(np.r_[np.ones(len(h)), np.zeros(len(v12))], -np.r_[d["c0"][h], d["c0"][v12]])),
                hold95=float((d["c0"][v12] < t).mean()), t95=float(t))


def boot_diff(fn, groups, n=2000):
    rng = np.random.default_rng(0)
    keys = sorted(groups)
    d = [fn(np.concatenate([groups[keys[j]] for j in rng.integers(len(keys), size=len(keys))])) for _ in range(n)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def evaluate():
    from ultralytics import YOLO
    import w13_external_c as X
    sys.stdout.reconfigure(encoding="utf-8")
    models = {"k0crop_v1": YOLO(str(CUR)), "candidate": YOLO(str(CAND))}
    R = dict(candidate=str(CAND.relative_to(ROOT)), current=str(CUR.relative_to(ROOT)), recipe="c384s01 (3-fold 과 같음), 학습셋 500개 전체, last.pt")

    rows, ve, found = val_errors(models)
    V = np.array([int(r["k0_v"]) for r in rows])
    K1 = np.array([int(r["k1_v"]) for r in rows])
    idx = np.arange(len(rows))
    gv = defaultdict(list)
    for i, r in enumerate(rows):
        gv[r["image_path"]].append(i)
    gv = {k: np.array(v) for k, v in gv.items()}
    R["val"] = dict(n=len(rows), n_visible=int((V == 2).sum()), n_hidden=int((V == 0).sum()), found=float(found.mean()),
                    models={k: vstats(d, V, K1, idx) for k, d in ve.items()})

    def med_diff(q):
        q2 = q[V[q] == 2]
        return float(np.median(ve["candidate"]["e0"][q2]) - np.median(ve["k0crop_v1"]["e0"][q2]))
    R["val"]["diff_median"] = dict(diff=med_diff(idx), ci=boot_diff(med_diff, gv))

    its = X.items()
    ext = {}
    for k, mdl in models.items():
        e0, e1 = np.full(len(its), np.inf), np.full(len(its), np.inf)
        for q, it in enumerate(its):
            p = X.predict(mdl, E, it)
            if p is not None:
                e0[q] = np.hypot(*(np.asarray(p[0]) - it["pp"])) / it["norm"]
                e1[q] = np.hypot(*(np.asarray(p[1]) - it["top"])) / it["norm"]
        ext[k] = (e0, e1)
    ge = defaultdict(list)
    for q, it in enumerate(its):
        ge[it["scene"]].append(q)
    ge = {k: np.array(v) for k, v in ge.items()}
    R["external"] = dict(n=len(its), n_scenes=len(ge), models={k: dict(pp_median=float(np.median(a)), pp_pck10=float((a <= .1).mean()), pp_pck20=float((a <= .2).mean()),
                                                                     top_median=float(np.median(b)), top_pck10=float((b <= .1).mean())) for k, (a, b) in ext.items()})

    def ext_diff(q):
        return float(np.median(ext["candidate"][0][q]) - np.median(ext["k0crop_v1"][0][q]))
    R["external"]["diff_median"] = dict(diff=ext_diff(np.arange(len(its))), ci=boot_diff(ext_diff, ge))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(R, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"train": train, "eval": evaluate}[sys.argv[1]]()
