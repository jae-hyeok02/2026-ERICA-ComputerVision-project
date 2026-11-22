"""2단계(크롭) 실험 평가 — 검증셋 + 학습셋 5-fold 교차검증. 테스트셋은 쓰지 않는다.

  python eval/val_c_stage2.py

파이프라인 (실제 사용과 같게): 전체 사진 pose(k0_v2)로 딸기를 찾고 → 그 검출 박스로 크롭 →
  (a) 보임/안 보임 분류기(k0vis_v1, last.pt)  (b) 크롭 pose(k0crop_v1, best.pt)
'안 보임' 점수 비교 (모두 '보임 점수'가 임계값 미만이면 안 보임):
  A v2 K0 신뢰도(기존)   B 분류기 P(보임)   C 크롭 pose K0 신뢰도   D (A+B)/2   E (B+C)/2
지표: AUC(임계값 무관), 검증셋 최적 임계값의 안 보임 F1·정밀도·재현율, 임계값 0.5 고정 F1,
      안 보임 재현율 ≥ 0.95를 지키는 임계값에서의 정밀도.
분류기 교차검증: 학습셋 5-fold(사진 단위) 바깥 fold 예측(OOF, 정답 박스 크롭)으로 AUC·F1 — 표본 500개라 검증셋(46개)보다 안정적.
선택 규칙(결과 보기 전에 정함): 보임 판정은 검증셋 최적 임계값 F1이 가장 높은 방법(동률이면 AUC),
  점 위치는 검증셋 K0 보임 오차 중앙값이 낮은 모델.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "tools"))
from modules import c_rule as C  # noqa: E402
from val_c import run_pose, iou  # noqa: E402
from make_k0_crops import crop_square, to_crop, to_orig, CROP_SIZE  # noqa: E402

OUT = ROOT / "results" / "week12" / "c_train" / "stage2"
DET = ROOT / "runs" / "pose" / "k0_v2" / "weights" / "best.pt"
CLS = ROOT / "runs" / "classify" / "k0vis_v1" / "weights" / "last.pt"
CROP_POSE = ROOT / "runs" / "pose" / "k0crop_v1" / "weights" / "best.pt"
CV = [ROOT / "runs" / "classify" / f"k0vis_cv{k}" / "weights" / "last.pt" for k in range(5)]
CROPS = ROOT / "dataset" / "k0_crops"


def p_visible(model, img):
    r = model.predict(img, imgsz=320, verbose=False)[0]
    names = r.names
    vi = next(k for k, v in names.items() if v == "visible")
    return float(r.probs.data[vi])


def vis_metrics(score_vis, hidden):
    """score_vis 가 t 미만이면 '안 보임'. 안 보임 클래스 기준."""
    s, h = np.asarray(score_vis, float), np.asarray(hidden, bool)

    def at(t):
        pred = s < t
        tp, fp, fn = int((pred & h).sum()), int((pred & ~h).sum()), int((~pred & h).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return {"t": float(t), "f1": 2 * p * r / (p + r) if p + r else 0.0, "precision": p, "recall": r,
                "tp": tp, "fp": fp, "fn": fn, "tn": int(len(s) - tp - fp - fn)}
    grid = [at(t) for t in np.round(np.arange(0.01, 1.0, 0.01), 2)]
    best = max(grid, key=lambda g: g["f1"])
    safe = [g for g in grid if g["recall"] >= 0.95]
    safe_best = max(safe, key=lambda g: (g["precision"], -g["t"])) if safe else None
    return {"n": int(len(s)), "n_hidden": int(h.sum()), "auc": float(roc_auc_score(h, -s)) if 0 < h.sum() < len(h) else None,
            "best": best, "fixed05": at(0.5), "safe95": safe_best}


def cv_classifier():
    from ultralytics import YOLO
    sc, hid = [], []
    for k, w in enumerate(CV):
        if not w.exists():
            return None
        m = YOLO(str(w))
        for cls in ("visible", "hidden"):
            for f in sorted((CROPS / "cls_cv" / f"fold{k}" / "val" / cls).glob("*.png")):
                sc.append(p_visible(m, str(f)))
                hid.append(cls == "hidden")
    return vis_metrics(sc, hid)


def main():
    from ultralytics import YOLO
    OUT.mkdir(parents=True, exist_ok=True)
    params = json.loads((ROOT / "results" / "week12" / "c_train" / "rule_params.json").read_text(encoding="utf-8"))
    rows = C.load_rows("val")
    geos = C.geometries(rows)
    det, n_pred = run_pose(DET, rows, "val", 1024, 0.25)
    cls_m = YOLO(str(CLS))
    cp_m = YOLO(str(CROP_POSE)) if CROP_POSE.exists() else None

    per = {}
    cache = {}
    for i, d in det.items():
        r = rows[i]
        if r["image_path"] not in cache:
            cache.clear()
            cache[r["image_path"]] = cv2.imread(str(ROOT / r["image_path"]))
        img = cache[r["image_path"]]
        box = tuple(float(v) for v in d[5])
        crop, geo = crop_square(img, box)
        rec = {"A": d[1], "B": p_visible(cls_m, crop), "v2_k0": d[0], "v2_k1": d[2]}
        if cp_m is not None:
            res = cp_m.predict(crop, imgsz=CROP_SIZE, conf=0.1, verbose=False)[0]
            tb = [*to_crop(box[:2], geo), *to_crop(box[2:], geo)]
            if res.boxes is not None and len(res.boxes):
                bx = res.boxes.xyxy.cpu().numpy()
                j = int(np.argmax([iou(b, tb) for b in bx]))
                kxy = res.keypoints.xy.cpu().numpy()[j]
                kc = res.keypoints.conf.cpu().numpy()[j]
                rec.update({"C": float(kc[0]), "cp_k0": np.array(to_orig(kxy[0], geo)),
                            "cp_k1": np.array(to_orig(kxy[1], geo)), "cp_iou": float(iou(bx[j], tb))})
            else:
                rec.update({"C": 0.0, "cp_k0": None, "cp_k1": None, "cp_iou": 0.0})
        per[i] = rec

    idx = sorted(per)
    hidden = [int(rows[i]["k0_v"]) == 0 for i in idx]
    scores = {"A v2 K0 신뢰도 (기존)": [per[i]["A"] for i in idx], "B 분류기 P(보임)": [per[i]["B"] for i in idx],
              "D (A+B)/2": [(per[i]["A"] + per[i]["B"]) / 2 for i in idx]}
    if cp_m is not None:
        scores["C 크롭 pose K0 신뢰도"] = [per[i]["C"] for i in idx]
        scores["E (B+C)/2"] = [(per[i]["B"] + per[i]["C"]) / 2 for i in idx]
    vis = {k: vis_metrics(v, hidden) for k, v in scores.items()}
    cv = cv_classifier()

    def pt_eval(key0, key1):
        res = {}
        for name, vs in (("k0_v2", {2}), ("k0_v1", {1}), ("k0_v12", {1, 2})):
            res[name] = C.stats([C.err(per[i][key0], float(rows[i]["k0_x"]), float(rows[i]["k0_y"]), geos[i]["norm"])
                                 for i in idx if per[i].get(key0) is not None and int(rows[i]["k0_v"]) in vs])
        res["k1"] = C.stats([C.err(per[i][key1], float(rows[i]["k1_x"]), float(rows[i]["k1_y"]), geos[i]["norm"])
                             for i in idx if per[i].get(key1) is not None and int(rows[i]["k1_v"]) > 0])
        return res
    pts = {"pose k0_v2 (전체 사진)": pt_eval("v2_k0", "v2_k1")}
    if cp_m is not None:
        pts["크롭 pose k0crop_v1"] = pt_eval("cp_k0", "cp_k1")
    rules = {"R0 규칙": C.evaluate(rows, geos, "r0", params["beta"]), "R1 규칙": C.evaluate(rows, geos, "r1", params["alpha"])}

    best_vis = max(vis, key=lambda k: (vis[k]["best"]["f1"], vis[k]["auc"] or 0))
    best_pt = min(pts, key=lambda k: pts[k]["k0_v2"]["median"])
    metrics = {"n_rows": len(rows), "n_matched": len(idx), "visibility": vis, "cv_classifier": cv, "points": pts,
               "rules": rules, "selected_visibility": best_vis, "selected_points": best_pt}
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    with open(OUT / "per_instance.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["image_path", "instance_id", "k0_v", "A_v2_conf", "B_cls_pvis", "C_croppose_conf", "cp_iou",
                    "v2_k0_err", "cp_k0_err"])
        for i in idx:
            r, p, g = rows[i], per[i], geos[i]
            ok = int(r["k0_v"]) > 0
            e = lambda k: f"{C.err(p[k], float(r['k0_x']), float(r['k0_y']), g['norm']):.4f}" if ok and p.get(k) is not None else ""
            w.writerow([r["image_path"], r["instance_id"], r["k0_v"], f"{p['A']:.3f}", f"{p['B']:.3f}",
                        f"{p.get('C', 0):.3f}", f"{p.get('cp_iou', 0):.3f}", e("v2_k0"), e("cp_k0")])
    print(json.dumps({k: {"auc": v["auc"], "best": v["best"], "f05": v["fixed05"]["f1"]} for k, v in vis.items()},
                     ensure_ascii=False, indent=1, default=float))
    print("CV", json.dumps(cv, ensure_ascii=False, default=float) if cv else None)
    for k, v in pts.items():
        print(k, {kk: (vv["median"], vv["pck10"], vv["pck20"]) for kk, vv in v.items()})
    print("선택:", best_vis, "/", best_pt)


if __name__ == "__main__":
    main()
