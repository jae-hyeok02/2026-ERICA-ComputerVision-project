"""모듈 C 검증: YOLO11-pose vs 규칙 기준선(R0·R1) — 검증셋 전용.

  python eval/val_c.py                 # 학습 끝난 뒤: runs/pose/k0_v1/weights/best.pt 로 검증셋 평가
  python eval/val_c.py --rules-only    # 학습 전: 규칙 기준선만으로 summary.md 작성

평가 방식
- pose 예측 박스를 정답 딸기 박스(noflower 마스크로 계산, 사진 속 딸기 전부)와 IoU ≥ 0.5로 1:1 짝짓기
  (신뢰도 높은 예측부터 탐욕적으로). 완숙 라벨(status=labeled)이 있는 딸기만 평가.
- 오차 = 점 사이 거리 ÷ √(정답 마스크 면적). PCK@0.1/0.2 = 오차가 0.1/0.2 이하인 비율.
  K0는 visibility 2(보임) / 1(애매) / 1+2 로 나누고, K1은 찍은 것만.
- pose 오차는 짝지어진(검출된) 딸기로 계산하고 검출률을 따로 적는다. 규칙은 정답 마스크를 쓰므로 전부 평가되고,
  공정 비교를 위해 'pose가 찾은 딸기만'으로 다시 계산한 규칙 수치도 함께 적는다.
- '안 보임' 판정 임계값: 짝지어진 완숙 딸기에서 K0 신뢰도 < t 이면 '안 보임'. 안 보임(visibility 0) 클래스의
  F1이 최대인 t를 검증셋에서 골라 k0_vis_threshold.json 에 기록 (테스트 평가 때 그대로 씀).
- Ultralytics 내장 pose mAP는 참고용으로만 기록.
- 테스트셋은 이 단계에서 채점하지 않는다. --split test 는 --final-test 를 함께 줘야만 실행되며,
  그때는 임계값을 새로 고르지 않고 기록된 값을 그대로 쓴다.
"""
import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules import c_rule as C  # noqa: E402

CLEAN = ROOT / "dataset" / "StrawDI_Db1_noflower"
OUT = ROOT / "results" / "week12" / "c_train"
# k0_v1 은 project=runs/pose(상대경로)로 돌려서 Ultralytics가 runs_dir/pose/ 아래에 한 번 더 붙여 경로가 겹쳤다.
RUN = ROOT / "runs" / "pose" / "runs" / "pose" / "k0_v1"

TRAIN_ARGS = ("model=yolo11s-pose.pt data=data/k0_pose.yaml imgsz=1024 epochs=100 patience=30 batch=6 "
              "flipud=0 fliplr=0.5 hsv_h=0 hsv_s=0")
TRAIN_CMD_USED = f".venv\\Scripts\\yolo.exe pose train {TRAIN_ARGS} project=runs/pose name=k0_v1 device=0"
# 고친 명령: project 를 절대경로($PWD 기준)로 → runs/pose/<name> 에 그대로 저장. 새로 학습할 때마다 name 을 바꾼다.
TRAIN_CMD = (f".venv\\Scripts\\yolo.exe pose train {TRAIN_ARGS} "
             "project=\"$PWD\\runs\\pose\" name=k0_v2 exist_ok=False device=0")


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def gt_boxes(lab):
    out = {}
    for i in np.unique(lab):
        if i == 0:
            continue
        ys, xs = np.nonzero(lab == i)
        out[int(i)] = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
    return out


def run_pose(weights, rows, split, imgsz, conf):
    """딸기별 pose 예측: {row_index: (k0xy, k0conf, k1xy, k1conf, box_conf)}"""
    from ultralytics import YOLO
    model = YOLO(str(weights))
    by_img = {}
    for i, r in enumerate(rows):
        by_img.setdefault(r["image_path"], []).append(i)
    out = {}
    n_pred = 0
    for img_path, idxs in by_img.items():
        res = model.predict(str(ROOT / img_path), imgsz=imgsz, conf=conf, verbose=False)[0]
        lab = cv2.imread(str(CLEAN / split / "label" / Path(img_path).name), cv2.IMREAD_UNCHANGED)
        gts = gt_boxes(lab)
        if res.boxes is None or len(res.boxes) == 0:
            continue
        boxes = res.boxes.xyxy.cpu().numpy()
        bconf = res.boxes.conf.cpu().numpy()
        kxy = res.keypoints.xy.cpu().numpy()
        kconf = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones(kxy.shape[:2])
        n_pred += len(boxes)
        used = set()
        match = {}                                  # gt id -> pred index
        for p in np.argsort(-bconf):
            best, bid = 0.5, None
            for gid, gb in gts.items():
                if gid in used:
                    continue
                v = iou(boxes[p], gb)
                if v >= best:
                    best, bid = v, gid
            if bid is not None:
                used.add(bid)
                match[bid] = p
        for i in idxs:
            gid = int(rows[i]["instance_id"])
            if gid in match:
                p = match[gid]
                k1 = (kxy[p, 1], float(kconf[p, 1])) if kxy.shape[1] > 1 else (None, None)
                out[i] = (kxy[p, 0], float(kconf[p, 0]), k1[0], k1[1], float(bconf[p]), boxes[p])
    return out, n_pred


def pose_eval(rows, geos, pred, idx_subset=None):
    sel = range(len(rows)) if idx_subset is None else idx_subset
    res = {}
    for name, vs in (("k0_v2", {2}), ("k0_v1", {1}), ("k0_v12", {1, 2})):
        res[name] = C.stats([C.err(pred[i][0], float(rows[i]["k0_x"]), float(rows[i]["k0_y"]), geos[i]["norm"])
                             for i in sel if i in pred and int(rows[i]["k0_v"]) in vs])
    res["k1"] = C.stats([C.err(pred[i][2], float(rows[i]["k1_x"]), float(rows[i]["k1_y"]), geos[i]["norm"])
                         for i in sel if i in pred and pred[i][2] is not None and int(rows[i]["k1_v"]) > 0])
    return res


def pick_threshold(rows, pred):
    """K0 신뢰도 < t → '안 보임'. 안 보임 클래스 F1 최대 t."""
    items = [(pred[i][1], int(rows[i]["k0_v"]) == 0) for i in pred]
    best = None
    curve = []
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        tp = sum(1 for c, nv in items if c < t and nv)
        fp = sum(1 for c, nv in items if c < t and not nv)
        fn = sum(1 for c, nv in items if c >= t and nv)
        tn = len(items) - tp - fp - fn
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        row = {"t": float(t), "f1": f1, "precision": prec, "recall": rec,
               "accuracy": (tp + tn) / len(items) if items else 0.0, "tp": tp, "fp": fp, "fn": fn, "tn": tn}
        curve.append(row)
        if best is None or f1 > best["f1"]:
            best = row
    return best, curve, len(items)


def apply_threshold(rows, pred, t):
    items = [(pred[i][1], int(rows[i]["k0_v"]) == 0) for i in pred]
    tp = sum(1 for c, nv in items if c < t and nv)
    fp = sum(1 for c, nv in items if c < t and not nv)
    fn = sum(1 for c, nv in items if c >= t and nv)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"t": t, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "precision": prec, "recall": rec,
            "tp": tp, "fp": fp, "fn": fn, "tn": len(items) - tp - fp - fn}


def ultra_val(weights, split, imgsz, out):
    from ultralytics import YOLO
    m = YOLO(str(weights)).val(data=str(ROOT / "data" / "k0_pose.yaml"), split=split, imgsz=imgsz, batch=4,
                               plots=False, project=str(out), name=f"ultralytics_{split}", exist_ok=True,
                               verbose=False)
    return {"box_map50": float(m.box.map50), "box_map50_95": float(m.box.map),
            "pose_map50": float(m.pose.map50), "pose_map50_95": float(m.pose.map)}


def train_info(run=RUN):
    info = {}
    rc = Path(run) / "results.csv"
    if rc.exists():
        with open(rc, encoding="utf-8") as fp:
            rs = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(fp)]
        if "metrics/mAP50-95(P)" in rs[0]:
            def fit(r):   # Ultralytics pose fitness: 박스·pose 각각 0.1×mAP50 + 0.9×mAP50-95 의 합
                return sum(0.1 * float(r[f"metrics/mAP50({t})"]) + 0.9 * float(r[f"metrics/mAP50-95({t})"]) for t in "BP")
            bf = max(rs, key=fit)
            bp = max(rs, key=lambda r: float(r["metrics/mAP50-95(P)"]))
            info = {"epochs_run": len(rs), "best_pt_epoch": int(float(bf["epoch"])),
                    "best_pt_pose_map50_95": float(bf["metrics/mAP50-95(P)"]),
                    "best_pt_box_map50_95": float(bf["metrics/mAP50-95(B)"]),
                    "pose_best_epoch": int(float(bp["epoch"])), "pose_best_map50_95": float(bp["metrics/mAP50-95(P)"])}
    return info


def read_args(run):
    p = Path(run) / "args.yaml"
    if not p.exists():
        return {}
    out = {}   # args.yaml 은 'key: value' 한 줄씩이라 간단히 읽는다
    for line in p.read_text(encoding="utf-8").splitlines():
        if ":" in line and not line.startswith(" "):
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def write_summary(out, params, rule_res, pose=None):
    L = ["# 모듈 C 절단점 추정 — 규칙 기준선과 YOLO11-pose (검증셋)", "",
         f"- 작성일: {date.today().isoformat()}",
         "- 데이터: `data/k0_pose.yaml` (StrawDI_Db1_noflower 마스크 + `labels/k0_labels.csv`). "
         "K0 = 꽃받침 바로 위 과경(절단점), K1 = 꽃받침 중심",
         "- **테스트셋은 채점하지 않았다.** 모든 수치는 검증셋(완숙 48개: K0 보임 22 · 애매 3 · 안 보임 23, K1 29개) 기준이라 "
         "표본이 작다. 1~2개 차이로 몇 %p씩 움직인다.",
         "- 오차 = 점 사이 거리 ÷ √(정답 마스크 면적) — 딸기 크기로 나눠 가까운·먼 딸기를 공평하게 비교. "
         "PCK@0.1 = 오차가 0.1 이하인 비율 (지름 약 110px 딸기라면 약 10px 이내)", "",
         "## 규칙 기준선", "",
         f"- **R0**: 박스 위쪽 가운데 = K1, K0 = K1에서 위로 **β = {params['beta']}** × 박스 높이",
         f"- **R1**: 마스크 긴 축(PCA) 양 끝 중 주변 초록(꽃받침) 픽셀이 많은 쪽 = 꼭지(K1), "
         f"K0 = 축 방향 바깥으로 **α = {params['alpha']}** × 과실 길이. "
         f"초록 수가 비슷해 위쪽 끝을 고른 비율 {100 * params['r1_tie_ratio_train']:.0f}% (학습셋)",
         f"- α·β는 학습셋 K0 보임(2) {params['fit_n_k0_v2']}개로 정규화 오차 중앙값 최소 그리드 서치 "
         f"(학습 중앙값 R0 {params['train_median_err_r0']:.3f}, R1 {params['train_median_err_r1']:.3f}). "
         "검증셋은 맞추는 데 쓰지 않았다.", "",
         "## 검증셋 결과", ""]
    L += C.TABLE_HEAD + C.table_rows("R0 규칙", rule_res["R0"]) + C.table_rows("R1 규칙", rule_res["R1"])
    if pose:
        L += C.table_rows("YOLO11-pose", pose["metrics"])
        L += ["", f"- pose 검출률: 완숙 {pose['n_rows']}개 중 {pose['n_matched']}개를 박스 IoU ≥ 0.5로 찾음 "
              f"({100 * pose['n_matched'] / pose['n_rows']:.1f}%). pose 오차는 찾은 딸기로만 계산.",
              "", "### 공정 비교: pose가 찾은 딸기만으로 계산한 규칙", ""]
        L += C.TABLE_HEAD + C.table_rows("R0 (같은 딸기)", pose["rules_on_matched"]["R0"]) + \
            C.table_rows("R1 (같은 딸기)", pose["rules_on_matched"]["R1"])
        th = pose["threshold"]
        L += ["", "### '안 보임' 판정 임계값 (테스트 평가 때 그대로 사용)", "",
              f"- K0 신뢰도 < **{th['t']:.2f}** 이면 '과경 안 보임'으로 판정 (`k0_vis_threshold.json`)",
              f"- 검증셋 {pose['threshold_n']}개에서 안 보임 F1 {th['f1']:.3f} (정밀도 {th['precision']:.3f}, "
              f"재현율 {th['recall']:.3f}, 정확도 {th['accuracy']:.3f}; TP {th['tp']} · FP {th['fp']} · FN {th['fn']} · TN {th['tn']})",
              "- 규칙(R0·R1)은 항상 점을 내므로 '안 보임'을 판정하지 못한다.", "",
              "### Ultralytics 내장 지표 (참고용)", "",
              "| Box mAP50 | Box mAP50-95 | Pose mAP50 | Pose mAP50-95 |", "|---:|---:|---:|---:|",
              f"| {pose['ultra']['box_map50']:.3f} | {pose['ultra']['box_map50_95']:.3f} | "
              f"{pose['ultra']['pose_map50']:.3f} | {pose['ultra']['pose_map50_95']:.3f} |", "",
              "- 내장 pose mAP는 점이 없는(완숙 아님·안 보임) 딸기도 섞여 있고 OKS 시그마가 사람 관절용 기본값이라, "
              "절단점 정확도 판단에는 위의 정규화 오차·PCK를 쓴다."]
        ti = pose.get("train", {})
        L += ["", "## YOLO11-pose 학습 기록", ""]
        if ti:
            L += [f"- {ti['epochs_run']} epoch 실행. 가중치: `{pose['weights_rel']}`",
                  f"- best.pt = {ti['best_pt_epoch']}번째 epoch (Ultralytics 기준: 박스+pose 합산 점수 최고. "
                  f"검증 box mAP50-95 {ti['best_pt_box_map50_95']:.3f}, pose mAP50-95 {ti['best_pt_pose_map50_95']:.3f})",
                  f"- pose mAP50-95만 보면 최고는 {ti['pose_best_epoch']}번째 ({ti['pose_best_map50_95']:.3f})"]
        ar = pose.get("args", {})
        if ar:
            keys = ["model", "imgsz", "epochs", "patience", "batch", "pose", "flipud", "fliplr", "hsv_h", "hsv_s"]
            L += ["- 설정 (args.yaml): " + ", ".join(f"{k} {ar[k]}" for k in keys if k in ar)]
    else:
        L += ["", "## YOLO11-pose 학습 (대기 중)", "",
              "아래 명령으로 학습한 뒤 `python eval/val_c.py` 를 실행하면 이 표에 pose 결과가 추가된다.", "",
              "```powershell", TRAIN_CMD, "```", "",
              "- 시작 가중치 yolo11s-pose.pt, imgsz 1024, epochs 100, patience 30, batch 6 (메모리 부족 시 batch=4)",
              "- flipud 0, fliplr 0.5 (flip_idx [0,1]), hsv_h 0, hsv_s 0 (꽃받침·과경 색 보존)"]
    L += ["", "## 참고 · 한계", "",
          "- 학습셋 K0 점은 262개(보임 221 + 애매 41)로 적고, 과경 안 보임이 약 47%다.",
          "- 규칙은 정답 마스크를 입력으로 쓰므로 검출 실패가 없다. pose는 스스로 딸기를 찾아야 한다.",
          "- 검증셋이 작아(K0 보임 22개) 방법 간 작은 차이는 우연일 수 있다.", ""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(RUN), help="학습 결과 폴더 (weights/best.pt, results.csv)")
    ap.add_argument("--weights", help="기본: <run>/weights/best.pt")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final-test", action="store_true", help="최종 테스트 1회 채점일 때만")
    ap.add_argument("--rules-only", action="store_true")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25, help="pose 예측 박스 신뢰도 하한")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--rule-params", default=str(OUT / "rule_params.json"))
    a = ap.parse_args()
    out = Path(a.out).resolve()   # 상대경로면 Ultralytics가 runs/pose 아래에 또 붙이므로 절대경로로
    out.mkdir(parents=True, exist_ok=True)
    if a.split == "test" and not a.final_test:
        raise SystemExit("테스트셋은 이 단계에서 채점하지 않습니다 (--final-test 없이 거부).")
    if a.split == "test":
        raise SystemExit("최종 테스트 채점 절차는 아직 확정 전입니다. 모델·임계값 확정 후 따로 실행하세요.")

    params = json.loads(Path(a.rule_params).read_text(encoding="utf-8"))
    rows = C.load_rows("val")
    geos = C.geometries(rows)
    rule_res = {"R0": C.evaluate(rows, geos, "r0", params["beta"]), "R1": C.evaluate(rows, geos, "r1", params["alpha"])}
    if a.rules_only:
        write_summary(out, params, rule_res)
        print(f"-> {out / 'summary.md'} (규칙만)")
        return

    w = Path(a.weights) if a.weights else Path(a.run) / "weights" / "best.pt"
    if not w.exists():
        raise SystemExit(f"가중치가 없습니다: {w}")
    pred, n_pred = run_pose(w, rows, "val", a.imgsz, a.conf)
    matched = sorted(pred)
    best, curve, n_th = pick_threshold(rows, pred)
    pose = {"metrics": pose_eval(rows, geos, pred), "n_rows": len(rows), "n_matched": len(matched),
            "rules_on_matched": {"R0": C.evaluate([rows[i] for i in matched], [geos[i] for i in matched], "r0", params["beta"]),
                                 "R1": C.evaluate([rows[i] for i in matched], [geos[i] for i in matched], "r1", params["alpha"])},
            "threshold": best, "threshold_n": n_th, "ultra": ultra_val(w, "val", a.imgsz, out), "train": train_info(a.run), "args": read_args(a.run), "run": Path(a.run).name,
            "weights": str(w), "conf": a.conf,
            "weights_rel": w.resolve().relative_to(ROOT).as_posix() if ROOT in w.resolve().parents else str(w)}
    (out / "k0_vis_threshold.json").write_text(json.dumps(
        {"k0_conf_threshold": best["t"], "rule": "K0 신뢰도 < t 이면 '과경 안 보임'", "chosen_on": "val",
         "criterion": "안 보임 클래스 F1 최대", "val": best, "weights": str(w)}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    with open(out / "k0_vis_threshold_curve.csv", "w", newline="", encoding="utf-8") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(curve[0].keys()))
        wr.writeheader()
        wr.writerows(curve)
    with open(out / "val_c_per_instance.csv", "w", newline="", encoding="utf-8") as fp:
        wr = csv.writer(fp)
        wr.writerow(["image_path", "instance_id", "k0_v", "k1_v", "matched", "box_conf", "k0_conf",
                     "pose_k0_err", "pose_k1_err", "r0_k0_err", "r1_k0_err", "r0_k1_err", "r1_k1_err"])
        for i, (r, g) in enumerate(zip(rows, geos)):
            p = pred.get(i)
            k0v, k1v = int(r["k0_v"]), int(r["k1_v"])
            gx, gy, hx, hy = (float(r[k]) for k in ("k0_x", "k0_y", "k1_x", "k1_y"))

            def e(pt, x, y, ok):
                return f"{C.err(pt, x, y, g['norm']):.4f}" if ok and pt is not None else ""
            r0 = C.predict(g["r0"], params["beta"])
            r1 = C.predict(g["r1"], params["alpha"])
            wr.writerow([r["image_path"], r["instance_id"], k0v, k1v, int(p is not None),
                         f"{p[4]:.3f}" if p else "", f"{p[1]:.3f}" if p else "",
                         e(p[0] if p else None, gx, gy, k0v > 0), e(p[2] if p else None, hx, hy, k1v > 0),
                         e(r0[0], gx, gy, k0v > 0), e(r1[0], gx, gy, k0v > 0),
                         e(r0[1], hx, hy, k1v > 0), e(r1[1], hx, hy, k1v > 0)])
    (out / "val_c_metrics.json").write_text(json.dumps({"rules": rule_res, "pose": pose}, ensure_ascii=False,
                                                       indent=2, default=float), encoding="utf-8")
    write_summary(out, params, rule_res, pose)
    print((out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
