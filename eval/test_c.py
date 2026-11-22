"""모듈 C(절단점) 테스트셋 최종 1회 채점 — 최종 구성과 비교 방법을 모두 고정한 뒤 한 번만 돌린다.

  python eval/test_c.py --final-test      # -> results/week12/c_test/ (metrics.json 이 있으면 거부)

정답: labels/k0_labels.csv 테스트 완숙 209개 (보임 99 · 애매 14 · 안 보임 96), 마스크는 dataset/StrawDI_Db1_noflower
비교 방법 (모두 학습·검증셋에서 이미 정한 값 그대로)
  - R0 규칙 (β, results/week12/c_train/rule_params.json) / R1 규칙 (α)
  - pose k0_v2 (전체 사진 1024px). '안 보임' = K0 신뢰도 < 0.76 (results/week12/c_train/k0_v2/k0_vis_threshold.json)
  - **최종 2단계 ★**: k0_v2 박스 → 위쪽 정사각형 크롭 384px → k0crop_v1. '안 보임' = 크롭 pose K0 신뢰도 < 0.92
    (results/week12/c_train/final_model.json). 크롭·점 고르는 방법은 eval/val_c_stage2.py 와 같다 (modules/e_harvest.crop_pose_predict)
지표 (eval/val_c.py, val_c_stage2.py 와 같음)
  - 오차 = 점 사이 거리 ÷ √(정답 마스크 면적), PCK@0.1/0.2. K0 보임(2)/애매(1)/보임+애매, K1(찍은 것)
  - '안 보임' 판정: 안 보임 클래스 F1·정밀도·재현율 (고정 임계값), AUC
  - pose 는 전체 사진 pose 가 박스 IoU ≥ 0.5 로 찾은 딸기만 평가하고 검출률을 따로 적는다.
    규칙은 정답 마스크를 쓰므로 전부 평가되고, 공정 비교용으로 '찾은 딸기만' 수치도 적는다
  - 그림: 크롭 pose 성공·실패 예시 (success_failure.png)
"""
import argparse
import csv
import datetime as dt
import json
import subprocess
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
from modules import e_harvest as E  # noqa: E402
from val_c import run_pose  # noqa: E402
from make_k0_crops import crop_square, to_crop  # noqa: E402

CT = ROOT / "results" / "week12" / "c_train"
OUT = ROOT / "results" / "week12" / "c_test"
DET = ROOT / "runs" / "pose" / "k0_v2" / "weights" / "best.pt"


def load_test_rows():
    """modules/c_rule.load_rows 와 같은 방식 (그 함수는 실수로 테스트를 읽지 않도록 막혀 있다)."""
    with open(ROOT / "labels" / "k0_labels.csv", encoding="utf-8") as fp:
        labs = {(r["split"], r["image_path"], r["instance_id"]): r for r in csv.DictReader(fp)}
    with open(ROOT / "labels" / "k0_targets.csv", encoding="utf-8") as fp:
        tg = [t for t in csv.DictReader(fp) if t["split"] == "test"]
    rows = []
    for t in tg:
        r = labs.get((t["split"], t["image_path"], t["instance_id"]))
        if r and r["status"] == "labeled":
            rows.append({**t, **{k: r[k] for k in ("k0_x", "k0_y", "k0_v", "k1_x", "k1_y", "k1_v")}})
    return rows


def vis_metrics(scores, hidden, t):
    s, h = np.asarray(scores, float), np.asarray(hidden, bool)
    pred = s < t
    tp, fp, fn = int((pred & h).sum()), int((pred & ~h).sum()), int((~pred & h).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(n=int(len(s)), n_hidden=int(h.sum()), t=t, f1=2 * p * r / (p + r) if p + r else 0.0,
                precision=p, recall=r, tp=tp, fp=fp, fn=fn, tn=int(len(s) - tp - fp - fn),
                auc=float(roc_auc_score(h, -s)) if 0 < h.sum() < len(h) else None)


def pt_eval(rows, geos, per, idx, k0key, k1key):
    res = {}
    for name, vs in (("k0_v2", {2}), ("k0_v1", {1}), ("k0_v12", {1, 2})):
        res[name] = C.stats([C.err(per[i][k0key], float(rows[i]["k0_x"]), float(rows[i]["k0_y"]), geos[i]["norm"])
                             for i in idx if per[i].get(k0key) is not None and int(rows[i]["k0_v"]) in vs])
    res["k1"] = C.stats([C.err(per[i][k1key], float(rows[i]["k1_x"]), float(rows[i]["k1_y"]), geos[i]["norm"])
                         for i in idx if per[i].get(k1key) is not None and int(rows[i]["k1_v"]) > 0])
    return res


def tile(img, box, gt, pred, text, size=220):
    crop, geo = crop_square(img, box, size)
    for pt, col in ((gt, (60, 200, 60)), (pred, (60, 60, 230))):
        if pt is not None:
            q = tuple(int(round(v)) for v in to_crop(pt, geo, size))
            cv2.circle(crop, q, 6, (255, 255, 255), 3)
            cv2.circle(crop, q, 6, col, -1)
    out = np.full((size + 34, size, 3), 255, np.uint8)
    out[:size] = crop
    for k, line in enumerate(text.split("\n")[:2]):
        cv2.putText(out, line, (4, size + 14 + 15 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-test", action="store_true")
    a = ap.parse_args()
    if not a.final_test:
        sys.exit("테스트셋 최종 1회 채점 스크립트입니다. 구성을 확정했으면 --final-test 를 붙여 실행하세요.")
    if (OUT / "metrics.json").exists():
        sys.exit(f"이미 채점했습니다: {OUT / 'metrics.json'} — 테스트셋은 다시 채점하지 않습니다.")
    from ultralytics import YOLO

    params = json.loads((CT / "rule_params.json").read_text(encoding="utf-8"))
    final = json.loads((CT / "final_model.json").read_text(encoding="utf-8"))
    v2_thr = json.loads((CT / "k0_v2" / "k0_vis_threshold.json").read_text(encoding="utf-8"))["k0_conf_threshold"]
    cp_thr = float(final["k0_conf_threshold"])
    rows = load_test_rows()
    geos = C.geometries(rows)
    det, n_pred = run_pose(DET, rows, "test", 1024, 0.25)
    cp = YOLO(str(ROOT / final["crop_pose_weights"]))

    per, imgs = {}, {}
    for i in sorted(det):
        r, d = rows[i], det[i]
        if r["image_path"] not in imgs:
            imgs.clear()
            imgs[r["image_path"]] = cv2.imread(str(ROOT / r["image_path"]))
        img = imgs[r["image_path"]]
        box = tuple(float(v) for v in d[5])
        p = E.crop_pose_predict(cp, img, box)
        per[i] = dict(v2_k0=d[0], v2_conf=d[1], v2_k1=d[2], box=box, cp_k0=p["k0"], cp_conf=p["k0_conf"],
                      cp_k1=p["k1"], cp_iou=p["crop_iou"])
    idx = sorted(per)
    hidden = [int(rows[i]["k0_v"]) == 0 for i in idx]
    matched = [rows[i] for i in idx]
    mg = [geos[i] for i in idx]
    res = {
        "n_labeled": len(rows), "n_matched": len(idx),
        "label_counts": {v: sum(int(r["k0_v"]) == v for r in rows) for v in (2, 1, 0)},
        "matched_counts": {v: sum(int(rows[i]["k0_v"]) == v for i in idx) for v in (2, 1, 0)},
        "points": {
            "R0 규칙": C.evaluate(rows, geos, "r0", params["beta"]),
            "R1 규칙": C.evaluate(rows, geos, "r1", params["alpha"]),
            "R0 규칙 (pose가 찾은 딸기만)": C.evaluate(matched, mg, "r0", params["beta"]),
            "R1 규칙 (pose가 찾은 딸기만)": C.evaluate(matched, mg, "r1", params["alpha"]),
            "pose k0_v2 (전체 사진)": pt_eval(rows, geos, per, idx, "v2_k0", "v2_k1"),
            "2단계 크롭 pose k0crop_v1 ★": pt_eval(rows, geos, per, idx, "cp_k0", "cp_k1"),
        },
        "visibility": {
            f"pose k0_v2 K0 신뢰도 < {v2_thr}": vis_metrics([per[i]["v2_conf"] for i in idx], hidden, v2_thr),
            f"2단계 크롭 pose K0 신뢰도 < {cp_thr} ★": vis_metrics([per[i]["cp_conf"] for i in idx], hidden, cp_thr),
        },
        "_설정": dict(beta=params["beta"], alpha=params["alpha"], v2_thr=v2_thr, cp_thr=cp_thr,
                     det=str(DET.relative_to(ROOT).as_posix()), crop_pose=final["crop_pose_weights"],
                     run_at=dt.datetime.now().isoformat(timespec="seconds"), git=git_head()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "per_instance.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["image_path", "instance_id", "k0_v", "k1_v", "matched", "v2_conf", "cp_conf", "cp_hidden_pred",
                    "v2_k0_err", "cp_k0_err", "cp_k1_err", "r0_k0_err", "r1_k0_err"])
        for i, (r, g) in enumerate(zip(rows, geos)):
            p = per.get(i)
            k0v, k1v = int(r["k0_v"]), int(r["k1_v"])
            gx, gy, hx, hy = (float(r[k]) for k in ("k0_x", "k0_y", "k1_x", "k1_y"))

            def e(pt, x, y, ok):
                return f"{C.err(pt, x, y, g['norm']):.4f}" if ok and pt is not None else ""
            w.writerow([r["image_path"], r["instance_id"], k0v, k1v, int(p is not None),
                        f"{p['v2_conf']:.3f}" if p else "", f"{p['cp_conf']:.3f}" if p else "",
                        int(p["cp_conf"] < cp_thr) if p else "",
                        e(p["v2_k0"] if p else None, gx, gy, k0v > 0), e(p["cp_k0"] if p else None, gx, gy, k0v > 0),
                        e(p["cp_k1"] if p else None, hx, hy, k1v > 0),
                        e(C.predict(g["r0"], params["beta"])[0], gx, gy, k0v > 0),
                        e(C.predict(g["r1"], params["alpha"])[0], gx, gy, k0v > 0)])
    (OUT / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    # ---- 성공·실패 예시 그림 (크롭 pose). 빨강 = 예측 K0, 초록 = 정답 K0
    def err_of(i):
        r = rows[i]
        return C.err(per[i]["cp_k0"], float(r["k0_x"]), float(r["k0_y"]), geos[i]["norm"])
    vis_ok = [i for i in idx if int(rows[i]["k0_v"]) == 2 and per[i]["cp_k0"] is not None and per[i]["cp_conf"] >= cp_thr]
    vis_ok.sort(key=err_of)
    groups = [
        ("good: visible stem, small error", vis_ok[:4], lambda i: f"err {err_of(i):.3f}\nconf {per[i]['cp_conf']:.2f}"),
        ("bad: visible stem, largest error", vis_ok[-4:][::-1], lambda i: f"err {err_of(i):.3f}\nconf {per[i]['cp_conf']:.2f}"),
        ("good: hidden stem -> HOLD", [i for i in idx if int(rows[i]["k0_v"]) == 0 and per[i]["cp_conf"] < cp_thr][:4],
         lambda i: f"hidden, held\nconf {per[i]['cp_conf']:.2f}"),
        ("bad: hidden stem but judged visible", [i for i in idx if int(rows[i]["k0_v"]) == 0 and per[i]["cp_conf"] >= cp_thr][:4],
         lambda i: f"hidden, NOT held\nconf {per[i]['cp_conf']:.2f}"),
        ("bad: visible stem but HOLD", [i for i in idx if int(rows[i]["k0_v"]) == 2 and per[i]["cp_conf"] < cp_thr][:4],
         lambda i: f"visible, held\nconf {per[i]['cp_conf']:.2f}"),
    ]
    lines = []
    for title, sel, cap in groups:
        tiles = []
        for i in sel:
            r = rows[i]
            img = cv2.imread(str(ROOT / r["image_path"]))
            gt = (float(r["k0_x"]), float(r["k0_y"])) if int(r["k0_v"]) > 0 else None
            tiles.append(tile(img, per[i]["box"], gt, per[i]["cp_k0"], f"{Path(r['image_path']).stem}#{r['orig_instance_id']} " + cap(i)))
        while len(tiles) < 4:
            tiles.append(np.full((254, 220, 3), 240, np.uint8))
        head = np.full((28, 4 * 220 + 3 * 6, 3), 255, np.uint8)
        cv2.putText(head, f"{title} ({len(sel)})", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        sep = np.full((254, 6, 3), 255, np.uint8)
        lines += [head, np.hstack([tiles[0], sep, tiles[1], sep, tiles[2], sep, tiles[3]])]
    cv2.imwrite(str(OUT / "success_failure.png"), np.vstack(lines))

    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
