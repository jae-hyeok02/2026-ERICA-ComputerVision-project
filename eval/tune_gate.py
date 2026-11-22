"""딸기 신뢰도 기준(CONF_MIN) 정하기 — 모듈 A 가중치가 생기면 검증셋에서 한 번 돌린다.

  python eval/tune_gate.py --weights runs/segment/<name>/weights/best.pt
  -> results/week12/gate/conf_threshold.json, conf_curve.csv, summary.md

- 정답: 원본 StrawDI_Db1 검증셋 라벨 (분할 평가이므로 꽃 정리본은 쓰지 않음)
- 예측과 정답은 마스크 IoU >= 0.5, 신뢰도 높은 예측부터 1:1로 짝지음
- 임계값 후보 0.05~0.95 (0.01 간격)마다 정밀도·재현율·F1, 그리고 '완숙 재현율'(정답 마스크에 B 규칙을 돌려 완숙인 딸기 중 찾은 비율)
- 선택 기준(미리 정함): 완숙 재현율이 최댓값과 같은(완숙을 하나도 더 놓치지 않는) 임계값 중 F1 최대. 같으면 낮은 값
  (로봇이 딸 건 완숙이라 완숙을 놓치지 않는 범위에서 헛검출을 줄인다)
- 테스트셋은 이 스크립트에서 쓰지 않는다
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules import b_ripeness as B  # noqa: E402
from modules import gate as G  # noqa: E402

DATA = ROOT / "dataset" / "StrawDI_Db1"
OUT = ROOT / "results" / "week12" / "gate"
THRS = np.round(np.arange(0.05, 0.9501, 0.01), 2)


def iou_matrix(pm, gm):
    if not len(pm) or not len(gm):
        return np.zeros((len(pm), len(gm)))
    P = np.stack([p.reshape(-1) for p in pm]).astype(np.float32)
    Gt = np.stack([g.reshape(-1) for g in gm]).astype(np.float32)
    inter = P @ Gt.T
    union = P.sum(1)[:, None] + Gt.sum(1)[None, :] - inter
    return inter / np.maximum(union, 1)


def match(confs, iou, thr_iou=0.5):
    """신뢰도 내림차순 greedy. 반환: 예측별 매칭된 정답 index(-1 = 헛검출)."""
    order = np.argsort(-np.asarray(confs))
    used, out = set(), np.full(len(confs), -1)
    for i in order:
        if iou.shape[1] == 0:
            break
        cand = [(iou[i, j], j) for j in range(iou.shape[1]) if j not in used and iou[i, j] >= thr_iou]
        if cand:
            j = max(cand)[1]
            used.add(j)
            out[i] = j
    return out


def curve(records, n_gt, n_gt_ripe):
    """records: (conf, matched_gt_id or None, gt_is_ripe)."""
    rows = []
    for t in THRS:
        kept = [r for r in records if r[0] >= t]
        tp = sum(r[1] is not None for r in kept)
        fp = len(kept) - tp
        ripe_tp = sum(r[1] is not None and r[2] for r in kept)
        p = tp / max(tp + fp, 1)
        rc = tp / max(n_gt, 1)
        f1 = 2 * p * rc / max(p + rc, 1e-9)
        rows.append(dict(thr=float(t), tp=tp, fp=fp, fn=n_gt - tp, precision=p, recall=rc, f1=f1,
                         ripe_tp=ripe_tp, ripe_n=n_gt_ripe, ripe_recall=ripe_tp / max(n_gt_ripe, 1)))
    return rows


def choose(rows):
    best_ripe = max(r["ripe_tp"] for r in rows)
    ok = [r for r in rows if r["ripe_tp"] == best_ripe]
    return sorted(ok, key=lambda r: (-round(r["f1"], 6), r["thr"]))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=1024)
    a = ap.parse_args()
    if a.split == "test":
        sys.exit("테스트셋으로 기준을 정하지 않는다.")
    from ultralytics import YOLO
    model = YOLO(a.weights)
    names = sorted((DATA / a.split / "img").iterdir(), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
    records, n_gt, n_ripe, shape_log = [], 0, 0, []
    for p in names:
        img = cv2.imread(str(p))
        lab = cv2.imread(str(DATA / a.split / "label" / p.name), cv2.IMREAD_UNCHANGED)
        gms = [lab == i for i in np.unique(lab) if i != 0]
        gripe = [B.judge(img, g).stage == "ripe" for g in gms]
        n_gt += len(gms)
        n_ripe += sum(gripe)
        res = model.predict(img, imgsz=a.imgsz, conf=min(THRS), retina_masks=True, verbose=False)[0]
        if res.masks is None:
            continue
        pms = [m.astype(bool) for m in res.masks.data.cpu().numpy()]
        confs = res.boxes.conf.cpu().numpy().tolist()
        mt = match(confs, iou_matrix(pms, gms))
        for k, (c, j) in enumerate(zip(confs, mt)):
            records.append((c, None if j < 0 else int(j), bool(j >= 0 and gripe[j])))
            g = G.check(pms[k], c, conf_min=0.0)
            shape_log.append(dict(image=p.name, conf=round(c, 4), tp=int(j >= 0), gt_ripe=int(j >= 0 and gripe[j]),
                                  gate=g.decision, reason=g.reason))
    rows = curve(records, n_gt, n_ripe)
    best = choose(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "conf_curve.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "gate_per_pred.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(shape_log[0].keys()))
        w.writeheader()
        w.writerows(shape_log)
    kept = [s for s in shape_log if s["conf"] >= best["thr"]]
    rej = lambda tp: sum(s["gate"] == "reject" and s["tp"] == tp for s in kept)  # noqa: E731
    out = dict(conf_min=best["thr"], weights=a.weights, split=a.split, rule="완숙 재현율 최대 유지 + F1 최대",
               at_threshold=best, shape_reject_after_conf=dict(fp_removed=rej(0), tp_removed=rej(1),
                                            ripe_tp_removed=sum(s["gate"] == "reject" and s["gt_ripe"] for s in kept)))
    (OUT / "conf_threshold.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
