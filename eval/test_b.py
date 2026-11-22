"""모듈 B(숙도) 테스트셋 최종 1회 채점 — 규칙을 확정한 뒤 한 번만 돌린다.

  python eval/test_b.py --final-test      # -> results/week12/b_test/

정답: labels/ripeness_test.csv (11주차 Claude 판정 1,073개를 원본 라벨 번호로 옮긴 것, tools/import_week11_ripeness.py).
      사람 판정이 아니다. 판단 불가(x) 6개는 채점에서 뺀다.

채점 내용 (결과 보기 전에 정함)
  (a) 정답 마스크(원본 StrawDI_Db1 test 라벨)에 규칙만 적용 — 규칙 자체의 오차
      - 12주차 최종 규칙 modules/b_ripeness.py (results/week12/b_train/b_rule_params.json)
      - 11주차 규칙 (같은 정답으로 다시 계산, 11주차 발표값 95.1% 재현 확인용 — 11주차는 v3 폴리곤 마스크라 약간 다를 수 있음)
  (b) 실제 사용 그대로: 모듈 A 예측(runs/segment/strawdi_y11s_restore) → A→B 거르기(modules/gate.py, 검증셋에서 정한
      신뢰도 기준 results/week12/gate/conf_threshold.json) → 12주차 규칙.
      정답 딸기마다 거르기를 통과한 예측 중 마스크 IoU ≥ 0.5 인 것과 1:1 로 짝짓는다(신뢰도 높은 예측부터).
      짝이 없으면 '놓침'으로 숙도별로 따로 센다.
  - B 가 '판단 불가'(어두운 갈색·너무 작음)를 낸 것은 따로 세고, 완숙 재현율 계산에서는 '완숙 아님'으로 본다
    (로봇은 판단 불가를 따지 않고 보류하므로).
  - 주 지표: 완숙 재현율(딸 딸기를 놓치지 않는가)과 완숙 정밀도(완숙이라 한 것 중 진짜 완숙 — 덜 익은 걸 따지 않는가).
    정확도는 미숙이 69%라 참고만.

같은 결과 폴더가 있으면 다시 돌리지 않는다 (테스트를 보고 규칙을 고치지 않기 위해).
"""
import argparse
import csv
import datetime as dt
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from modules import b_ripeness as B  # noqa: E402
from modules import gate as G  # noqa: E402
from tune_gate import iou_matrix, match  # noqa: E402

DATA = ROOT / "dataset" / "StrawDI_Db1"
GT_CSV = ROOT / "labels" / "ripeness_test.csv"
A_WEIGHTS = ROOT / "runs" / "segment" / "strawdi_y11s_restore" / "weights" / "best.pt"
OUT = ROOT / "results" / "week12" / "b_test"
CLASSES = ["unripe", "partial", "ripe"]
PRED_COLS = CLASSES + ["unknown"]
KO = {"unripe": "미숙", "partial": "부분숙", "ripe": "완숙", "unknown": "판단 불가"}


def week11_stage(img_bgr, mask):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[mask]
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    r = float((((h <= 22) | (h >= 160)) & (s >= 80) & (v >= 50)).mean())
    return ("unripe" if r < 0.30 else "partial" if r < 0.80 else "ripe"), r


def metrics(pairs):
    """pairs: (정답 stage, 예측 stage). 예측에 unknown 허용."""
    cm = np.zeros((3, 4), int)
    for y, p in pairs:
        cm[CLASSES.index(y), PRED_COLS.index(p)] += 1
    per = {}
    for c, name in enumerate(CLASSES):
        tp = cm[c, c]
        pr = tp / max(cm[:, c].sum(), 1)
        rc = tp / max(cm[c].sum(), 1)
        per[name] = dict(precision=round(float(pr), 4), recall=round(float(rc), 4),
                         f1=round(float(2 * pr * rc / max(pr + rc, 1e-9)), 4), n=int(cm[c].sum()),
                         predicted=int(cm[:, c].sum()))
    return dict(n=int(cm.sum()), accuracy=round(float(np.trace(cm[:, :3]) / max(cm.sum(), 1)), 4),
                macro_f1=round(float(np.mean([v["f1"] for v in per.values()])), 4),
                unknown=int(cm[:, 3].sum()),
                ripe_recall=per["ripe"]["recall"], ripe_precision=per["ripe"]["precision"],
                unripe_as_ripe=int(cm[0, 2]), ripe_as_unripe=int(cm[2, 0]),
                confusion=dict(rows="정답 미숙/부분숙/완숙", cols="예측 미숙/부분숙/완숙/판단 불가", matrix=cm.tolist()),
                per_class=per)


def rel(p):
    p = Path(p)
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-test", action="store_true", help="최종 1회 채점일 때만")
    ap.add_argument("--imgsz", type=int, default=1024)
    a = ap.parse_args()
    if not a.final_test:
        sys.exit("테스트셋 최종 1회 채점 스크립트입니다. 규칙을 확정했으면 --final-test 를 붙여 실행하세요.")
    if (OUT / "metrics.json").exists():
        sys.exit(f"이미 채점했습니다: {OUT / 'metrics.json'} — 테스트셋은 다시 채점하지 않습니다.")
    if not G.CONF_FILE.exists():
        sys.exit("신뢰도 기준이 없습니다. 먼저 eval/tune_gate.py 로 검증셋에서 정하세요.")
    conf_min = G.load_conf_threshold()

    gt = defaultdict(dict)
    for r in csv.DictReader(GT_CSV.open(encoding="utf-8")):
        gt[Path(r["image_path"]).name][int(r["instance_id"])] = r["stage"]

    from ultralytics import YOLO
    model = YOLO(str(A_WEIGHTS))
    pairs_new, pairs_old, pairs_A, rows = [], [], [], []
    det = {c: [0, 0] for c in CLASSES}
    a_tp = a_fp = a_gt = 0
    gate_rej = defaultdict(int)
    names = sorted((DATA / "test" / "img").iterdir(), key=lambda p: int(p.stem))
    for p in names:
        img = cv2.imread(str(p))
        lab = cv2.imread(str(DATA / "test" / "label" / p.name), cv2.IMREAD_UNCHANGED)
        lab = lab[..., 0] if lab.ndim == 3 else lab
        ids = [int(i) for i in np.unique(lab) if i != 0]
        gms = [lab == i for i in ids]
        a_gt += len(ids)

        # (b) 모듈 A → 거르기
        res = model.predict(img, imgsz=a.imgsz, conf=0.05, retina_masks=True, verbose=False)[0]
        pms, confs = [], []
        if res.masks is not None:
            for m, c in zip(res.masks.data.cpu().numpy(), res.boxes.conf.cpu().numpy().tolist()):
                m = m.astype(bool)
                g = G.check(m, c, conf_min=conf_min)
                if g.decision == "pass":
                    pms.append(m)
                    confs.append(c)
                elif c >= conf_min:
                    gate_rej[g.reason] += 1
        mt = match(confs, iou_matrix(pms, gms)) if pms else np.array([], int)
        a_tp += int((mt >= 0).sum())
        a_fp += int((mt < 0).sum())
        gt_to_pred = {int(j): k for k, j in enumerate(mt) if j >= 0}

        for j, iid in enumerate(ids):
            y = gt[p.name].get(iid)
            if y is None or y == "unknown":
                continue
            rn = B.judge(img, gms[j])
            so, ro = week11_stage(img, gms[j])
            pairs_new.append((y, rn.stage))
            pairs_old.append((y, so))
            det[y][1] += 1
            pa = ""
            if j in gt_to_pred:
                det[y][0] += 1
                ra = B.judge(img, pms[gt_to_pred[j]])
                pairs_A.append((y, ra.stage))
                pa = ra.stage
            rows.append(dict(image=p.name, instance_id=iid, gt=y, pred_gt_mask=rn.stage,
                             ripe_ratio=round(rn.ripe_ratio, 4) if rn.ripe_ratio == rn.ripe_ratio else "",
                             reason=rn.reason, pred_week11=so, ratio_week11=round(ro, 4),
                             pred_A_mask=pa if pa else "missed"))

    prec = a_tp / max(a_tp + a_fp, 1)
    rec = a_tp / max(a_gt, 1)
    out = {
        "a_정답마스크_12주차규칙": metrics(pairs_new),
        "a_정답마스크_11주차규칙": metrics(pairs_old),
        "b_모듈A+거르기+12주차규칙": {**metrics(pairs_A),
                                 "놓친 정답(짝 없음, 숙도 집계 제외)": sum(n - k for k, n in det.values())},
        "숙도별_검출(거르기 통과, IoU>=0.5)": {KO[c]: f"{k}/{n} ({k / max(n, 1):.1%})" for c, (k, n) in det.items()},
        "모듈A_검출(원본 test 라벨 전체, 꽃 포함, 거르기 후)": dict(
            gt=a_gt, tp=a_tp, fp=a_fp, precision=round(prec, 4), recall=round(rec, 4),
            f1=round(2 * prec * rec / max(prec + rec, 1e-9), 4), gate_rejected_after_conf=dict(gate_rej)),
        "_설정": dict(conf_min=conf_min, a_weights=rel(A_WEIGHTS), imgsz=a.imgsz,
                     b_rule=json.loads((ROOT / "results/week12/b_train/b_rule_params.json").read_text(encoding="utf-8")),
                     gt=rel(GT_CSV), gt_note="Claude 판정(사람 아님), 판단 불가 x 제외",
                     run_at=dt.datetime.now().isoformat(timespec="seconds"), git=git_head()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "per_instance.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (OUT / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
