"""모듈 E 수확/보류 판단 평가 — 사진 한 장씩, A → 거르기 → B → C 전체 흐름 (modules/e_harvest.py).

  python eval/eval_e.py                    # 검증셋 -> results/week12/e_harvest/val/
  python eval/eval_e.py --final-test       # 테스트셋 최종 1회 -> results/week12/e_harvest/test/ (있으면 거부)

정답
  - 딸기: 원본 StrawDI_Db1 라벨 (꽃 포함). 거르기를 통과한 A 예측과 마스크 IoU ≥ 0.5 로 1:1 짝짓기(신뢰도 높은 순)
  - 숙도: test = labels/ripeness_test.csv (Claude 판정, 사람 아님) / val = 절단점 라벨링 때 사람 판정
          (labels/k0_labels.csv labeled = 완숙, excluded = 완숙 아님, 나머지 = 약한 음성 '완숙 아님 추정').
          검증셋은 절단점 라벨링을 사진 33장(완숙 후보 약 50개, tools/make_k0_targets.py)에서만 했으므로
          **그 33장만** 평가한다. 나머지 사진의 완숙 딸기에는 라벨이 없다
  - 과경: labels/k0_labels.csv 의 K0 (visibility 2 보임 / 1 애매 / 0 안 보임). 완숙 후보(빨강~주황 ≥ 0.6)에만 있음
지표 (결과 보기 전에 정함)
  - 수확 성공 = '수확' 결정 ∧ 정답 완숙 ∧ 과경 보임(2) ∧ K0 오차 ≤ 0.2 (오차 = 거리 ÷ √정답 마스크 면적)
  - 수확 정밀도 = '수확' 결정 중 정답 완숙 비율 / 일찍 땀 = '수확' 중 정답 부분숙·미숙(val: x·약한 음성)
  - 위험 = '수확' 결정인데 정답 과경이 안 보임(0) — 보이지 않는 줄기를 자르려 함
  - 수확 재현율 = 정답 완숙 ∧ 과경 보임(2) 중 '수확' 결정 비율
  - 결정 분포: 정답 완숙 딸기마다 놓침(A 못 찾음) / 수확 / 보류(과경 안 보임) / 보류(숙도 판단 불가) / 기다림
  - (검증셋만) 크롭 박스 출처 확인: 정답 완숙을 A가 찾았을 때 A 박스 크롭 pose 의 K0 오차·'안 보임' F1(임계값 0.92 고정)
    → 모듈 C 2단계(k0_v2 박스) 검증값과 비교
기준값은 하나도 새로 정하지 않는다.
"""
import argparse
import csv
import datetime as dt
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from modules import c_rule as C  # noqa: E402
from modules import e_harvest as E  # noqa: E402
from tune_gate import iou_matrix, match  # noqa: E402

DATA = ROOT / "dataset" / "StrawDI_Db1"
OUT_ROOT = ROOT / "results" / "week12" / "e_harvest"
DEMO = {"val": ["949.png", "1426.png", "2437.png"], "test": ["640.png", "2085.png", "2114.png"]}  # test 는 11주차 발표 b_result 와 같은 사진


def load_gt(split):
    k0 = {}
    for r in csv.DictReader((ROOT / "labels" / "k0_labels.csv").open(encoding="utf-8")):
        if r["split"] == split:
            k0[(Path(r["image_path"]).name, int(r["orig_instance_id"]))] = r
    ripe = {}
    if split == "test":
        for r in csv.DictReader((ROOT / "labels" / "ripeness_test.csv").open(encoding="utf-8")):
            ripe[(Path(r["image_path"]).name, int(r["instance_id"]))] = r["stage"]
    return k0, ripe


def gt_class(split, key, k0, ripe):
    """정답 숙도: ripe / partial / unripe / unknown(x) / not_ripe(val x) / weak_neg(val) / none(test 정답 없음, 꽃 등)."""
    if split == "test":
        return ripe.get(key, "none")
    r = k0.get(key)
    if r is None:
        return "weak_neg"
    return "ripe" if r["status"] == "labeled" else "not_ripe"


def stem_v(key, k0):
    r = k0.get(key)
    return int(r["k0_v"]) if r is not None and r["status"] == "labeled" else -1


def vis_at(scores, hidden, t):
    s, h = np.asarray(scores, float), np.asarray(hidden, bool)
    pred = s < t
    tp, fp, fn = int((pred & h).sum()), int((pred & ~h).sum()), int((~pred & h).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(n=int(len(s)), n_hidden=int(h.sum()), t=t, f1=2 * p * r / (p + r) if p + r else 0.0,
                precision=p, recall=r, tp=tp, fp=fp, fn=fn)


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-test", action="store_true", help="테스트셋 최종 1회 채점")
    a = ap.parse_args()
    split = "test" if a.final_test else "val"
    out = OUT_ROOT / split
    if split == "test" and (out / "metrics.json").exists():
        sys.exit(f"이미 채점했습니다: {out / 'metrics.json'} — 테스트셋은 다시 채점하지 않습니다.")

    k0, ripe = load_gt(split)
    pipe = E.HarvestPipeline(vis_min=None)   # 12·13주차 기록(가시율 단계 없음) 재현. 14주차 가시율 단계는 modules/e_harvest.py 기본값
    rows, fp_dec = [], Counter()
    crop_check = []                      # (val) 정답 완숙을 A가 찾았을 때 A 박스 크롭 pose
    out.mkdir(parents=True, exist_ok=True)
    names = sorted((DATA / split / "img").iterdir(), key=lambda p: int(p.stem))
    if split == "val":
        labeled = {Path(r["image_path"]).name for r in csv.DictReader((ROOT / "labels" / "k0_targets.csv").open(encoding="utf-8"))
                   if r["split"] == "val"}
        names = [p for p in names if p.name in labeled]
    for p in names:
        img = cv2.imread(str(p))
        lab = cv2.imread(str(DATA / split / "label" / p.name), cv2.IMREAD_UNCHANGED)
        lab = lab[..., 0] if lab.ndim == 3 else lab
        ids = [int(i) for i in np.unique(lab) if i != 0]
        gms = [lab == i for i in ids]
        decs, masks = pipe.decide(img)
        live = [d for d in decs if d.decision != "ignore"]
        mt = match([d.conf for d in live], iou_matrix([masks[d.det] for d in live], gms)) if live else []
        gt2dec = {int(j): live[k] for k, j in enumerate(mt) if j >= 0}
        for k, j in enumerate(mt):
            if j < 0:
                fp_dec[live[k].decision] += 1
        if p.name in DEMO[split]:
            cv2.imwrite(str(out / f"demo_{p.stem}.jpg"), E.draw(img, decs, masks))
        for j, iid in enumerate(ids):
            key = (p.name, iid)
            g = gt_class(split, key, k0, ripe)
            sv = stem_v(key, k0)
            d = gt2dec.get(j)
            norm = float(np.sqrt(gms[j].sum()))
            row = dict(image=p.name, instance_id=iid, gt=g, stem_v=sv, decision="missed" if d is None else d.decision,
                       reason="" if d is None else d.reason, stage="" if d is None else d.stage,
                       k0_conf="" if d is None or d.k0_conf != d.k0_conf else round(d.k0_conf, 4), k0_err="")
            if d is not None and d.k0 is not None and sv > 0:
                kr = k0[key]
                row["k0_err"] = round(C.err(d.k0, float(kr["k0_x"]), float(kr["k0_y"]), norm), 4)
            rows.append(row)
            if split == "val" and d is not None and g == "ripe":
                pc = E.crop_pose_predict(pipe.cp, img, E.mask_box(masks[d.det]))
                e = None
                if pc["k0"] is not None and sv > 0:
                    kr = k0[key]
                    e = C.err(pc["k0"], float(kr["k0_x"]), float(kr["k0_y"]), norm)
                crop_check.append(dict(stem_v=sv, k0_conf=pc["k0_conf"], err=e))

    # ---- 집계
    def cnt(sel):
        return Counter(r["decision"] + ("/" + r["reason"] if r["decision"] == "hold" else "") for r in sel)

    ripe_rows = [r for r in rows if r["gt"] == "ripe"]
    harvest = [r for r in rows if r["decision"] == "harvest"]
    n_h = len(harvest) + fp_dec["harvest"]
    early_cls = ("partial", "unripe") if split == "test" else ("not_ripe", "weak_neg")
    vis2 = [r for r in ripe_rows if r["stem_v"] == 2]
    succ = [r for r in harvest if r["gt"] == "ripe" and r["stem_v"] == 2 and r["k0_err"] != "" and r["k0_err"] <= 0.2]
    succ10 = [r for r in succ if r["k0_err"] <= 0.1]
    errs = [r["k0_err"] for r in harvest if r["gt"] == "ripe" and r["stem_v"] == 2 and r["k0_err"] != ""]
    res = {
        "split": split, "images": len(names),
        "수확_결정": dict(
            n=n_h, gt_ripe=sum(r["gt"] == "ripe" for r in harvest),
            gt_ripe_stem_visible=sum(r["gt"] == "ripe" and r["stem_v"] == 2 for r in harvest),
            gt_ripe_stem_ambiguous=sum(r["gt"] == "ripe" and r["stem_v"] == 1 for r in harvest),
            gt_ripe_stem_hidden_위험=sum(r["gt"] == "ripe" and r["stem_v"] == 0 for r in harvest),
            gt_ripe_no_stem_label=sum(r["gt"] == "ripe" and r["stem_v"] < 0 for r in harvest),
            early_일찍땀={c: sum(r["gt"] == c for r in harvest) for c in early_cls},
            gt_other={c: n for c, n in Counter(r["gt"] for r in harvest).items() if c not in ("ripe", *early_cls)},
            false_detection_헛검출=fp_dec["harvest"],
            precision_완숙=round(sum(r["gt"] == "ripe" for r in harvest) / max(n_h, 1), 4)),
        "수확_성공": dict(n=len(succ), rate_of_harvest=round(len(succ) / max(n_h, 1), 4),
                      within_0_1=len(succ10)),
        "수확_재현율_완숙_과경보임": dict(n=len(vis2), harvested=sum(r["decision"] == "harvest" for r in vis2),
                                 recall=round(sum(r["decision"] == "harvest" for r in vis2) / max(len(vis2), 1), 4),
                                 decisions=dict(cnt(vis2))),
        "K0_오차_수확한_완숙_과경보임": C.stats(errs),
        "정답완숙_결정분포": {f"stem_v={v}": dict(cnt([r for r in ripe_rows if r["stem_v"] == v]))
                         for v in (2, 1, 0, -1) if any(r["stem_v"] == v for r in ripe_rows)},
        "정답완숙_전체": dict(n=len(ripe_rows), decisions=dict(cnt(ripe_rows))),
        "헛검출_결정": dict(fp_dec),
    }
    if split == "val":
        sc = [c for c in crop_check if c["stem_v"] >= 0]
        res["C_A박스크롭_확인"] = dict(
            n=len(sc),
            k0_visible=C.stats([c["err"] for c in sc if c["stem_v"] == 2 and c["err"] is not None]),
            hidden_at_thr=vis_at([c["k0_conf"] for c in sc], [c["stem_v"] == 0 for c in sc], pipe.k0_thr),
            note="비교: 모듈 C 2단계(k0_v2 박스) 검증값 K0 보임 중앙값 0.104, PCK@0.1 50.0%, 안 보임 F1 0.889 (46개)")
    res["_설정"] = dict(conf_min=pipe.conf_min, k0_thr=pipe.k0_thr, a_weights=str(E.A_WEIGHTS.relative_to(ROOT).as_posix()),
                       crop_box="모듈 A 마스크 박스", gt_ripeness="Claude 판정(test) / 절단점 라벨러 판정(val)",
                       run_at=dt.datetime.now().isoformat(timespec="seconds"), git=git_head())
    with (out / "per_instance.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
