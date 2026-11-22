"""숙도 정답 사람 검수용 표본 뽑기 -> labels/ripeness_review_sample.csv

  python tools/make_ripeness_review_sample.py

검수 목적: 숙도 정답 1,073개(labels/ripeness_test.csv)는 Claude 판정이라, 사람이 표본을 블라인드로 다시 판정해
'사람-AI 일치율'을 잰다. **정답과 테스트 점수는 고치지 않는다.**

표본 (시드 고정, 결과 보기 전에 정함)
  A 단계별 무작위 90  : Claude 판정 미숙·부분숙·완숙에서 30개씩          → 정답 전체를 얼마나 믿을 수 있나
  B 어려운 딸기 60    : 12주차 규칙(정답 마스크)과 Claude 가 엇갈린 것 전부(300px 미만 '너무 작음' 제외)
                        + 규칙 익은 색 70~90% 경계에서 무작위로 60개까지 → 규칙 오류인지 정답 오류인지
  C 판단 불가 6       : Claude 가 x 로 뺀 것 전부                          → 빼는 게 맞았나
  D 반복 10           : A·B 에서 무작위로 골라 순서 뒷부분에 한 번 더       → 검수자 본인의 흔들림
  A·B·C 는 겹칠 수 있다 (겹치면 한 번만 보여 주고 두 묶음에 모두 센다). 보여 주는 순서는 무작위.
이 파일에는 Claude 판정·규칙 값을 넣지 않는다 (검수자가 봐도 답을 알 수 없게).
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "labels" / "ripeness_test.csv"
RULE = ROOT / "results" / "week12" / "b_test" / "per_instance.csv"
OUT = ROOT / "labels" / "ripeness_review_sample.csv"
SEED = 2026
N_PER_STAGE, N_HARD, N_REPEAT = 30, 60, 10
BOUNDARY = (0.70, 0.90)
REPEAT_GAP = 30


def main():
    rng = np.random.default_rng(SEED)
    gt = {}
    for r in csv.DictReader(GT.open(encoding="utf-8")):
        gt[(r["image_path"], int(r["instance_id"]))] = r["stage"]
    rule = {}
    for r in csv.DictReader(RULE.open(encoding="utf-8")):
        rule[(f"dataset/StrawDI_Db1/test/img/{r['image']}", int(r["instance_id"]))] = r
    keys = sorted(gt, key=lambda k: (int(Path(k[0]).stem), k[1]))

    groups = {}

    def add(k, g):
        groups.setdefault(k, set()).add(g)

    for stage in ("unripe", "partial", "ripe"):
        pool = [k for k in keys if gt[k] == stage]
        for i in rng.choice(len(pool), N_PER_STAGE, replace=False):
            add(pool[i], "A")
    hard = [k for k in keys if k in rule and rule[k]["pred_gt_mask"] != gt[k] and rule[k]["reason"] != "too_small"]
    for k in hard:
        add(k, "B")
    pool = [k for k in keys if k in rule and k not in set(hard) and rule[k]["ripe_ratio"] != ""
            and BOUNDARY[0] <= float(rule[k]["ripe_ratio"]) < BOUNDARY[1]]
    for i in rng.choice(len(pool), max(0, N_HARD - len(hard)), replace=False):
        add(pool[i], "B")
    for k in keys:
        if gt[k] == "unknown":
            add(k, "C")

    uniq = sorted(groups, key=lambda k: (int(Path(k[0]).stem), k[1]))
    order = [uniq[i] for i in rng.permutation(len(uniq))]
    rep_pool = [k for k in order if groups[k] & {"A", "B"}]
    reps = [rep_pool[i] for i in rng.choice(len(rep_pool), N_REPEAT, replace=False)]
    seq = [(k, 0) for k in order]
    for k in reps:
        p = next(i for i, (kk, r) in enumerate(seq) if kk == k and r == 0)
        lo = min(max(p + REPEAT_GAP, len(seq) // 2), len(seq))
        seq.insert(int(rng.integers(lo, len(seq) + 1)), (k, 1))

    with OUT.open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["order", "image_path", "instance_id", "repeat", "groups"])
        for i, (k, rep) in enumerate(seq, 1):
            w.writerow([i, k[0], k[1], rep, "" if rep else ";".join(sorted(groups[k]))])
    cnt = {g: sum(g in v for v in groups.values()) for g in "ABC"}
    print(f"고유 {len(uniq)}개 (A {cnt['A']} · B {cnt['B']} [엇갈림 {len(hard)}] · C {cnt['C']}) + 반복 {N_REPEAT} "
          f"= 화면 {len(seq)}개 -> {OUT}")


if __name__ == "__main__":
    main()
