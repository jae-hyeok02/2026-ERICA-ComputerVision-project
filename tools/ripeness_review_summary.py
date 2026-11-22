"""숙도 정답 사람 검수 결과 집계 -> results/week12/ripeness_review/summary.md, metrics.json

  python tools/ripeness_review_summary.py                 # labels/ripeness_review_*.csv 전부 (검수자마다)

계산 (결과 보기 전에 정함, tools/make_ripeness_review_sample.py 참고)
  - 묶음 A(단계별 무작위 90): 사람-Claude 일치율(단계별), Cohen's kappa, 가중 kappa(미숙<부분숙<완숙, 선형 가중, x 쌍 제외),
    모집단 비율(미숙 741 · 부분숙 127 · 완숙 199)로 다시 가중한 '정답 전체 추정 일치율', 혼동표
  - 묶음 B(어려운 딸기): 규칙과 Claude 가 엇갈린 딸기에서 사람이 Claude 편 / 규칙 편 / 둘 다 아님
  - 묶음 C(판단 불가 6): 사람도 x 로 본 수
  - 반복 D: 같은 검수자가 같은 딸기를 두 번 봤을 때 같은 판정 비율
  - 검수자가 둘 이상이면 사람끼리 일치율·kappa (첫 판정 기준)
해석 기준 (Landis & Koch): kappa 0.61~0.80 상당히 일치, 0.81 이상 거의 일치. 0.6 미만이면 숙도 수치 옆에 한계를 크게 적는다.
**정답(labels/ripeness_test.csv)과 테스트 점수는 이 결과로 고치지 않는다.**
"""
import csv
import json
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "labels" / "ripeness_review_sample.csv"
GT = ROOT / "labels" / "ripeness_test.csv"
RULE = ROOT / "results" / "week12" / "b_test" / "per_instance.csv"
OUT = ROOT / "results" / "week12" / "ripeness_review"
STAGE2CODE = {"unripe": "1", "partial": "2", "ripe": "3", "unknown": "x"}
CATS = ["1", "2", "3", "x"]
KO = {"1": "미숙", "2": "부분숙", "3": "완숙", "x": "판단 불가"}
POP = {"1": 741, "2": 127, "3": 199}


def kappa(a, b, cats=CATS, weighted=False):
    if not a:
        return None
    idx = {c: i for i, c in enumerate(cats)}
    m = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    n = m.sum()
    if weighted:
        k = len(cats)
        w = np.array([[abs(i - j) / (k - 1) for j in range(k)] for i in range(k)])
    else:
        w = 1 - np.eye(len(cats))
    exp = np.outer(m.sum(1), m.sum(0)) / n
    den = (w * exp).sum()
    return None if den == 0 else float(1 - (w * m).sum() / den)


def load(p):
    with open(p, encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def key(r):
    return (r["image_path"], int(r["instance_id"]))


def analyze(rev, sample, gt, rule):
    first = {key(r): r["human"] for r in rev if r["repeat"] == "0"}
    second = {key(r): r["human"] for r in rev if r["repeat"] == "1"}
    groups = {key(s): set(s["groups"].split(";")) for s in sample if s["repeat"] == "0"}
    res = {"n_done": len(rev), "n_total": len(sample)}

    a = [k for k, g in groups.items() if "A" in g and k in first]
    h, c = [first[k] for k in a], [gt[k] for k in a]
    per = {}
    for s in ("1", "2", "3"):
        sel = [i for i, k in enumerate(a) if c[i] == s]
        per[s] = dict(n=len(sel), agree=sum(h[i] == c[i] for i in sel))
    est = sum(POP[s] * per[s]["agree"] / per[s]["n"] for s in POP if per[s]["n"]) / sum(POP[s] for s in POP if per[s]["n"]) \
        if any(per[s]["n"] for s in POP) else None
    ord_pairs = [(x, y) for x, y in zip(h, c) if x != "x" and y != "x"]
    cm = {f"Claude {KO[s]}": {KO[t]: sum(1 for x, y in zip(h, c) if y == s and x == t) for t in CATS} for s in ("1", "2", "3")}
    res["A"] = dict(n=len(a), agree=sum(x == y for x, y in zip(h, c)),
                    agree_rate=round(sum(x == y for x, y in zip(h, c)) / max(len(a), 1), 4),
                    population_weighted_agree=None if est is None else round(est, 4),
                    kappa=kappa(h, c), weighted_kappa=kappa([x for x, _ in ord_pairs], [y for _, y in ord_pairs],
                                                            ["1", "2", "3"], weighted=True),
                    per_stage={KO[s]: v for s, v in per.items()}, confusion_rows_claude_cols_human=cm)

    b = [k for k, g in groups.items() if "B" in g and k in first and k in rule and rule[k] != gt[k]]
    side = Counter("Claude 편" if first[k] == gt[k] else "규칙 편" if first[k] == rule[k] else "둘 다 아님" for k in b)
    by_type = {}
    for k in b:
        t = f"Claude {KO[gt[k]]} / 규칙 {KO[rule[k]]}"
        d = by_type.setdefault(t, Counter())
        d["Claude 편" if first[k] == gt[k] else "규칙 편" if first[k] == rule[k] else "둘 다 아님"] += 1
    res["B_disagreements"] = dict(n=len(b), sides=dict(side), by_type={t: dict(v) for t, v in by_type.items()})
    res["B_all"] = dict(n=sum(1 for k, g in groups.items() if "B" in g and k in first),
                        agree_with_claude=sum(1 for k, g in groups.items() if "B" in g and k in first and first[k] == gt[k]))

    cc = [k for k, g in groups.items() if "C" in g and k in first]
    res["C"] = dict(n=len(cc), human_x=sum(first[k] == "x" for k in cc), human=dict(Counter(KO[first[k]] for k in cc)))
    rp = [k for k in second if k in first]
    res["D_repeat"] = dict(n=len(rp), same=sum(first[k] == second[k] for k in rp))
    secs = [float(r["seconds"]) for r in rev if r.get("seconds")]
    res["seconds_median"] = round(float(np.median(secs)), 1) if secs else None
    return res, first


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.1f}%)" if b else "-"


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def main():
    sample = load(SAMPLE)
    gt = {key(r): STAGE2CODE[r["stage"]] for r in load(GT)}
    rule = {(f"dataset/StrawDI_Db1/test/img/{r['image']}", int(r["instance_id"])): STAGE2CODE[r["pred_gt_mask"]]
            for r in load(RULE)}
    files = sorted((ROOT / "labels").glob("ripeness_review_*.csv"))
    files = [f for f in files if f.name != "ripeness_review_sample.csv"]
    if not files:
        raise SystemExit("검수 결과가 없습니다: labels/ripeness_review_<검수자>.csv (tools/ripeness_reviewer.py)")
    all_res, firsts = {}, {}
    for f in files:
        name = f.stem.removeprefix("ripeness_review_")
        all_res[name], firsts[name] = analyze(load(f), sample, gt, rule)
    names = list(all_res)
    if len(names) >= 2:
        x, y = firsts[names[0]], firsts[names[1]]
        common = sorted(set(x) & set(y))
        all_res["_사람끼리"] = dict(pair=names[:2], n=len(common), agree=sum(x[k] == y[k] for k in common),
                                 kappa=kappa([x[k] for k in common], [y[k] for k in common]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# 숙도 정답 사람 검수 결과", "", f"- 작성일: {date.today().isoformat()} (`tools/ripeness_review_summary.py`)",
         "- 대상: 숙도 정답 1,073개(Claude 판정) 중 표본 — `labels/ripeness_review_sample.csv` (`tools/make_ripeness_review_sample.py`)",
         "- 검수자는 Claude 판정·규칙 계산값을 보지 않고 판정했다 (`tools/ripeness_reviewer.py`)",
         "- **정답(`labels/ripeness_test.csv`)과 테스트 점수는 이 결과로 고치지 않는다.** 일치율만 따로 보고한다", ""]
    for n in names:
        r = all_res[n]
        A = r["A"]
        L += [f"## 검수자: {n}", "",
              f"- 진행: {r['n_done']}/{r['n_total']}" + (f", 한 개당 중앙값 {r['seconds_median']}초" if r["seconds_median"] else ""), "",
              "### 정답 전체를 얼마나 믿을 수 있나 (묶음 A, 단계별 무작위)", "",
              "| 지표 | 값 | 한 줄 풀이 |", "|---|---:|---|",
              f"| 일치율 | {pct(A['agree'], A['n'])} | 사람과 Claude 가 같은 단계로 본 비율 (표본 그대로) |",
              f"| 정답 전체 추정 일치율 | {'-' if A['population_weighted_agree'] is None else f'{100 * A['population_weighted_agree']:.1f}%'} | "
              "단계별 일치율을 실제 비율(미숙 69%)로 다시 가중 |",
              f"| Cohen's kappa | {f3(A['kappa'])} | 우연히 맞은 몫을 뺀 일치도 (0.61~0.80 상당히, 0.81 이상 거의 일치) |",
              f"| 가중 kappa | {f3(A['weighted_kappa'])} | 이웃 단계 차이는 덜, 두 단계 차이는 더 나쁘게 센 일치도 |", "",
              "| Claude 판정 | n | 사람도 같음 |", "|---|---:|---:|"]
        for s, v in A["per_stage"].items():
            L.append(f"| {s} | {v['n']} | {pct(v['agree'], v['n'])} |")
        L += ["", "혼동표 (행 = Claude, 열 = 사람):", "", "| | " + " | ".join(KO[c] for c in CATS) + " |",
              "|---|" + "---:|" * len(CATS)]
        for row, v in A["confusion_rows_claude_cols_human"].items():
            L.append(f"| {row} | " + " | ".join(str(v[KO[c]]) for c in CATS) + " |")
        Bd = r["B_disagreements"]
        L += ["", "### 규칙 오류인가, 정답 오류인가 (묶음 B: 규칙과 Claude 가 엇갈린 딸기)", "",
              f"- {Bd['n']}개 중 사람이 Claude 편 {Bd['sides'].get('Claude 편', 0)} · 규칙 편 {Bd['sides'].get('규칙 편', 0)} · "
              f"둘 다 아님 {Bd['sides'].get('둘 다 아님', 0)}",
              "- Claude 편이 많으면 규칙의 오류가 진짜 오류, 규칙 편이 많으면 정답(Claude) 쪽이 틀렸을 가능성", "",
              "| 엇갈림 종류 | Claude 편 | 규칙 편 | 둘 다 아님 |", "|---|---:|---:|---:|"]
        for t, v in sorted(Bd["by_type"].items(), key=lambda kv: -sum(kv[1].values())):
            L.append(f"| {t} | {v.get('Claude 편', 0)} | {v.get('규칙 편', 0)} | {v.get('둘 다 아님', 0)} |")
        C, D = r["C"], r["D_repeat"]
        L += ["", "### 판단 불가와 반복", "",
              f"- Claude 가 판단 불가(x)로 뺀 {C['n']}개 중 사람도 x: {C['human_x']} (사람 판정: "
              + ", ".join(f"{k} {v}" for k, v in C["human"].items()) + ")",
              f"- 같은 딸기를 두 번 봤을 때 같은 판정: {pct(D['same'], D['n'])} — 사람 본인의 흔들림 (11주차 Claude 자체 재검토에서는 경계 판정 9%가 바뀜)", ""]
    if "_사람끼리" in all_res:
        p = all_res["_사람끼리"]
        L += ["## 사람끼리", "", f"- {p['pair'][0]} vs {p['pair'][1]}: 일치 {pct(p['agree'], p['n'])}, kappa {f3(p['kappa'])}", ""]
    L += ["## 보고서에 쓸 한 줄 (자동 생성 — 확인 후 사용)", ""]
    for n in names:
        A = all_res[n]["A"]
        if A["kappa"] is not None:
            L.append(f"- 숙도 정답(Claude 판정) 표본 {A['n']}개를 팀원({n})이 블라인드 검수: 일치율 {100 * A['agree_rate']:.1f}%, "
                     f"kappa {A['kappa']:.2f} → 정답과 점수는 고치지 않음")
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print((OUT / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
