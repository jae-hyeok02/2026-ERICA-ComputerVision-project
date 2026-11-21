"""K0 라벨링 결과 집계 -> results/week12/c_labels/summary.md

  python tools/k0_summary.py
"""
import argparse
import csv
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["test", "val", "train"]


def load_csv(p):
    with open(p, encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default=str(ROOT / "labels" / "k0_targets.csv"))
    ap.add_argument("--labels", default=str(ROOT / "labels" / "k0_labels.csv"))
    ap.add_argument("--out", default=str(ROOT / "results" / "week12" / "c_labels" / "summary.md"))
    a = ap.parse_args()
    targets = load_csv(a.targets)
    labels = {(r["split"], r["image_path"], r["instance_id"]): r for r in load_csv(a.labels)}

    L = ["# 절단점(K0) 라벨링 결과", "", f"- 작성일: {date.today().isoformat()}",
         "- 대상: `labels/k0_targets.csv` (마스크 안 빨강~주황 비율 0.6 이상인 완숙 후보), 라벨: `labels/k0_labels.csv`",
         "- 규칙: K0는 꽃받침 바로 위 과경(줄기)에 찍고, 과경이 안 보이면 '안 보임'(visibility 0)으로 표시. "
         "완숙이 아니면 제외(x). K1은 꽃받침 중심(선택)",
         "", "## split별 개수", "",
         "| split | 대상 | 라벨 | 제외(x) | 미완료 |", "|---|---:|---:|---:|---:|"]
    rows = {}
    for sp in SPLITS + ["합계"]:
        ts = [t for t in targets if sp == "합계" or t["split"] == sp]
        ls = [labels.get((t["split"], t["image_path"], t["instance_id"])) for t in ts]
        lab = [r for r in ls if r and r["status"] == "labeled"]
        exc = [r for r in ls if r and r["status"] == "excluded"]
        rows[sp] = lab
        nm = f"**{sp}**" if sp == "합계" else sp
        L.append(f"| {nm} | {len(ts):,} | {len(lab):,} | {len(exc):,} | {len(ts) - len(lab) - len(exc):,} |")
    L += ["", "## K0 visibility 비율 (라벨된 딸기 기준)", "",
          "| split | 라벨 | 2 보임 | 1 애매 | 0 안 보임 | K1 찍음 |", "|---|---:|---:|---:|---:|---:|"]
    for sp in SPLITS + ["합계"]:
        lab = rows[sp]
        n = len(lab)
        c = {v: sum(1 for r in lab if int(r["k0_v"]) == v) for v in (2, 1, 0)}
        k1 = sum(1 for r in lab if int(r["k1_v"]) > 0)
        nm = f"**{sp}**" if sp == "합계" else sp
        L.append(f"| {nm} | {n:,} | {c[2]:,} ({pct(c[2], n)}) | {c[1]:,} ({pct(c[1], n)}) | "
                 f"{c[0]:,} ({pct(c[0], n)}) | {k1:,} ({pct(k1, n)}) |")
    L += ["", "- 11주차 사전 확인(완숙 30개): 과경 확실히 보임 9 · 불분명 8 · 안 보임 13", ""]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
