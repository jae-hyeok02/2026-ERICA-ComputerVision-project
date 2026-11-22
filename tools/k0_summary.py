"""K0 라벨링 결과 집계 -> results/week12/c_labels/summary.md + excluded_grid_{split}.png

  python tools/k0_summary.py
"""
import argparse
import csv
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "dataset" / "StrawDI_Db1_noflower"
SPLITS = ["test", "val", "train"]
FONT = next((p for p in ["C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf",
                         "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"] if Path(p).exists()), None)


def font(size):
    return ImageFont.truetype(FONT, size) if FONT else ImageFont.load_default()


def load_csv(p):
    with open(p, encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def tile(t, size):
    """라벨러와 같은 영역(위 1배, 좌우 0.5배, 아래 0.2배 여유)을 잘라 정사각 타일로."""
    name = Path(t["image_path"]).name
    img = cv2.imread(str(ROOT / t["image_path"]))
    lab = cv2.imread(str(CLEAN / t["split"] / "label" / name), cv2.IMREAD_UNCHANGED)
    H, W = lab.shape
    x1, y1, x2, y2 = (int(t[k]) for k in ("x1", "y1", "x2", "y2"))
    bw, bh = x2 - x1 + 1, y2 - y1 + 1
    cx0, cx1 = int(max(0, x1 - 0.5 * bw)), int(min(W, x2 + 1 + 0.5 * bw))
    cy0, cy1 = int(max(0, y1 - 1.0 * bh)), int(min(H, y2 + 1 + 0.2 * bh))
    crop = img[cy0:cy1, cx0:cx1]
    s = size / max(crop.shape[:2])
    big = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    m = (lab[cy0:cy1, cx0:cx1] == int(t["instance_id"])).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [(c.astype(np.float32) * s + s / 2).astype(np.int32) for c in cs]
    cv2.drawContours(big, cs, -1, (255, 255, 0), 2, cv2.LINE_AA)
    out = np.full((size, size, 3), 30, np.uint8)
    oy, ox = (size - big.shape[0]) // 2, (size - big.shape[1]) // 2
    out[oy:oy + big.shape[0], ox:ox + big.shape[1]] = big
    return out


def excluded_grid(items, split, out_path, cols=8, size=260, gap=8):
    rows = (len(items) + cols - 1) // cols
    cap_h, title_h = 36, 80
    Wd = cols * size + (cols + 1) * gap
    Hd = title_h + rows * (size + cap_h + gap) + gap
    canvas = Image.new("RGB", (Wd, Hd), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, Wd, title_h - 12], fill=(170, 40, 40))
    d.text((gap + 6, 10), f"{split}: x(완숙 아님)로 제외한 딸기 {len(items)}개", font=font(40), fill=(255, 255, 255))
    for i, t in enumerate(items):
        r, k = divmod(i, cols)
        x, y = gap + k * (size + gap), title_h + r * (size + cap_h + gap)
        canvas.paste(Image.fromarray(cv2.cvtColor(tile(t, size), cv2.COLOR_BGR2RGB)), (x, y))
        d.text((x + 2, y + size + 3), f"{Path(t['image_path']).stem} #{t['instance_id']}", font=font(24),
               fill=(30, 30, 30))
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default=str(ROOT / "labels" / "k0_targets.csv"))
    ap.add_argument("--labels", default=str(ROOT / "labels" / "k0_labels.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "week12" / "c_labels"))
    ap.add_argument("--no-grid", action="store_true")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = load_csv(a.targets)
    labels = {(r["split"], r["image_path"], r["instance_id"]): r for r in load_csv(a.labels)}

    def get(t):
        return labels.get((t["split"], t["image_path"], t["instance_id"]))

    L = ["# 절단점(K0·K1) 라벨링 결과", "", f"- 작성일: {date.today().isoformat()}",
         "- 대상: `labels/k0_targets.csv` (마스크 안 빨강~주황 비율 0.6 이상인 완숙 후보), 라벨: `labels/k0_labels.csv`",
         "- 규칙: K0는 꽃받침 바로 위 과경(줄기)에 찍고, 과경이 안 보이면 '안 보임'(visibility 0)으로 표시. "
         "애매하면 visibility 1. 완숙이 아니면 제외(x). K1은 꽃받침 중심(선택)",
         "", "## split별 개수", "",
         "| split | 대상 | 라벨 | 제외(x) | 미완료 |", "|---|---:|---:|---:|---:|"]
    lab_by, exc_by = {}, {}
    for sp in SPLITS + ["합계"]:
        ts = [t for t in targets if sp == "합계" or t["split"] == sp]
        lab_by[sp] = [(t, get(t)) for t in ts if get(t) and get(t)["status"] == "labeled"]
        exc_by[sp] = [t for t in ts if get(t) and get(t)["status"] == "excluded"]
        nm = f"**{sp}**" if sp == "합계" else sp
        L.append(f"| {nm} | {len(ts):,} | {len(lab_by[sp]):,} | {len(exc_by[sp]):,} | "
                 f"{len(ts) - len(lab_by[sp]) - len(exc_by[sp]):,} |")

    L += ["", "## K0 visibility와 K1 (라벨된 딸기 기준)", "",
          "| split | 라벨 | 2 보임 | 1 애매 | 0 안 보임 | K1 찍음 |", "|---|---:|---:|---:|---:|---:|"]
    for sp in SPLITS + ["합계"]:
        lab = [r for _, r in lab_by[sp]]
        n = len(lab)
        c = {v: sum(1 for r in lab if int(r["k0_v"]) == v) for v in (2, 1, 0)}
        k1 = sum(1 for r in lab if int(r["k1_v"]) > 0)
        nm = f"**{sp}**" if sp == "합계" else sp
        L.append(f"| {nm} | {n:,} | {c[2]:,} ({pct(c[2], n)}) | {c[1]:,} ({pct(c[1], n)}) | "
                 f"{c[0]:,} ({pct(c[0], n)}) | {k1:,} ({pct(k1, n)}) |")

    tl = [r for _, r in lab_by["test"]]
    t_pt = sum(1 for r in tl if int(r["k0_v"]) > 0)
    t_v2 = sum(1 for r in tl if int(r["k0_v"]) == 2)
    t_v0 = sum(1 for r in tl if int(r["k0_v"]) == 0)
    t_none = sum(1 for r in tl if int(r["k0_v"]) == 0 and int(r["k1_v"]) == 0)
    all_none = sum(1 for _, r in lab_by["합계"] if int(r["k0_v"]) == 0 and int(r["k1_v"]) == 0)
    L += ["", "## 테스트셋 최종 평가 대상 (x 제외 후)", "",
          "| 항목 | 개수 |", "|---|---:|",
          f"| 테스트 완숙 후보 | {len(lab_by['test']) + len(exc_by['test']):,} |",
          f"| x(완숙 아님) 제외 | {len(exc_by['test']):,} |",
          f"| **최종 평가 대상 (완숙)** | **{len(tl):,}** |",
          f"| ├ K0 점 위치 평가 대상 (visibility 1·2) | {t_pt:,} (보임 {t_v2:,} · 애매 {t_pt - t_v2:,}) |",
          f"| └ 과경 안 보임 (visibility 0, 따로 집계) | {t_v0:,} |",
          "", "- 점 거리 평가(거리 ÷ 과실 크기)는 visibility 1·2인 딸기로 하고, 안 보임은 모델이 '안 보임'을 맞혔는지 따로 센다.",
          f"- K0가 안 보이고 K1도 안 찍은 딸기(점이 하나도 없음): 테스트 {t_none:,}개, 전체 {all_none:,}개. "
          "pose 학습에서는 박스만 있고 점 손실은 없는 딸기가 된다.",
          "- 11주차 사전 확인(완숙 30개): 과경 확실히 보임 9 · 불분명 8 · 안 보임 13", ""]
    if not a.no_grid:
        L += ["## x로 제외한 딸기 그림", ""]
        for sp in SPLITS:
            p = out_dir / f"excluded_grid_{sp}.png"
            if exc_by[sp]:
                excluded_grid(exc_by[sp], sp, p)
                L.append(f"- {sp} {len(exc_by[sp])}개: `{p.name}`")
            elif p.exists():
                p.unlink()
        L.append("")
    (out_dir / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"-> {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
