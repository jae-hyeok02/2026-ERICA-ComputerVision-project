"""꽃 정리 결과 요약 -> results/week12/flower_clean/summary.md + 발표용 격자 이미지.

  python tools/flower_summary.py

먼저 tools/make_clean_labels.py 를 실행해 dataset/StrawDI_Db1_noflower/stats.json 이 있어야 한다.
"""
import argparse
import csv
import json
import random
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "StrawDI_Db1"
SPLITS = ["train", "val", "test"]
FONT = next((p for p in ["C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf",
                         "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"] if Path(p).exists()), None)


def font(size):
    return ImageFont.truetype(FONT, size) if FONT else ImageFont.load_default()


def read_csv(p):
    with open(p, encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def tile(c, size=420):
    """후보 하나: 주변을 넓게 잘라 확대 + 윤곽선."""
    sp, n, iid = c["split"], c["image"], int(c["inst_id"])
    img = cv2.imread(str(DATA / sp / "img" / n))
    lab = cv2.imread(str(DATA / sp / "label" / n), cv2.IMREAD_UNCHANGED)
    x, y, w, h = (int(c[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
    half = max(max(w, h) * 1.4, 55)
    cx, cy = x + w / 2, y + h / 2
    H, W = lab.shape
    x0, y0 = int(max(0, min(cx - half, W - 2 * half))), int(max(0, min(cy - half, H - 2 * half)))
    x1, y1 = int(min(W, x0 + 2 * half)), int(min(H, y0 + 2 * half))
    crop = img[y0:y1, x0:x1]
    s = size / max(crop.shape[:2])
    big = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    cs, _ = cv2.findContours((lab[y0:y1, x0:x1] == iid).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [(cc.astype(np.float32) * s + s / 2).astype(np.int32) for cc in cs]
    cv2.drawContours(big, cs, -1, (255, 255, 0), 2, cv2.LINE_AA)
    t = np.zeros((size, size, 3), np.uint8)
    t[:big.shape[0], :big.shape[1]] = big
    return t, f"{sp} {Path(n).stem}  #{iid}"


def grid(cands, title, color, out_path, cols=4, size=420, gap=12):
    rows = (len(cands) + cols - 1) // cols
    cap_h, title_h = 56, 110
    Wd = cols * size + (cols + 1) * gap
    Hd = title_h + rows * (size + cap_h + gap) + gap
    canvas = Image.new("RGB", (Wd, Hd), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, Wd, title_h - 20], fill=color)
    d.text((gap + 8, 14), title, font=font(54), fill=(255, 255, 255))
    for i, c in enumerate(cands):
        t, cap = tile(c, size)
        r, k = divmod(i, cols)
        x = gap + k * (size + gap)
        y = title_h + r * (size + cap_h + gap)
        canvas.paste(Image.fromarray(cv2.cvtColor(t, cv2.COLOR_BGR2RGB)), (x, y))
        d.text((x + 4, y + size + 6), cap, font=font(34), fill=(30, 30, 30))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def pick_diverse(rows, k, seed):
    """서로 다른 사진에서 고르도록 섞어서 k개."""
    rnd = random.Random(seed)
    rows = rows[:]
    rnd.shuffle(rows)
    seen, out = set(), []
    for r in rows:
        if (r["split"], r["image"]) not in seen:
            out.append(r)
            seen.add((r["split"], r["image"]))
        if len(out) == k:
            break
    for r in rows:                       # 사진 수가 모자라면 채우기
        if len(out) == k:
            break
        if r not in out:
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=str(ROOT / "labels" / "flower_candidates.csv"))
    ap.add_argument("--review", default=str(ROOT / "labels" / "flower_review.csv"))
    ap.add_argument("--stats", default=str(ROOT / "dataset" / "StrawDI_Db1_noflower" / "stats.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "week12" / "flower_clean"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    cands = read_csv(a.candidates)
    dec = {(r["split"], r["image"], r["inst_id"]): r["decision"] for r in read_csv(a.review)}
    stats = json.load(open(a.stats, encoding="utf-8"))["splits"]
    for c in cands:
        c["decision"] = dec.get((c["split"], c["image"], c["inst_id"]), "")

    flowers = [c for c in cands if c["decision"] == "f"]
    kept = [c for c in cands if c["decision"] == "s"]
    ex_f = pick_diverse(flowers, 12, a.seed)
    ex_s = pick_diverse(kept, 12, a.seed)
    if ex_f:
        grid(ex_f, f"제거한 꽃 예시 ({len(ex_f)}개)  —  원래 '딸기'로 라벨됨", (200, 40, 40),
             out / "examples_removed_flowers.png")
    if ex_s:
        grid(ex_s, f"꽃 후보였지만 딸기로 유지한 예시 ({len(ex_s)}개)", (40, 140, 60),
             out / "examples_kept_strawberries.png")

    tot = {k: sum(s[k] for s in stats.values()) for k in next(iter(stats.values())) if isinstance(
        next(iter(stats.values()))[k], int)}
    L = [f"# StrawDI_Db1 꽃 오라벨 정리 결과", "",
         f"- 작성일: {date.today().isoformat()}",
         "- 원본: `dataset/StrawDI_Db1` (수정하지 않음) → 정리본: `dataset/StrawDI_Db1_noflower`",
         "- 꽃 가운데를 딸기로 잘못 라벨한 인스턴스를 사람이 검수(f)한 뒤 배경(0)으로 바꿈. "
         "애매(u)와 딸기(s)는 유지. train/val/test 모두 같은 기준 (정답 오류 수정이며 튜닝 아님).",
         "- 후보 추출 기준: `labels/flower_thresholds.md`, 후보 목록: `labels/flower_candidates.csv`, "
         "검수 결과: `labels/flower_review.csv`, 제거 목록: `dataset/StrawDI_Db1_noflower/removed_instances.csv`",
         "", "## 검수 결과 (split별)", "",
         "| split | 후보 | 꽃으로 제거 (f) | 딸기로 유지 (s) | 애매 (u, 유지) | 미검수 (유지) |",
         "|---|---:|---:|---:|---:|---:|"]
    for sp in SPLITS:
        s = stats[sp]
        L.append(f"| {sp} | {s['candidates']:,} | {s['removed_flower']:,} | {s['kept_strawberry']:,} | "
                 f"{s['unsure_kept']:,} | {s['unreviewed_kept']:,} |")
    L.append(f"| **합계** | **{tot['candidates']:,}** | **{tot['removed_flower']:,}** | **{tot['kept_strawberry']:,}** | "
             f"**{tot['unsure_kept']:,}** | **{tot['unreviewed_kept']:,}** |")
    L += ["", "## 제거 전후 인스턴스 수", "",
          "| split | 이미지 | 제거 전 | 제거 후 | 감소 | 감소율 | 꽃이 제거된 이미지 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for sp in SPLITS + ["합계"]:
        s = tot if sp == "합계" else stats[sp]
        b, af = s["instances_before"], s["instances_after"]
        name = "**합계**" if sp == "합계" else sp
        L.append(f"| {name} | {s['images']:,} | {b:,} | {af:,} | {b - af:,} | {100 * (b - af) / b:.2f}% | "
                 f"{s['images_with_removal']:,} |")
    L += ["", "## 예시", ""]
    if ex_f:
        L += ["제거한 꽃 12개:", "", "![removed](examples_removed_flowers.png)", ""]
    if ex_s:
        L += ["꽃 후보였지만 딸기로 유지한 12개:", "", "![kept](examples_kept_strawberries.png)", ""]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\n-> {out / 'summary.md'}")


if __name__ == "__main__":
    main()
