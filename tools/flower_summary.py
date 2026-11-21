"""꽃 후보 자동 제외 결과 요약 -> results/week12/flower_clean/{summary.md, excluded_sample.png}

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
CLEAN = ROOT / "dataset" / "StrawDI_Db1_noflower"
SPLITS = ["train", "val", "test"]
FONT = next((p for p in ["C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf",
                         "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"] if Path(p).exists()), None)


def font(size):
    return ImageFont.truetype(FONT, size) if FONT else ImageFont.load_default()


def read_csv(p):
    with open(p, encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def tile(c, size):
    """인스턴스 주변을 넓게 잘라 확대 + 윤곽선."""
    sp, n, iid = c["split"], c["image"], int(c["inst_id"])
    img = cv2.imread(str(DATA / sp / "img" / n))
    lab = cv2.imread(str(DATA / sp / "label" / n), cv2.IMREAD_UNCHANGED)
    x, y, w, h = (int(c[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
    H, W = lab.shape
    half = max(max(w, h) * 1.4, 55)
    cx, cy = x + w / 2, y + h / 2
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
    return t


def sample_grid(rows, out_path, n_rows=6, n_cols=8, size=300, gap=8):
    cap_h, title_h = 40, 90
    Wd = n_cols * size + (n_cols + 1) * gap
    Hd = title_h + n_rows * (size + cap_h + gap) + gap
    canvas = Image.new("RGB", (Wd, Hd), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, Wd, title_h - 14], fill=(60, 60, 60))
    d.text((gap + 8, 12), f"자동 제외한 후보 무작위 {len(rows)}개 (하늘색 윤곽 = 제외된 인스턴스)",
           font=font(46), fill=(255, 255, 255))
    for i, c in enumerate(rows):
        r, k = divmod(i, n_cols)
        x = gap + k * (size + gap)
        y = title_h + r * (size + cap_h + gap)
        canvas.paste(Image.fromarray(cv2.cvtColor(tile(c, size), cv2.COLOR_BGR2RGB)), (x, y))
        d.text((x + 4, y + size + 4), f"{c['split']} {Path(c['image']).stem} #{c['inst_id']}",
               font=font(26), fill=(30, 30, 30))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default=str(CLEAN))
    ap.add_argument("--out", default=str(ROOT / "results" / "week12" / "flower_clean"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    clean, out = Path(a.clean), Path(a.out)
    st = json.load(open(clean / "stats.json", encoding="utf-8"))
    S = st["splits"]
    removed = read_csv(clean / "removed_instances.csv")
    reds = [float(r["red_ratio"]) for r in removed]

    sample = random.Random(a.seed).sample(removed, min(48, len(removed)))
    sample_grid(sample, out / "excluded_sample.png")

    tot = {k: sum(s[k] for s in S.values()) for k in next(iter(S.values()))}
    L = ["# StrawDI_Db1 꽃 후보 자동 제외 결과", "",
         f"- 작성일: {date.today().isoformat()}",
         "- 원본: `dataset/StrawDI_Db1` (수정하지 않음) → 정리본: `dataset/StrawDI_Db1_noflower`",
         "- 후보 목록: `labels/flower_candidates.csv`, 추출 기준: `labels/flower_thresholds.md`, "
         "제외 목록: `dataset/StrawDI_Db1_noflower/removed_instances.csv`",
         "", "## split별 인스턴스 수", "",
         "| split | 이미지 | 원래 인스턴스 | 자동 제외 | 남은 인스턴스 | 제외 비율 | 제외가 있었던 이미지 |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for sp in SPLITS + ["합계"]:
        s = tot if sp == "합계" else S[sp]
        b, af = s["instances_before"], s["instances_after"]
        nm = "**합계**" if sp == "합계" else sp
        L.append(f"| {nm} | {s['images']:,} | {b:,} | {s['excluded']:,} | {af:,} | {100 * (b - af) / b:.1f}% | "
                 f"{s['images_with_exclusion']:,} |")
    L += ["",
          f"- 안전 확인: 제외 대상 중 빨강~주황 비율 0.3 이상은 **{st['safety_kept_total']}개** "
          f"(있었다면 제외하지 않고 유지). 제외한 인스턴스의 빨강~주황 비율은 최대 {max(reds):.3f}, "
          f"{sum(r == 0 for r in reds):,}개({100 * sum(r == 0 for r in reds) / len(reds):.0f}%)는 0이다.",
          f"- 모든 인스턴스가 제외되어 빈 라벨이 된 이미지: train {S['train']['images_left_empty']}장, "
          f"val {S['val']['images_left_empty']}장, test {S['test']['images_left_empty']}장",
          "- 무작위 제외 후보 48개: `excluded_sample.png`",
          "", "## 처리 방식과 근거", "",
          "StrawDI_Db1 원본 라벨에는 꽃 가운데를 딸기로 표시한 오류가 있어, 색과 모양으로 꽃 후보를 자동 추출했다. "
          "후보는 마스크 안 빨강~주황 비율이 0.3 이하로 낮으면서 작고, 주변에 흰 꽃잎이 있거나(흰 꽃잎 고리 비율) "
          f"아주 선명한 노란색인 인스턴스로, 전체 {tot['instances_before']:,}개 중 {st['candidates_total']:,}개다. "
          "이 후보를 사람이 하나씩 검수하지 않고 전부 배경으로 바꿔 정리본을 만들었다. "
          "후보는 빨강~주황 비율이 거의 0이라 완숙 딸기가 아니며, 이 정리본은 완숙 딸기의 절단점(pose) 학습에만 쓰기 때문에 "
          "덜 익은 딸기 일부가 함께 빠져도 학습 대상에는 영향이 없다. "
          "train·val·test 모두 같은 기준을 적용했고, 빨강~주황 비율 0.3 이상인 인스턴스는 제외하지 않도록 안전장치를 두었다"
          f"(해당 {st['safety_kept_total']}개).",
          "", "## 한계", "",
          "- 꽃인지 덜 익은 딸기인지 구분하지 않고 후보 전체를 뺐기 때문에, **덜 익은 딸기 일부가 함께 빠졌다**. "
          "후보 무작위 48개를 눈으로 본 결과 약 45%가 덜 익은 딸기였다. "
          "따라서 이 정리본은 분할(모듈 A)·숙도(모듈 B) 평가용 정답으로 쓰면 안 된다.",
          "- 후보 기준(빨강~주황 ≤ 0.3, 면적 ≤ 6,000px, 흰 꽃잎 고리 또는 선명한 노랑)에 걸리지 않은 꽃은 "
          "**정리본에 남아 있을 수 있다** (예: 꽃잎이 떨어진 꽃받침, 아주 큰 꽃).",
          "- 꽃 후보 추출 기준은 학습셋 사진을 보고 정한 것이며, 실제 꽃 개수는 세지 않았다.",
          ""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"-> {out / 'summary.md'}, {out / 'excluded_sample.png'}")


if __name__ == "__main__":
    main()
