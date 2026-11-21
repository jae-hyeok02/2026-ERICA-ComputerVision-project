"""꽃 후보 사람 검수 도구 (OpenCV 창).

  python tools/flower_reviewer.py                 # 이어서 검수 (아직 판정 안 한 첫 후보부터)
  python tools/flower_reviewer.py --only u        # 애매(u)로 표시한 것만 다시 보기
  python tools/flower_reviewer.py --split test    # 특정 split만
  python tools/flower_reviewer.py --win-scale 0.8 # 창이 화면보다 클 때

단축키
  f = 꽃 (라벨에서 제거)      s = 딸기 (유지)      u = 애매 (나중에 다시 보기)
  b = 이전 후보로             c = 윤곽선 켜기/끄기   q / Esc = 저장하고 종료

판정할 때마다 labels/flower_review.csv 에 즉시 저장된다 (임시파일에 쓴 뒤 교체).
원본 이미지/라벨은 읽기만 한다.
"""
import argparse
import csv
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "StrawDI_Db1"
CAND_CSV = ROOT / "labels" / "flower_candidates.csv"
REVIEW_CSV = ROOT / "labels" / "flower_review.csv"
REVIEW_FIELDS = ["split", "image", "inst_id", "decision", "timestamp"]
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}

WIN_W, WIN_H = 1500, 860
HEADER_H = 74
LEFT_W = 860                      # 왼쪽 확대 패널 폭
RIGHT_X = LEFT_W + 10
THUMB_W = WIN_W - RIGHT_X - 10    # 오른쪽 썸네일 폭

DEC_NAME = {"f": "꽃(제거)", "s": "딸기(유지)", "u": "애매"}
DEC_COLOR = {"f": (60, 60, 255), "s": (80, 200, 80), "u": (0, 200, 255)}  # BGR

FONT_PATHS = ["C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf",
              "/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc"]


def load_font(size):
    for p in FONT_PATHS:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return None


def put_texts(canvas, items):
    """items: [(text, (x, y), size, (B,G,R))]. 한글 폰트가 있으면 PIL, 없으면 cv2(ASCII)."""
    if load_font(12) is None:
        for t, (x, y), size, col in items:
            cv2.putText(canvas, t.encode("ascii", "replace").decode(), (x, y + size), cv2.FONT_HERSHEY_SIMPLEX,
                        size / 30, col, 1, cv2.LINE_AA)
        return canvas
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for t, (x, y), size, col in items:
        d.text((x, y), t, font=_font_cache(size), fill=(col[2], col[1], col[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


_FONTS = {}


def _font_cache(size):
    if size not in _FONTS:
        _FONTS[size] = load_font(size)
    return _FONTS[size]


def key_of(r):
    return (r["split"], r["image"], int(r["inst_id"]))


def img_sort_key(r):
    stem = Path(r["image"]).stem
    return (SPLIT_ORDER.get(r["split"], 9), int(stem) if stem.isdigit() else stem, int(r["inst_id"]))


def load_candidates(path):
    with open(path, encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    rows.sort(key=img_sort_key)   # 같은 사진의 후보가 연달아 나오도록
    return rows


def load_review(path):
    rev = {}
    if path.exists():
        with open(path, encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                rev[key_of(r)] = r
    return rev


def save_review(path, rev, order):
    """후보 순서대로 전체를 다시 쓴다 (원자적 교체). 수천 행이라 매번 써도 충분히 빠르다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    pos = {k: i for i, k in enumerate(order)}
    with open(tmp, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=REVIEW_FIELDS)
        w.writeheader()
        for k in sorted(rev, key=lambda k: pos.get(k, 1 << 30)):
            w.writerow({f: rev[k][f] for f in REVIEW_FIELDS})
    os.replace(tmp, path)


class ImageCache:
    def __init__(self):
        self.key, self.img, self.lab = None, None, None

    def get(self, split, name):
        if self.key != (split, name):
            img = cv2.imread(str(DATA / split / "img" / name), cv2.IMREAD_COLOR)
            lab = cv2.imread(str(DATA / split / "label" / name), cv2.IMREAD_UNCHANGED)
            if img is None or lab is None:
                raise FileNotFoundError(f"{split}/{name}")
            self.key, self.img, self.lab = (split, name), img, lab
        return self.img, self.lab


def render(cand, idx, n_total, rev, cache, show_contour, same_img_cands, mode_note):
    split, name, iid = cand["split"], cand["image"], int(cand["inst_id"])
    img, lab = cache.get(split, name)
    H, W = lab.shape
    canvas = np.full((WIN_H, WIN_W, 3), 30, np.uint8)

    # ---- 왼쪽: 넓게 자른 뒤 2~3배 확대 + 얇은 윤곽선 ----
    m = (lab == iid).astype(np.uint8)
    x, y, w, h = int(cand["bbox_x"]), int(cand["bbox_y"]), int(cand["bbox_w"]), int(cand["bbox_h"])
    cx, cy = x + w / 2, y + h / 2
    half = max(max(w, h) * 1.6, 70)
    avail_w, avail_h = LEFT_W - 20, WIN_H - HEADER_H - 20
    # 확대 배율 2~3배 유지: 자를 크기를 패널/배율에 맞춘다
    half = min(half, avail_h / 2 / 2.0)
    x0, y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
    x1, y1 = int(min(cx + half, W)), int(min(cy + half, H))
    crop = img[y0:y1, x0:x1]
    scale = min(3.0, avail_w / crop.shape[1], avail_h / crop.shape[0])
    big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if show_contour:
        cs, _ = cv2.findContours(m[y0:y1, x0:x1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cs = [(c.astype(np.float32) * scale + scale / 2).astype(np.int32) for c in cs]
        cv2.drawContours(big, cs, -1, (255, 255, 0), 1, cv2.LINE_AA)
    oy = HEADER_H + 10 + (avail_h - big.shape[0]) // 2
    ox = 10 + (avail_w - big.shape[1]) // 2
    canvas[oy:oy + big.shape[0], ox:ox + big.shape[1]] = big

    # ---- 오른쪽 위: 원본 전체 썸네일 + 위치 박스 ----
    ts = THUMB_W / W
    thumb = cv2.resize(img, (THUMB_W, int(H * ts)), interpolation=cv2.INTER_AREA)
    for oc in same_img_cands:                     # 같은 사진의 다른 후보(회색/판정색)
        if int(oc["inst_id"]) == iid:
            continue
        d = rev.get(key_of(oc), {}).get("decision")
        col = DEC_COLOR.get(d, (160, 160, 160))
        bx, by, bw, bh = (int(oc[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
        cv2.rectangle(thumb, (int(bx * ts), int(by * ts)), (int((bx + bw) * ts), int((by + bh) * ts)), col, 1)
    pad = 4
    cv2.rectangle(thumb, (int(x * ts) - pad, int(y * ts) - pad), (int((x + w) * ts) + pad, int((y + h) * ts) + pad),
                  (0, 255, 255), 2)
    cv2.rectangle(thumb, (int(x0 * ts), int(y0 * ts)), (int(x1 * ts), int(y1 * ts)), (255, 255, 255), 1)
    ty = HEADER_H + 10
    canvas[ty:ty + thumb.shape[0], RIGHT_X:RIGHT_X + THUMB_W] = thumb

    # ---- 텍스트 ----
    n_done = sum(1 for r in rev.values() if r["decision"] in DEC_NAME)
    cnt = {k: sum(1 for r in rev.values() if r["decision"] == k) for k in DEC_NAME}
    pct = 100.0 * n_done / max(1, n_total)
    cur = rev.get(key_of(cand), {}).get("decision")
    k_in_img = [int(c["inst_id"]) for c in same_img_cands].index(iid) + 1
    bar_w = WIN_W - 20
    cv2.rectangle(canvas, (10, 58), (10 + bar_w, 66), (70, 70, 70), -1)
    cv2.rectangle(canvas, (10, 58), (10 + int(bar_w * pct / 100), 66), (80, 200, 80), -1)
    info_y = ty + thumb.shape[0] + 14
    items = [
        (f"[{idx + 1}/{n_total}]  전체 판정 {n_done}/{n_total} ({pct:.1f}%)   "
         f"꽃 {cnt['f']}  딸기 {cnt['s']}  애매 {cnt['u']}{mode_note}", (12, 6), 22, (255, 255, 255)),
        ("f = 꽃(제거)   s = 딸기(유지)   u = 애매   b = 이전   c = 윤곽선   q = 저장·종료",
         (12, 32), 19, (0, 220, 255)),
        (f"{split} / {name}   인스턴스 #{iid}", (RIGHT_X, info_y), 22, (255, 255, 255)),
        (f"이 사진 후보 {k_in_img}/{len(same_img_cands)}", (RIGHT_X, info_y + 32), 19, (220, 220, 220)),
        (f"면적 {cand['area']}px   원형도 {float(cand['circularity']):.2f}   규칙 {cand.get('rule', '')}",
         (RIGHT_X, info_y + 60), 17, (190, 190, 190)),
        (f"노랑 {float(cand['yellow_ratio']):.2f}   빨강 {float(cand['red_ratio']):.2f}   "
         f"흰링 {float(cand['white_ring_ratio']):.2f}   꽃잎링 {float(cand['petal_ring_ratio']):.2f}",
         (RIGHT_X, info_y + 84), 17, (190, 190, 190)),
        (f"확대 {scale:.1f}배", (RIGHT_X, info_y + 108), 17, (190, 190, 190)),
    ]
    if cur:
        items.append((f"현재 판정: {DEC_NAME[cur]}", (RIGHT_X, info_y + 140), 26, DEC_COLOR[cur]))
    else:
        items.append(("현재 판정: (없음)", (RIGHT_X, info_y + 140), 26, (150, 150, 150)))
    return put_texts(canvas, items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=str(CAND_CSV))
    ap.add_argument("--review", default=str(REVIEW_CSV))
    ap.add_argument("--split", choices=list(SPLIT_ORDER), help="이 split만 검수")
    ap.add_argument("--only", choices=["u", "f", "s"], help="이 판정의 후보만 다시 보기 (예: --only u)")
    ap.add_argument("--start", type=int, help="이 번호(1부터)에서 시작")
    ap.add_argument("--win-scale", type=float, default=1.0, help="창이 화면보다 크면 0.8 등으로 줄이기")
    a = ap.parse_args()

    all_cands = load_candidates(a.candidates)
    review_path = Path(a.review)
    rev = load_review(review_path)
    order = [key_of(c) for c in all_cands]

    cands = all_cands
    if a.split:
        cands = [c for c in cands if c["split"] == a.split]
    if a.only:
        cands = [c for c in cands if rev.get(key_of(c), {}).get("decision") == a.only]
    if not cands:
        print("보여줄 후보가 없습니다.")
        return
    by_img = {}
    for c in all_cands:
        by_img.setdefault((c["split"], c["image"]), []).append(c)

    if a.start:
        idx = min(max(a.start - 1, 0), len(cands) - 1)
    elif a.only:
        idx = 0
    else:
        idx = next((i for i, c in enumerate(cands) if key_of(c) not in rev), None)
        if idx is None:
            print("모든 후보 판정 완료. 다시 보려면 --start N 또는 --only u 를 쓰세요.")
            idx = len(cands) - 1
    mode_note = (f"   [보기: {a.split or ''}{' ' if a.split and a.only else ''}{('판정=' + a.only) if a.only else ''}]"
                 if (a.split or a.only) else "")

    cache = ImageCache()
    show_contour = True
    win = "flower reviewer"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, int(WIN_W * a.win_scale), int(WIN_H * a.win_scale))
    n_total = len(all_cands)
    while True:
        c = cands[idx]
        frame = render(c, idx if not (a.split or a.only) else all_cands.index(c), n_total, rev, cache,
                       show_contour, by_img[(c["split"], c["image"])], mode_note)
        cv2.imshow(win, frame)
        k = -1
        closed = False
        while k == -1:                       # 창을 X로 닫아도 저장하고 끝나도록 짧게 폴링
            k = cv2.waitKey(50)
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                closed = True
                break
        if closed:
            break
        ch = chr(k & 0xFF).lower() if (k & 0xFF) < 128 else ""
        if ch in ("f", "s", "u"):
            rev[key_of(c)] = {"split": c["split"], "image": c["image"], "inst_id": c["inst_id"],
                              "decision": ch, "timestamp": datetime.now().isoformat(timespec="seconds")}
            save_review(review_path, rev, order)
            if idx < len(cands) - 1:
                idx += 1
            else:
                print("마지막 후보까지 판정했습니다.")
        elif ch == "b":
            idx = max(0, idx - 1)
        elif ch == "c":
            show_contour = not show_contour
        elif ch == "q" or k == 27:
            break
    save_review(review_path, rev, order)
    cv2.destroyAllWindows()
    n_done = sum(1 for r in rev.values() if r["decision"] in DEC_NAME)
    print(f"저장: {review_path}  ({n_done}/{n_total} 판정)")


if __name__ == "__main__":
    sys.exit(main())
