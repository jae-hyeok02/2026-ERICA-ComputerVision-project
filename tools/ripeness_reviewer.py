"""숙도 정답 사람 검수 도구 (OpenCV 창) — 블라인드 판정.

  python tools/ripeness_reviewer.py --reviewer 강재혁        # 이어서 (안 한 첫 딸기부터)
  python tools/ripeness_reviewer.py --reviewer 강재혁 --start 40
  python tools/ripeness_reviewer.py --reviewer 강재혁 --win-scale 0.8   # 창이 화면보다 클 때

대상: labels/ripeness_review_sample.csv (tools/make_ripeness_review_sample.py)
저장: labels/ripeness_review_<검수자>.csv (판정할 때마다 바로 저장, 이어서 할 수 있음)
화면에는 Claude 판정·규칙 계산값(익은 색 %)·표본 묶음을 보여 주지 않는다.

판정 기준 (labels/week11/ripeness_rubric.md 와 같음)
  익은 색 = 빨강·주황·분홍(옅은 분홍·살구빛 포함) / 안 익은 색 = 흰색·크림·연노랑·노랑·연두·초록
  보이는 과실 면적 중 익은 색 비율: 30% 미만 미숙 / 30~80% 부분숙 / 80% 이상 완숙
  완숙과 부분숙 경계: 꽃받침 아래 흰/노란 띠의 세로 폭이 보이는 과실 높이의 1/5 이하면 완숙
  미숙과 부분숙 경계: 물든 부분이 보이는 면적의 1/3 에 못 미치면 미숙 (끝만 주황이면 미숙)
  판단 불가(x): 갈변·말라 쪼그라듦(상함), 노출 과다·너무 흐려 색을 읽을 수 없음
  가려진 부분은 추측하지 않는다. 반사광·그늘은 색이 아니므로 주변 색으로 본다.

조작
  1 = 미숙   2 = 부분숙   3 = 완숙   x = 판단 불가   (누르면 저장하고 다음)
  b = 이전   n = 다음(이미 판정한 것만)   c = 오른쪽 사진 윤곽 켜기/끄기   q / Esc = 종료
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from k0_labeler import put_texts  # noqa: E402  (한글 표시)

SAMPLE = ROOT / "labels" / "ripeness_review_sample.csv"
DATA = ROOT / "dataset" / "StrawDI_Db1"
FIELDS = ["order", "image_path", "instance_id", "repeat", "reviewer", "human", "seconds", "timestamp"]
TILE = 560                           # 두 사진 크기 (변경 없음)
HEADER_H = 78
LABEL_H = 24                         # 사진 위 작은 제목 줄
TILE_Y = HEADER_H + LABEL_H
SIDE_X = 2 * TILE + 30               # 오른쪽 패널 (원본 썸네일 + 상태)
SIDE_W = 300
RUBRIC_Y = TILE_Y + TILE + 12
WIN_W, WIN_H = SIDE_X + SIDE_W + 10, RUBRIC_Y + 4 * 24 + 14
BG = 30
JUDGE_COL = {"1": (80, 200, 80), "2": (0, 165, 255), "3": (60, 60, 235), "x": (190, 190, 190)}   # BGR
NAMES = {"1": "미숙", "2": "부분숙", "3": "완숙", "x": "판단 불가"}
RUBRIC = [
    "익은 색 = 빨강 · 주황 · 분홍(옅은 분홍 · 살구빛 포함)    안 익은 색 = 흰색 · 크림 · 연노랑 · 노랑 · 연두 · 초록",
    "보이는 과실 면적 중 익은 색:  30% 미만 → 1 미숙   |   30~80% → 2 부분숙   |   80% 이상 → 3 완숙",
    "2 vs 3: 꽃받침 아래 흰/노란 띠가 보이는 과실 높이의 1/5 이하면 3     1 vs 2: 물든 부분이 1/3 미만이면 1 (끝만 주황 = 1)",
    "x 판단 불가: 갈변·말라 쪼그라듦, 노출 과다·너무 흐림.   가려진 부분은 추측하지 않고, 반사광·그늘은 주변 색으로 본다",
]


def load_csv(p):
    with open(p, encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def save(path, done):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=FIELDS)
        w.writeheader()
        for k in sorted(done):
            w.writerow(done[k])
    os.replace(tmp, path)


def tiles(img, mask, contour_right=True):
    """export_ripeness_test.py(11주차)와 같은 범위로 잘라 TILE 크기로 확대. 왼쪽: 마스크 밖 어둡게, 오른쪽: 원래 색."""
    ys, xs = np.nonzero(mask)
    s = int(max(np.ptp(xs), np.ptp(ys)) * 0.65) + 12
    cx, cy = int(xs.mean()), int(ys.mean())
    a, b = max(0, cx - s), max(0, cy - s)
    crop, mm = img[b:cy + s, a:cx + s].copy(), mask[b:cy + s, a:cx + s].astype(np.uint8)
    h, w = crop.shape[:2]
    sc = TILE / max(h, w)
    size = (max(1, int(round(w * sc))), max(1, int(round(h * sc))))
    raw = cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC)
    m = cv2.resize(mm, size, interpolation=cv2.INTER_NEAREST)
    dim = np.where(m[..., None].astype(bool), raw, (raw * 0.3).astype(np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(dim, cs, -1, (255, 255, 0), 1, cv2.LINE_AA)
    right = raw.copy()
    if contour_right:
        cv2.drawContours(right, cs, -1, (255, 255, 0), 1, cv2.LINE_AA)
    out = []
    for t in (dim, right):
        c = np.full((TILE, TILE, 3), BG, np.uint8)
        y0, x0 = (TILE - t.shape[0]) // 2, (TILE - t.shape[1]) // 2
        c[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] = t
        out.append(c)
    return out[0], out[1], (a, b, min(img.shape[1], cx + s), min(img.shape[0], cy + s))


def render(item, idx, n, done, cache, contour_right, msg):
    """K0 라벨러(tools/k0_labeler.py)와 같은 스타일: 어두운 배경, 흰 진행 줄 + 노란 키 안내 + 진행 막대, 오른쪽 썸네일 패널.
    파일 이름·딸기 번호는 보여 주지 않는다 (반복 표본을 알아보지 않도록)."""
    key = item["image_path"]
    if key not in cache:
        cache.clear()
        name = Path(key).name
        lab = cv2.imread(str(DATA / "test" / "label" / name), cv2.IMREAD_UNCHANGED)
        cache[key] = (cv2.imread(str(ROOT / key)), lab[..., 0] if lab.ndim == 3 else lab)
    img, lab = cache[key]
    mask = lab == int(item["instance_id"])
    left, right, (cx0, cy0, cx1, cy1) = tiles(img, mask, contour_right)
    canvas = np.full((WIN_H, WIN_W, 3), BG, np.uint8)
    canvas[TILE_Y:TILE_Y + TILE, 10:10 + TILE] = left
    canvas[TILE_Y:TILE_Y + TILE, 20 + TILE:20 + 2 * TILE] = right

    # 진행 막대
    n_done = len(done)
    pct = 100 * n_done / max(1, n)
    bar_w = WIN_W - 20
    cv2.rectangle(canvas, (10, 64), (10 + bar_w, 72), (70, 70, 70), -1)
    cv2.rectangle(canvas, (10, 64), (10 + int(bar_w * pct / 100), 72), (80, 200, 80), -1)

    # 오른쪽: 원본 썸네일 + 지금 보는 범위(흰 박스) + 딸기(노란 박스)
    H, W = lab.shape
    ts = SIDE_W / W
    thumb = cv2.resize(img, (SIDE_W, int(H * ts)), interpolation=cv2.INTER_AREA)
    ys, xs = np.nonzero(mask)
    cv2.rectangle(thumb, (int(cx0 * ts), int(cy0 * ts)), (int(cx1 * ts), int(cy1 * ts)), (255, 255, 255), 1)
    cv2.rectangle(thumb, (int(xs.min() * ts) - 3, int(ys.min() * ts) - 3), (int(xs.max() * ts) + 3, int(ys.max() * ts) + 3),
                  (0, 255, 255), 2)
    ty = HEADER_H + 10
    canvas[ty:ty + thumb.shape[0], SIDE_X:SIDE_X + SIDE_W] = thumb

    prev = done.get(int(item["order"]), {}).get("human")
    iy = ty + thumb.shape[0] + 14
    txt = [
        (f"[{idx + 1}/{n}]   판정 완료 {n_done}/{n}   (전체 {pct:.1f}%)", (12, 4), 22, (255, 255, 255)),
        ("1 = 미숙   2 = 부분숙   3 = 완숙   x = 판단 불가   (누르면 저장·다음)      "
         "b = 이전   n = 다음   c = 오른쪽 윤곽   q = 종료", (12, 34), 17, (0, 220, 255)),
        ("판정 대상 — 마스크 밖은 어둡게", (12, HEADER_H), 16, (160, 160, 160)),
        ("원래 사진 — 주변 맥락", (22 + TILE, HEADER_H), 16, (160, 160, 160)),
        ("노란 박스 = 판정할 딸기", (SIDE_X, iy), 18, (255, 255, 255)),
        ("판정: " + (NAMES[prev] if prev else "(키 입력)"), (SIDE_X, iy + 36), 24,
         JUDGE_COL[prev] if prev else (180, 180, 180)),
        ("저장됨 (다시 누르면 바뀜)" if prev else "저장 안 됨", (SIDE_X, iy + 72), 18,
         (150, 230, 150) if prev else (150, 150, 150)),
        ("1 미숙   30% 미만", (SIDE_X, iy + 112), 17, JUDGE_COL["1"]),
        ("2 부분숙  30~80%", (SIDE_X, iy + 136), 17, JUDGE_COL["2"]),
        ("3 완숙   80% 이상", (SIDE_X, iy + 160), 17, JUDGE_COL["3"]),
        ("x 판단 불가", (SIDE_X, iy + 184), 17, JUDGE_COL["x"]),
        ("(보이는 과실 중 익은 색 비율)", (SIDE_X, iy + 210), 15, (160, 160, 160)),
    ]
    y = RUBRIC_Y
    for line in RUBRIC:
        txt.append((line, (12, y), 16, (175, 175, 175)))
        y += 24
    if msg:
        txt.append((msg, (SIDE_X, iy + 246), 18, (120, 220, 255)))
    return put_texts(canvas, txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviewer", required=True, help="검수자 이름 (저장 파일 이름에 씀)")
    ap.add_argument("--start", type=int, help="이 번호(1부터)에서 시작")
    ap.add_argument("--win-scale", type=float, default=1.0)
    a = ap.parse_args()
    items = load_csv(SAMPLE)
    out = ROOT / "labels" / f"ripeness_review_{a.reviewer}.csv"
    done = {int(r["order"]): r for r in load_csv(out)} if out.exists() else {}
    if a.start:
        idx = min(max(a.start - 1, 0), len(items) - 1)
    else:
        idx = next((i for i, it in enumerate(items) if int(it["order"]) not in done), None)
        if idx is None:
            print("모두 판정했습니다. 다시 보려면 --start N")
            idx = len(items) - 1

    win = "ripeness review"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(win, int(WIN_W * a.win_scale), int(WIN_H * a.win_scale))
    cache, contour_right, msg, cur, t0, frame = {}, True, "", None, time.time(), None
    while True:
        if cur != idx or frame is None:
            frame = render(items[idx], idx, len(items), done, cache, contour_right, msg)
            if cur != idx:
                t0 = time.time()
            cur = idx
            cv2.imshow(win, frame)
        k = cv2.waitKey(30)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if k == -1:
            continue
        ch = chr(k & 0xFF).lower() if (k & 0xFF) < 128 else ""
        msg, frame = "", None
        if ch in ("1", "2", "3", "x"):
            it = items[idx]
            done[int(it["order"])] = dict(order=it["order"], image_path=it["image_path"], instance_id=it["instance_id"],
                                          repeat=it["repeat"], reviewer=a.reviewer, human=ch,
                                          seconds=round(time.time() - t0, 1),
                                          timestamp=datetime.now().isoformat(timespec="seconds"))
            save(out, done)
            if idx < len(items) - 1:
                idx += 1
            else:
                msg = "마지막까지 판정했습니다. q 로 종료"
        elif ch == "b":
            idx = max(0, idx - 1)
        elif ch == "n":
            if int(items[idx]["order"]) in done and idx < len(items) - 1:
                idx += 1
            else:
                msg = "먼저 판정해 주세요 (1/2/3/x)"
        elif ch == "c":
            contour_right = not contour_right
        elif ch == "q" or k == 27:
            break
    cv2.destroyAllWindows()
    print(f"저장: {out}  ({len(done)}/{len(items)})")


if __name__ == "__main__":
    sys.exit(main())
