"""절단점(K0) 클릭 라벨러 (OpenCV 창).

  python tools/k0_labeler.py                  # 이어서 라벨링 (안 한 첫 딸기부터, 순서: 테스트 → 검증 → 학습)
  python tools/k0_labeler.py --split val      # 특정 split만
  python tools/k0_labeler.py --start 120      # 120번째 딸기부터
  python tools/k0_labeler.py --win-scale 0.8  # 창이 화면보다 클 때

라벨 규칙 (CLAUDE.md)
  K0 = 꽃받침 바로 위 과경(줄기)의 절단점. 과경이 안 보이면 '안 보임'(n)으로 표시하고 억지로 찍지 않는다.
  K1 = 꽃받침 중심 (선택)

조작
  좌클릭 1번째 = K0 (visibility 2)      좌클릭 2번째 = K1 꽃받침 중심 (선택)
  a = 방금 찍은 K0를 애매(1)로 (다시 누르면 2로)
  n = 과경 안 보임 (K0 visibility 0, 이후 클릭은 K1)
  x = 완숙 아님 / 라벨 제외 (바로 저장하고 다음)
  u = 마지막 점 취소     b = 이전 딸기     Enter / Space = 저장하고 다음     q / Esc = 저장하고 종료
  c = 윤곽선 켜기/끄기

저장: labels/k0_labels.csv (저장할 때마다 전체를 임시파일에 쓰고 교체). 좌표는 원본 이미지 픽셀.
빨강 비율 등 계산값은 화면에 보여주지 않는다.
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
CLEAN = ROOT / "dataset" / "StrawDI_Db1_noflower"
TARGETS = ROOT / "labels" / "k0_targets.csv"
LABELS = ROOT / "labels" / "k0_labels.csv"
LABEL_FIELDS = ["split", "image_path", "instance_id", "orig_instance_id", "status",
                "k0_x", "k0_y", "k0_v", "k1_x", "k1_y", "k1_v", "timestamp"]
SPLITS = ["test", "val", "train"]

WIN_W, WIN_H = 1400, 900
HEADER_H = 78
PANEL_W = 1080                       # 왼쪽 확대 패널
SIDE_X = PANEL_W + 10
SIDE_W = WIN_W - SIDE_X - 10
MARGIN_TOP, MARGIN_SIDE, MARGIN_BOTTOM = 1.0, 0.5, 0.2   # 박스 높이/폭 대비 여유

COL_K0 = {2: (0, 0, 255), 1: (0, 200, 255)}   # BGR: 보임=빨강, 애매=주황
COL_K1 = (255, 120, 0)
FONT_PATHS = ["C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
              "/System/Library/Fonts/AppleSDGothicNeo.ttc"]
FONT_PATH = next((p for p in FONT_PATHS if os.path.exists(p)), None)
_FONTS = {}


def put_texts(canvas, items):
    """items: [(text, (x, y), size, (B,G,R))]. 한글 폰트 있으면 PIL, 없으면 cv2(ASCII)."""
    if FONT_PATH is None:
        for t, (x, y), size, col in items:
            cv2.putText(canvas, t.encode("ascii", "replace").decode(), (x, y + size), cv2.FONT_HERSHEY_SIMPLEX,
                        size / 30, col, 1, cv2.LINE_AA)
        return canvas
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for t, (x, y), size, col in items:
        if size not in _FONTS:
            _FONTS[size] = ImageFont.truetype(FONT_PATH, size)
        d.text((x, y), t, font=_FONTS[size], fill=(col[2], col[1], col[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def key_of(r):
    return (r["split"], r["image_path"], int(r["instance_id"]))


def load_csv(p):
    with open(p, encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def save_labels(path, labels, order):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    pos = {k: i for i, k in enumerate(order)}
    with open(tmp, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=LABEL_FIELDS)
        w.writeheader()
        for k in sorted(labels, key=lambda k: pos.get(k, 1 << 30)):
            w.writerow({f: labels[k].get(f, "") for f in LABEL_FIELDS})
    os.replace(tmp, path)


class State:
    """현재 딸기의 작업 상태."""

    def __init__(self, saved=None):
        self.k0 = None          # (x, y) 원본 픽셀
        self.k0_v = None        # 2 / 1 / 0
        self.k1 = None
        self.history = []       # 되돌리기용: 'k0', 'k1', 'n'
        if saved and saved.get("status") == "labeled":
            v = int(saved["k0_v"])
            self.k0_v = v
            self.history.append("n" if v == 0 else "k0")
            if v > 0:
                self.k0 = (float(saved["k0_x"]), float(saved["k0_y"]))
            if saved.get("k1_v") and int(saved["k1_v"]) > 0:
                self.k1 = (float(saved["k1_x"]), float(saved["k1_y"]))
                self.history.append("k1")

    def k0_decided(self):
        return self.k0_v is not None

    def click(self, x, y):
        if not self.k0_decided():
            self.k0, self.k0_v = (x, y), 2
            self.history.append("k0")
            return "K0 찍음"
        if self.k1 is None:
            self.k1 = (x, y)
            self.history.append("k1")
            return "K1 찍음"
        return "점이 다 찼습니다 (u로 취소)"

    def set_unsure(self):
        if self.k0 is not None and self.k0_v in (1, 2):
            self.k0_v = 1 if self.k0_v == 2 else 2
            return "K0 애매(1)" if self.k0_v == 1 else "K0 보임(2)"
        return "먼저 K0를 찍으세요"

    def set_not_visible(self):
        if self.k1 is not None and self.k0 is not None:
            return "K1까지 찍혀 있습니다. u로 취소 후 n"
        if self.k0 is not None:                 # K0를 찍었다가 n → K0 지움
            self.history.remove("k0")
        self.k0, self.k0_v = None, 0
        if "n" not in self.history:
            self.history.append("n")
        return "과경 안 보임 (K0 v=0)"

    def undo(self):
        if not self.history:
            return "취소할 점 없음"
        last = self.history.pop()
        if last == "k1":
            self.k1 = None
        else:
            self.k0, self.k0_v = None, None
        return "마지막 점 취소"

    def to_row(self, t):
        k0x, k0y = (round(self.k0[0], 1), round(self.k0[1], 1)) if self.k0 else (0, 0)
        k1x, k1y, k1v = (round(self.k1[0], 1), round(self.k1[1], 1), 2) if self.k1 else (0, 0, 0)
        return {**{f: t[f] for f in ("split", "image_path", "instance_id", "orig_instance_id")},
                "status": "labeled", "k0_x": k0x, "k0_y": k0y, "k0_v": self.k0_v,
                "k1_x": k1x, "k1_y": k1y, "k1_v": k1v, "timestamp": datetime.now().isoformat(timespec="seconds")}


class Cache:
    def __init__(self):
        self.key = None

    def get(self, t):
        k = (t["split"], t["image_path"])
        if self.key != k:
            name = Path(t["image_path"]).name
            self.img = cv2.imread(str(ROOT / t["image_path"]), cv2.IMREAD_COLOR)
            self.lab = cv2.imread(str(CLEAN / t["split"] / "label" / name), cv2.IMREAD_UNCHANGED)
            if self.img is None or self.lab is None:
                raise FileNotFoundError(t["image_path"])
            self.key = k
        return self.img, self.lab


def view_geometry(t, W, H):
    x1, y1, x2, y2 = (int(t[k]) for k in ("x1", "y1", "x2", "y2"))
    bw, bh = x2 - x1 + 1, y2 - y1 + 1
    cx0 = int(max(0, x1 - MARGIN_SIDE * bw))
    cx1 = int(min(W, x2 + 1 + MARGIN_SIDE * bw))
    cy0 = int(max(0, y1 - MARGIN_TOP * bh))
    cy1 = int(min(H, y2 + 1 + MARGIN_BOTTOM * bh))
    avail_w, avail_h = PANEL_W - 20, WIN_H - HEADER_H - 20
    scale = min(3.0, avail_w / (cx1 - cx0), avail_h / (cy1 - cy0))
    dw, dh = int(round((cx1 - cx0) * scale)), int(round((cy1 - cy0) * scale))
    ox = 10 + (avail_w - dw) // 2
    oy = HEADER_H + 10 + (avail_h - dh) // 2
    return (cx0, cy0, cx1, cy1), scale, (ox, oy), (dw, dh)


def render(t, st, idx, n_vis, labels, targets, cache, show_contour, msg, saved_status):
    img, lab = cache.get(t)
    H, W = lab.shape
    (cx0, cy0, cx1, cy1), scale, (ox, oy), (dw, dh) = view_geometry(t, W, H)
    canvas = np.full((WIN_H, WIN_W, 3), 30, np.uint8)
    big = cv2.resize(img[cy0:cy1, cx0:cx1], (dw, dh), interpolation=cv2.INTER_CUBIC)
    if show_contour:
        m = (lab[cy0:cy1, cx0:cx1] == int(t["instance_id"])).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cs = [(c.astype(np.float32) * scale + scale / 2).astype(np.int32) for c in cs]
        cv2.drawContours(big, cs, -1, (255, 255, 0), 1, cv2.LINE_AA)

    def to_disp(p):
        return int(round((p[0] - cx0 + 0.5) * scale - 0.5)), int(round((p[1] - cy0 + 0.5) * scale - 0.5))

    if st.k0 is not None:
        p = to_disp(st.k0)
        cv2.circle(big, p, 6, COL_K0[st.k0_v], 2, cv2.LINE_AA)
        cv2.circle(big, p, 1, COL_K0[st.k0_v], -1)
    if st.k1 is not None:
        p = to_disp(st.k1)
        cv2.circle(big, p, 6, COL_K1, 2, cv2.LINE_AA)
        cv2.circle(big, p, 1, COL_K1, -1)
    canvas[oy:oy + dh, ox:ox + dw] = big
    if saved_status == "excluded":
        cv2.rectangle(canvas, (ox, oy), (ox + dw - 1, oy + dh - 1), (80, 80, 255), 3)

    # 오른쪽: 원본 썸네일 + 현재 위치 박스
    ts = SIDE_W / W
    thumb = cv2.resize(img, (SIDE_W, int(H * ts)), interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = (int(t[k]) for k in ("x1", "y1", "x2", "y2"))
    cv2.rectangle(thumb, (int(cx0 * ts), int(cy0 * ts)), (int(cx1 * ts), int(cy1 * ts)), (255, 255, 255), 1)
    cv2.rectangle(thumb, (int(x1 * ts) - 3, int(y1 * ts) - 3), (int(x2 * ts) + 3, int(y2 * ts) + 3), (0, 255, 255), 2)
    ty = HEADER_H + 10
    canvas[ty:ty + thumb.shape[0], SIDE_X:SIDE_X + SIDE_W] = thumb

    # 진행률 (split별)
    prog = []
    for sp in SPLITS:
        tot = sum(1 for x in targets if x["split"] == sp)
        done = sum(1 for x in targets if x["split"] == sp and key_of(x) in labels)
        prog.append(f"{sp} {done}/{tot}")
    tkeys = set(map(key_of, targets))
    n_done = sum(1 for k in labels if k in tkeys)
    pct = 100 * n_done / max(1, len(targets))
    bar_w = WIN_W - 20
    cv2.rectangle(canvas, (10, 64), (10 + bar_w, 72), (70, 70, 70), -1)
    cv2.rectangle(canvas, (10, 64), (10 + int(bar_w * pct / 100), 72), (80, 200, 80), -1)

    if st.k0_v is None:
        k0s, k0c = "K0: (클릭)", (180, 180, 180)
    elif st.k0_v == 0:
        k0s, k0c = "K0: 안 보임 (v=0)", (200, 200, 200)
    else:
        k0s, k0c = f"K0: {'보임 (v=2)' if st.k0_v == 2 else '애매 (v=1)'}", COL_K0[st.k0_v]
    k1s = "K1 꽃받침: 찍음" if st.k1 else "K1 꽃받침: (선택)"
    iy = ty + thumb.shape[0] + 14
    saved_txt = {"labeled": "저장됨: 라벨", "excluded": "저장됨: 제외(x)"}.get(saved_status, "저장 안 됨")
    items = [
        (f"[{idx + 1}/{n_vis}]   " + "   ".join(prog) + f"   (전체 {pct:.1f}%)", (12, 4), 22, (255, 255, 255)),
        ("클릭1 = K0 절단점   클릭2 = K1 꽃받침   a = 애매   n = 과경 안 보임   x = 완숙 아님   "
         "u = 취소   b = 이전   Enter/Space = 저장·다음   q = 종료", (12, 34), 17, (0, 220, 255)),
        (f"{t['split']} / {Path(t['image_path']).name}   딸기 #{t['instance_id']}", (SIDE_X, iy), 21, (255, 255, 255)),
        (k0s, (SIDE_X, iy + 36), 24, k0c),
        (k1s, (SIDE_X, iy + 70), 20, COL_K1 if st.k1 else (180, 180, 180)),
        (saved_txt, (SIDE_X, iy + 104), 18, (150, 230, 150) if saved_status else (150, 150, 150)),
        (f"확대 {scale:.1f}배", (SIDE_X, iy + 132), 16, (160, 160, 160)),
        ("K0 = 꽃받침 바로 위 과경", (SIDE_X, iy + 170), 16, (160, 160, 160)),
        ("안 보이면 억지로 찍지 말고 n", (SIDE_X, iy + 192), 16, (160, 160, 160)),
    ]
    if msg:
        items.append((msg, (SIDE_X, iy + 230), 18, (120, 220, 255)))
    return put_texts(canvas, items), ((cx0, cy0), scale, (ox, oy), (dw, dh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default=str(TARGETS))
    ap.add_argument("--labels", default=str(LABELS))
    ap.add_argument("--split", choices=SPLITS)
    ap.add_argument("--start", type=int, help="이 번호(1부터, 화면 [n/N] 기준)에서 시작")
    ap.add_argument("--win-scale", type=float, default=1.0)
    a = ap.parse_args()

    targets = load_csv(a.targets)
    order = [key_of(t) for t in targets]
    lab_path = Path(a.labels)
    labels = {key_of(r): r for r in load_csv(lab_path)} if lab_path.exists() else {}
    vis = [t for t in targets if not a.split or t["split"] == a.split]
    if not vis:
        print("대상이 없습니다.")
        return
    if a.start:
        idx = min(max(a.start - 1, 0), len(vis) - 1)
    else:
        idx = next((i for i, t in enumerate(vis) if key_of(t) not in labels), None)
        if idx is None:
            print("모두 라벨링했습니다. 다시 보려면 --start N")
            idx = len(vis) - 1

    win = "K0 labeler"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(win, int(WIN_W * a.win_scale), int(WIN_H * a.win_scale))
    ui = {"mouse": None, "click": None, "geom": None}

    def on_mouse(ev, x, y, flags, param):
        ui["mouse"] = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            ui["click"] = (x, y)

    cv2.setMouseCallback(win, on_mouse)
    cache = Cache()
    show_contour = True
    cur = None
    st, msg = None, ""
    base, dirty, last_mouse = None, True, None

    def commit(row):
        labels[key_of(vis[idx])] = row
        save_labels(lab_path, labels, order)

    while True:
        t = vis[idx]
        if cur != idx:
            st, msg, cur = State(labels.get(key_of(t))), "", idx
            dirty = True
        if dirty:
            base, ui["geom"] = render(t, st, idx, len(vis), labels, targets, cache, show_contour, msg,
                                      labels.get(key_of(t), {}).get("status"))
            dirty, last_mouse = False, ()          # () = 강제로 다시 표시
        if ui["mouse"] != last_mouse:            # 마우스 십자선만 덧그림 (패널 안에서만)
            last_mouse = ui["mouse"]
            frame = base.copy()
            (_, _), _, (ox, oy), (dw, dh) = ui["geom"]
            if last_mouse and ox <= last_mouse[0] < ox + dw and oy <= last_mouse[1] < oy + dh:
                cv2.line(frame, (last_mouse[0], oy), (last_mouse[0], oy + dh - 1), (200, 200, 200), 1)
                cv2.line(frame, (ox, last_mouse[1]), (ox + dw - 1, last_mouse[1]), (200, 200, 200), 1)
            cv2.imshow(win, frame)
        k = cv2.waitKey(15)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if ui["click"] is not None:
            (cx0, cy0), scale, (ox, oy), (dw, dh) = ui["geom"]
            mx, my = ui["click"]
            ui["click"] = None
            if ox <= mx < ox + dw and oy <= my < oy + dh:
                X = cx0 + (mx - ox + 0.5) / scale - 0.5     # 원본 픽셀 좌표
                Y = cy0 + (my - oy + 0.5) / scale - 0.5
                msg = st.click(X, Y)
                dirty = True
        if k == -1:
            continue
        dirty = True
        ch = chr(k & 0xFF).lower() if (k & 0xFF) < 128 else ""
        if ch == "a":
            msg = st.set_unsure()
        elif ch == "n":
            msg = st.set_not_visible()
        elif ch == "u":
            msg = st.undo()
        elif ch == "c":
            show_contour = not show_contour
        elif ch == "x":
            commit({**{f: t[f] for f in ("split", "image_path", "instance_id", "orig_instance_id")},
                    "status": "excluded", "k0_x": 0, "k0_y": 0, "k0_v": 0, "k1_x": 0, "k1_y": 0, "k1_v": 0,
                    "timestamp": datetime.now().isoformat(timespec="seconds")})
            if idx < len(vis) - 1:
                idx += 1
            else:
                msg = "마지막 딸기입니다"
                cur = None
        elif k in (13, 10, 32):
            if not st.k0_decided():
                msg = "K0를 찍거나 n(안 보임) / x(제외)를 먼저"
                continue
            commit(st.to_row(t))
            if idx < len(vis) - 1:
                idx += 1
            else:
                msg = "마지막 딸기까지 저장했습니다"
        elif ch == "b":
            idx = max(0, idx - 1)
        elif ch == "q" or k == 27:
            if st.k0_decided():
                commit(st.to_row(t))
            break
    cv2.destroyAllWindows()
    n_done = sum(1 for k in labels if k in set(order))
    print(f"저장: {lab_path}  ({n_done}/{len(targets)})")


if __name__ == "__main__":
    sys.exit(main())
