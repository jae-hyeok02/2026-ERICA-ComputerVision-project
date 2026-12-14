"""발표용 '실제 모델 결과' 사진의 공통 디자인 — 시연 영상(eval/w14_demo_video.py)과 똑같이 그린다.

  - 딸기 마스크: 판정 색으로 22% 칠하고 윤곽선 (두께 4·sc)
  - 절단점: 흰 테두리 + 빨강 가로 막대(±40·sc), 흰 원 위 빨강 점
  - 이름표: 판정 색 둥근 상자(불투명 228/255) + 흰 굵은 글씨(맑은 고딕 30·sc).
    절단점이 있으면 점 오른쪽, 없으면 박스 왼쪽 위. 겹치면 아래로 민다
  - sc = 긴 변 / 1920 (시연 영상과 같은 글씨 비율)

색·배치는 w14_demo_video.py 의 COL·그리기 부분과 같게 유지한다 (그쪽을 바꾸면 여기도 같이).
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COL = {"cut": (215, 38, 61), "hold": (240, 150, 20), "wait": (46, 125, 50), "later": (142, 84, 196),
       "unsure": (120, 120, 120)}   # RGB — w14_demo_video.py 와 같음


def font(size, bold=True):
    return ImageFont.truetype("malgunbd.ttf" if bold else "malgun.ttf", size)


def render(rgb, items):
    """rgb: (H,W,3) uint8 RGB. items: dict 목록 — col(COL 키), text, mask(bool HxW 또는 None),
    box(x1,y1,x2,y2), k0((x,y) 또는 None: 절단점 막대를 그림). 그린 RGB 배열을 돌려준다."""
    H, W = rgb.shape[:2]
    sc = max(W, H) / 1920
    over = rgb.copy()
    for q in items:
        if q.get("mask") is not None:
            over[q["mask"]] = COL[q["col"]]
    rgb = cv2.addWeighted(over, 0.22, rgb, 0.78, 0)
    for q in items:
        if q.get("mask") is not None:
            cs, _ = cv2.findContours(q["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, cs, -1, COL[q["col"]], max(2, int(4 * sc)), cv2.LINE_AA)
    for q in items:
        if q.get("k0") is not None:
            p = tuple(int(round(v)) for v in q["k0"])
            L = int(40 * sc)
            cv2.line(rgb, (p[0] - L, p[1]), (p[0] + L, p[1]), (255, 255, 255), int(11 * sc), cv2.LINE_AA)
            cv2.line(rgb, (p[0] - L, p[1]), (p[0] + L, p[1]), COL["cut"], int(6 * sc), cv2.LINE_AA)
            cv2.circle(rgb, p, int(14 * sc), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(rgb, p, int(9 * sc), COL["cut"], -1, cv2.LINE_AA)
    im = Image.fromarray(rgb)
    dr = ImageDraw.Draw(im, "RGBA")
    f_lab = font(int(30 * sc))
    placed = []
    for q in sorted(items, key=lambda q: q.get("k0") is None):
        txt = q["text"]
        if q.get("k0") is not None:
            x, y = q["k0"][0] + 54 * sc, q["k0"][1] - 22 * sc
        else:
            x, y = q["box"][0], q["box"][1] - 50 * sc
        w = dr.textlength(txt, font=f_lab)
        hh = 44 * sc
        x, y = min(max(8, x), W - w - 30), min(max(8 * sc, y), H - 54 * sc)
        for _ in range(8):                                                       # 겹치면 아래로 민다
            rr = (x - 9, y - 3, x + w + 11, y + hh)
            hit = next((p for p in placed if rr[0] < p[2] and p[0] < rr[2] and rr[1] < p[3] and p[1] < rr[3]), None)
            if hit is None:
                break
            y = hit[3] + 4
        rr = (x - 9, y - 3, x + w + 11, y + hh)
        placed.append(rr)
        dr.rounded_rectangle(rr, int(9 * sc), fill=COL[q["col"]] + (228,))
        dr.text((x, y), txt, font=f_lab, fill=(255, 255, 255))
    return np.asarray(im)
