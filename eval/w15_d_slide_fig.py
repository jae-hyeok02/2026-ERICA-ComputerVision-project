"""15주차 최종 발표 모듈 D 첫 장(15페이지) 오른쪽 사진: 실제 수확 판단 결과(가시율 단계 포함)를 시연 영상 디자인으로.

modules/e_harvest.py 의 HarvestPipeline 기본값 그대로 (A → 거르기 0.37 → D 가시율 < 65% '나중에' → B → C 0.92).
이름표 문구·색은 시연 영상과 같음 (eval/fig_style.py, w14_demo_video.py 의 TXT):
  수확 n · 절단점 / 나중에 · 가시율 xx% / 보류 · 줄기 안 보임 / 보류 · 숙도 판단 불가 / 기다림 · 미숙·부분숙. 거르기에서 버린 것은 안 그림.
테스트 사진은 그림용으로만 쓴다 (채점 아님, 기준값은 바꾸지 않음).

  python eval/w15_d_slide_fig.py 1251 --zoom 0.8   → results/week15/d_result_1251.png (1600×1000)
  --prefix e_result --focus all : 모듈 E 장용 (딸기 전체가 들어가게 자름). 2026-12-13: e_result_1633 (--zoom 0.62), 실패 예 e_fail_2651 (--prefix e_fail)
  --restored : '나중에' 딸기만 확대해 U-Net 이 되살린 전체 모양을 점선(같은 보라)으로 더 그림 → d_restored_1251.png
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from modules import e_harvest as E  # noqa: E402
import fig_style as S  # noqa: E402

W, H = 1600, 1000
TXT = {"stem_hidden": "보류 · 줄기 안 보임", "partial": "기다림 · 부분숙", "unripe": "기다림 · 미숙"}
COLKEY = {"harvest": "cut", "later": "later", "hold": "hold", "wait": "wait"}


def label(d):
    if d.decision == "harvest":
        return f"수확 {d.order + 1} · 절단점"
    if d.decision == "later":
        return f"나중에 · 가시율 {d.visibility * 100:.0f}%"
    if d.decision == "hold":
        return TXT["stem_hidden"] if d.reason == "stem_hidden" else "보류 · 숙도 판단 불가"
    return TXT.get(d.reason, "기다림 · " + d.reason)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--zoom", type=float, default=1.0, help="사진 가로의 몇 배를 잘라 쓸지")
    ap.add_argument("--split", default="test")
    ap.add_argument("--restored", action="store_true")
    ap.add_argument("--prefix", default="d_result", help="출력 파일 앞부분 (모듈 E 장은 e_result)")
    ap.add_argument("--focus", default="later", choices=["later", "all"], help="자르기 기준: '나중에' 딸기 / 그림에 나오는 딸기 전체")
    a = ap.parse_args()
    img = cv2.imread(str(ROOT / f"dataset/StrawDI_Db1/{a.split}/img/{a.name}.png"))
    h0, w0 = img.shape[:2]
    hp = E.HarvestPipeline()
    ds, ms = hp.decide(img)
    ds = [d for d in ds if d.decision != "ignore"]
    if a.restored:
        return restored(a.name, img, ds, ms, hp)
    for d in ds:
        print(f"{d.decision:8s} {d.reason:14s} 가시율 {d.visibility:.2f}  {label(d)}")

    # 1.6:1 자르기: '나중에' 딸기(없으면 전체)가 들어가게. 세로는 '나중에' 딸기 위 여백(이름표 자리)부터
    key = ([d for d in ds if d.decision == "later"] if a.focus == "later" else []) or ds
    x1 = min(d.box[0] for d in key); x2 = max(d.box[2] for d in key)
    y1 = min(d.box[1] for d in key)
    cw = int(round(min(w0, w0 * a.zoom)))
    ch = int(round(cw / (W / H)))
    if ch > h0:
        ch = h0; cw = int(round(ch * W / H))
    x0 = int(np.clip((x1 + x2) / 2 - cw / 2, 0, w0 - cw))
    y2 = max(d.box[3] for d in key)
    y0 = int(np.clip(y1 - 0.12 * ch if a.focus == "later" else (y1 + y2) / 2 - ch / 2, 0, h0 - ch))
    s = W / cw
    base = cv2.cvtColor(cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    T = lambda p: ((float(p[0]) - x0) * s, (float(p[1]) - y0) * s)  # noqa: E731
    items = []
    for d in ds:
        mm = cv2.resize(ms[d.det][y0:y0 + ch, x0:x0 + cw].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        if not mm.any():
            continue
        items.append(dict(col=COLKEY[d.decision], text=label(d), mask=mm, box=(*T(d.box[:2]), *T(d.box[2:])),
                          k0=T(d.k0) if d.decision == "harvest" else None))
    out = ROOT / f"results/week15/{a.prefix}_{a.name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(S.render(base, items)).save(out)
    print("saved", out, f"crop x {x0}~{x0 + cw} y {y0}~{y0 + ch} of {w0}x{h0}")


def restored(name, img, ds, ms, hp):
    """'나중에' 딸기 확대: 보이는 부분(칠 + 실선) + U-Net 이 되살린 전체 모양(점선). 둘 다 시연 영상의 '나중에' 보라."""
    h0, w0 = img.shape[:2]
    lat = [d for d in ds if d.decision == "later"]
    full = hp.AN.predict(hp.unet, [ms[d.det] for d in lat], E.D_WIN)      # modules/e_harvest.visibility 와 같은 호출
    ys, xs = np.nonzero(np.any(np.stack(full), 0))
    bw, bh = xs.max() - xs.min(), ys.max() - ys.min()
    ch = int(max(bh * 2.2, bw * 2.2 / (W / H)))
    cw = int(round(ch * W / H))
    x0 = int(np.clip((xs.min() + xs.max()) / 2 - cw / 2, 0, max(0, w0 - cw)))
    y0 = int(np.clip((ys.min() + ys.max()) / 2 - ch / 2 + 0.08 * ch, 0, max(0, h0 - ch)))
    s = W / cw
    base = cv2.cvtColor(cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    rs = lambda m: cv2.resize(m[y0:y0 + ch, x0:x0 + cw].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0  # noqa: E731
    items = []
    for d in lat:
        mm = rs(ms[d.det])
        yy, xx = np.nonzero(mm)
        items.append(dict(col="later", text=label(d), mask=mm, box=(xx.min(), yy.min(), xx.max(), yy.max()), k0=None))
    rgb = S.render(base, items).copy()
    sc = max(W, H) / 1920
    for f in full:                                             # 되살린 전체 모양: 흰 테두리 + 보라 점선
        cs, _ = cv2.findContours(rs(f).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            pts = c[:, 0, :]
            step = max(1, int(14 * sc))
            for i in range(0, len(pts) - step, 2 * step):
                seg = pts[i:i + step + 1].reshape(-1, 1, 2)
                cv2.polylines(rgb, [seg], False, (255, 255, 255), int(9 * sc), cv2.LINE_AA)
                cv2.polylines(rgb, [seg], False, S.COL["later"], int(5 * sc), cv2.LINE_AA)
    out = ROOT / f"results/week15/d_restored_{name}.png"
    Image.fromarray(rgb).save(out)
    for d, f in zip(lat, full):
        print(f"가시율 {d.visibility:.3f} = 보이는 {ms[d.det].sum()} px / 되살린 {f.sum()} px")
    print("saved", out, f"crop x {x0}~{x0 + cw} y {y0}~{y0 + ch}")


if __name__ == "__main__":
    main()
