"""14주차 시연 영상: A 분할 + 추적 → 거르기 → D 가시율(< 60% 나중에) → B 숙도 → (완숙만) C 절단점 → 수확 순서. 기준값은 전부 기존 값 그대로.

  python eval/w14_demo_video.py --source <영상> --segments 226-231 235-240 --out runs/w14_demo/demo
  → <out>.mp4 (원본 해상도·fps, H.264) · <out>.gif (1280×720 · 초당 10장, 11주차 발표 GIF 와 같은 형식) · <out>.json (결정 개수)

- 13주차 eval/w13_cut_demo_video.py 와 같은 방식에 14주차 판단을 더했다:
  - 숙도: ByteTrack ID마다 지금까지의 익은 색 비율 중앙값 (modules/view_fusion.py, 5장 미만 '확인 중')
  - 절단점: 최근 9장의 K0 신뢰도·딸기 박스 안 상대좌표 중앙값 (미래 프레임은 쓰지 않음 → 실시간과 같은 조건)
  - **가시율(14주차)**: 최근 9장의 U-Net 가시율 중앙값 < E.VIS_MIN(지금 65%) → '나중에' (modules/e_harvest.py 와 같은 기준·같은 U-Net)
  - **수확 순서(14주차)**: 한 화면에서 수확할 딸기를 가시율 높은 순으로 1, 2, … 번
- 구간이 여럿이면 이어 붙인다. 구간마다 추적·합치기를 새로 시작한다.
- 정답이 없는 영상이라 점수를 내지 않는다. 결정 개수만 저장한다.
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from modules import b_ripeness as B  # noqa: E402
from modules import gate as G  # noqa: E402
from modules import view_fusion as V  # noqa: E402
from modules import e_harvest as E  # noqa: E402
from modules.stem_recheck import StemRecheck  # noqa: E402

WIN = 9                       # 절단점·신뢰도·가시율을 합칠 최근 프레임 수 (보기용 — 판정 기준값 아님)
COL = {"cut": (215, 38, 61), "hold": (240, 150, 20), "wait": (46, 125, 50), "later": (142, 84, 196), "unsure": (120, 120, 120)}   # RGB
TXT = {"hold": "보류 · 줄기 안 보임", "unknown": "보류 · 숙도 판단 불가", "partial": "기다림 · 부분숙", "unripe": "기다림 · 미숙", "unsure": "확인 중"}
GIF_W, GIF_FPS = 1280, 10


def font(size, bold=True):
    return ImageFont.truetype("malgunbd.ttf" if bold else "malgun.ttf", size)


def mmss(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


def in_ignore(box, ign):
    if ign is None:
        return False
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return ign[0] <= cx <= ign[2] and ign[1] <= cy <= ign[3]


def run_segment(cap, fps, t0s, t1s, seg, cp, unet, AN, conf_min, k0_thr, emit, stats, label, source_name, ign=None, out_size=None, recheck=False):
    fusion = V.TrackFusion()
    sr = StemRecheck(k0_thr, win=WIN, k_min=WIN)       # baseline = 원래 규칙(최근 9장 중앙값), recheck = 다시 보기 (modules/stem_recheck.py)
    vhist = defaultdict(lambda: deque(maxlen=WIN))
    W, H = int(cap.get(3)), int(cap.get(4))
    sc = max(W, H) / 1920                     # 세로 영상(쇼츠)도 글씨 크기가 같도록 긴 변 기준 (가로 영상은 W / 1920 과 같음)
    f_lab, f_bar, f_small = font(int(30 * sc)), font(int(32 * sc)), font(int(24 * sc), False)
    cap.set(cv2.CAP_PROP_POS_MSEC, t0s * 1000)
    first = True
    while True:
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        ok, img = cap.read()
        if not ok or t > t1s:
            break
        tm = time.perf_counter()
        res = seg.track(img, persist=not first, tracker="bytetrack.yaml", imgsz=E.A_IMGSZ, conf=E.A_CONF_FLOOR, retina_masks=True, verbose=False)[0]
        first = False
        items = []
        if res.masks is not None and res.boxes.id is not None:
            masks = [m.astype(bool) for m in res.masks.data.cpu().numpy()]
            keep = [(m, c, tid) for m, c, tid in zip(masks, res.boxes.conf.cpu().tolist(), res.boxes.id.int().cpu().tolist())
                    if m.any() and G.check(m, c, conf_min=conf_min).decision != "reject" and not in_ignore(E.mask_box(m), ign)]
            stats["ignored_logo"] += sum(1 for m in masks if m.any() and in_ignore(E.mask_box(m), ign))
            vis = E.visibility(unet, AN, [m for m, _, _ in keep])
            for (m, c, tid), v in zip(keep, vis):
                vhist[tid].append(v)
                vmed = float(np.median(vhist[tid]))
                r = B.judge(img, m)
                fusion.add(tid, 0, r)
                st = fusion.decide(tid)
                box = E.mask_box(m)
                k0, kc = None, float("nan")
                if vmed < E.VIS_MIN:
                    dec, key = "later", "later"
                else:
                    if st["stage"] == "ripe" and not st["uncertain"]:
                        p = E.crop_pose_predict(cp, img, box)
                        bw, bh = box[2] - box[0], box[3] - box[1]
                        rel = None if p["k0"] is None else ((p["k0"][0] - box[0]) / bw, (p["k0"][1] - box[1]) / bh)
                        sr.add(tid, p["k0_conf"], rel)
                        kc = float(np.median([h[0] for h in sr.recent[tid]]))
                        pt = sr.decide(tid, "recheck" if recheck else "baseline")
                        if pt is not None:
                            k0 = (box[0] + pt[0] * bw, box[1] + pt[1] * bh)
                    if st["uncertain"]:
                        dec, key = ("hold", "unknown") if st["stage"] == "unknown" and st["n_seen"] >= V.MIN_FRAMES else ("unsure", "unsure")
                    elif st["stage"] == "ripe":
                        dec, key = ("cut", "cut") if k0 is not None else ("hold", "hold")
                    else:
                        dec, key = ("hold", "unknown") if st["stage"] == "unknown" else ("wait", st["stage"])
                items.append(dict(m=m, box=box, dec=dec, key=key, k0=k0, kc=kc, vis=vmed, tid=tid))
                stats["by_key"][key] += 1
                stats["tracks"][(label, tid)][key] += 1
        stats["ms"].append(1000 * (time.perf_counter() - tm))
        cuts = sorted([q for q in items if q["dec"] == "cut"], key=lambda q: -q["vis"])          # 수확 순서 = 가시율 높은 순
        for n, q in enumerate(cuts):
            q["order"] = n + 1
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        over = rgb.copy()
        for q in items:
            over[q["m"]] = COL[q["dec"]]
        rgb = cv2.addWeighted(over, 0.22, rgb, 0.78, 0)
        for q in items:
            cs, _h = cv2.findContours(q["m"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, cs, -1, COL[q["dec"]], max(2, int(4 * sc)), cv2.LINE_AA)
        for q in cuts:
            p = tuple(int(round(v)) for v in q["k0"])
            L = int(40 * sc)
            cv2.line(rgb, (p[0] - L, p[1]), (p[0] + L, p[1]), (255, 255, 255), int(11 * sc), cv2.LINE_AA)
            cv2.line(rgb, (p[0] - L, p[1]), (p[0] + L, p[1]), COL["cut"], int(6 * sc), cv2.LINE_AA)
            cv2.circle(rgb, p, int(14 * sc), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(rgb, p, int(9 * sc), COL["cut"], -1, cv2.LINE_AA)
        im = Image.fromarray(rgb)
        dr = ImageDraw.Draw(im, "RGBA")
        placed = []
        for q in sorted(items, key=lambda q: (q["k0"] is None, q.get("order", 99))):
            if q["key"] == "cut":
                txt = f"수확 {q['order']} · 절단점"
            elif q["key"] == "later":
                txt = f"나중에 · 가시율 {q['vis'] * 100:.0f}%"
            else:
                txt = TXT[q["key"]]
            x, y = (q["k0"][0] + 54 * sc, q["k0"][1] - 22 * sc) if q["k0"] is not None else (q["box"][0], q["box"][1] - 50 * sc)
            w = dr.textlength(txt, font=f_lab)
            hh = 44 * sc
            x, y = min(max(8, x), W - w - 30), min(max(8 * sc, y), H - 54 * sc)
            for _ in range(8):                                                                    # 겹치면 아래로 민다
                rr = (x - 9, y - 3, x + w + 11, y + hh)
                hit = next((p for p in placed if rr[0] < p[2] and p[0] < rr[2] and rr[1] < p[3] and p[1] < rr[3]), None)
                if hit is None:
                    break
                y = hit[3] + 4
            rr = (x - 9, y - 3, x + w + 11, y + hh)
            placed.append(rr)
            dr.rounded_rectangle(rr, int(9 * sc), fill=COL[q["dec"]] + (228,))
            dr.text((x, y), txt, font=f_lab, fill=(255, 255, 255))
        # 영상 위·아래 안내 띠(제목·출처·구간 글)는 넣지 않는다 (2026-12-06 사용자 지시) — 출처·설명은 슬라이드에 적는다
        fr = np.asarray(im)
        emit(cv2.resize(fr, out_size, interpolation=cv2.INTER_AREA) if out_size else fr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--segments", nargs="+", required=True, help="초 단위 구간, 예: 226-231 235-240")
    ap.add_argument("--out", required=True, help="확장자 없는 경로")
    ap.add_argument("--title", default="놀라운 스마트 딸기 재배 과정")
    ap.add_argument("--ignore-box", help="이 영역(원본 픽셀 x1,y1,x2,y2) 안에 중심이 있는 검출은 뺀다 — 영상 워터마크용")
    ap.add_argument("--width", type=int, default=1280, help="mp4 가로 크기 (파일 크기를 줄이려고 원본보다 작게)")
    ap.add_argument("--recheck", action="store_true", help="줄기 다시 보기: 같은 딸기에서 줄기를 0.3초(9장) 이상 확인했으면 지금 가려져도 수확 유지")
    ap.add_argument("--gif-width", type=int, default=GIF_W, help="GIF 가로 크기 (세로 쇼츠는 540 정도)")
    a = ap.parse_args()
    ign = None if not a.ignore_box else tuple(float(v) for v in a.ignore_box.split(","))
    sys.stdout.reconfigure(encoding="utf-8")
    from ultralytics import YOLO
    cp_w, k0_thr = E.load_c_config()
    cp = YOLO(str(cp_w))
    unet, AN = E.load_unet()
    conf_min = G.load_conf_threshold()
    cap = cv2.VideoCapture(a.source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    osz = (a.width, int(round(H * a.width / W))) if a.width and a.width < W else None
    vw = cv2.VideoWriter(str(out.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"avc1"), fps, osz or (W, H))
    assert vw.isOpened(), "H.264 VideoWriter 를 열 수 없다"
    gif, n = [], [0]
    gw = a.gif_width
    gh = int(round(H * gw / W))
    step = max(1, int(round(fps / GIF_FPS)))

    def emit(frame_rgb):
        vw.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        if n[0] % step == 0:
            gif.append(Image.fromarray(cv2.resize(frame_rgb, (gw, gh), interpolation=cv2.INTER_AREA)))
        n[0] += 1
    stats = dict(by_key=Counter(), tracks=defaultdict(Counter), ms=[], ignored_logo=0)
    segs = [tuple(float(x) for x in s.split("-")) for s in a.segments]
    for k, (s0, s1) in enumerate(segs):
        seg = YOLO(str(E.A_WEIGHTS))                       # 구간마다 추적을 새로 시작
        run_segment(cap, fps, s0, s1, seg, cp, unet, AN, conf_min, k0_thr, emit, stats, f"장면 {k + 1}/{len(segs)}", a.title, ign, osz, a.recheck)
        print(f"segment {k + 1} done, frames so far {n[0]}", flush=True)
    vw.release()
    pal = [g.convert("P", palette=Image.ADAPTIVE, colors=256) for g in gif]
    pal[0].save(out.with_suffix(".gif"), save_all=True, append_images=pal[1:], duration=int(1000 / GIF_FPS), loop=0, optimize=True)
    if gw > 960:                                       # 960 판은 GIF 가 그보다 클 때만
        small = [g.resize((960, int(round(gh * 960 / gw))), Image.LANCZOS).convert("P", palette=Image.ADAPTIVE, colors=256) for g in gif]
        small[0].save(out.parent / (out.name + "_960.gif"), save_all=True, append_images=small[1:], duration=int(1000 / GIF_FPS), loop=0, optimize=True)
    tr = stats["tracks"]
    s = dict(source=Path(a.source).name, segments=[f"{mmss(x)}~{mmss(y)}" for x, y in segs], frames=n[0], fps=fps, gif_frames=len(gif), gif_fps=GIF_FPS,
             model_ms_median=float(np.median(stats["ms"])), vis_min=E.VIS_MIN, k0_thr=k0_thr, recheck=a.recheck, conf_min=conf_min,
             detections_by_decision=dict(stats["by_key"]), tracks=len(tr), tracks_with_cut=sum(c["cut"] > 0 for c in tr.values()),
             tracks_with_later=sum(c["later"] > 0 for c in tr.values()), ignore_box=a.ignore_box, ignored_logo_detections=stats["ignored_logo"],
             mp4_size=list(osz or (W, H)))
    out.with_suffix(".json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
