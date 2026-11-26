"""13주차 시연 영상: A 분할 + 추적 → 거르기 → B 숙도 → (완숙만) C 절단점. 기준값은 전부 기존 값 그대로 쓴다.

  python eval/w13_cut_demo_video.py --source <영상> --out runs/w13_demo/cut_demo.mp4 [--start 초 --end 초] [--step 2]

- 프레임 사이 흔들림: ByteTrack ID마다 지금까지의 익은 색 비율 중앙값(modules/view_fusion.py 와 같은 방식, 5장 미만 '불확실')으로
  숙도를, 최근 9장의 K0 신뢰도·좌표 중앙값으로 절단점을 정한다 (미래 프레임은 쓰지 않음 → 실시간과 같은 조건).
- 절단점 좌표는 카메라가 움직여도 따라가도록 '딸기 박스 안 상대좌표'의 중앙값으로 합친다.
- 정답이 없는 영상이라 점수를 내지 않는다. 결정 개수와 프레임별 흔들림만 함께 저장한다.
"""
import argparse
import csv
import json
import subprocess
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

WIN = 9                       # 절단점·신뢰도를 합칠 최근 프레임 수 (보기용 — 판정 기준값 아님)
COL = {"cut": (215, 38, 61), "hold": (240, 150, 20), "wait": (46, 125, 50), "unsure": (120, 120, 120)}   # RGB
TXT = {"cut": "절단점", "hold": "보류 · 줄기 안 보임", "unknown": "보류 · 숙도 판단 불가",
       "partial": "기다림 · 부분숙", "unripe": "기다림 · 미숙", "unsure": "확인 중"}


def font(size, bold=True):
    return ImageFont.truetype("malgunbd.ttf" if bold else "malgun.ttf", size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--step", type=int, default=2)
    a = ap.parse_args()
    from ultralytics import YOLO
    cp_w, k0_thr = E.load_c_config()
    seg, cp = YOLO(str(E.A_WEIGHTS)), YOLO(str(cp_w))
    conf_min = G.load_conf_threshold()
    cap = cv2.VideoCapture(a.source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", f"{fps / a.step}", "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                           "-preset", "medium", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    fusion = V.TrackFusion()
    hist = defaultdict(lambda: deque(maxlen=WIN))
    rows, changes, last_dec, n_frames, t_model = [], Counter(), {}, 0, []
    f_lab, f_bar, f_small = font(26), font(28), font(22, False)
    i = -1
    while True:
        ok = cap.grab()
        i += 1
        if not ok or i / fps > a.end:
            break
        if i / fps < a.start or i % a.step:
            continue
        _, img = cap.retrieve()
        t0 = time.perf_counter()
        res = seg.track(img, persist=True, tracker="bytetrack.yaml", imgsz=E.A_IMGSZ, conf=E.A_CONF_FLOOR,
                        retina_masks=True, verbose=False)[0]
        items = []
        if res.masks is not None and res.boxes.id is not None:
            masks = [m.astype(bool) for m in res.masks.data.cpu().numpy()]
            for m, c, tid in zip(masks, res.boxes.conf.cpu().tolist(), res.boxes.id.int().cpu().tolist()):
                if not m.any() or G.check(m, c, conf_min=conf_min).decision == "reject":
                    continue
                r = B.judge(img, m)
                fusion.add(tid, i, r)
                st = fusion.decide(tid)
                box = E.mask_box(m)
                k0 = None
                kc = float("nan")
                if st["stage"] == "ripe" and not st["uncertain"]:
                    p = E.crop_pose_predict(cp, img, box)
                    bw, bh = box[2] - box[0], box[3] - box[1]
                    rel = None if p["k0"] is None else ((p["k0"][0] - box[0]) / bw, (p["k0"][1] - box[1]) / bh)
                    hist[tid].append((p["k0_conf"], rel))
                    kc = float(np.median([h[0] for h in hist[tid]]))
                    rels = [h[1] for h in hist[tid] if h[1] is not None and h[0] >= k0_thr]
                    if kc >= k0_thr and rels:
                        rx, ry = np.median(np.array(rels), 0)
                        k0 = (box[0] + rx * bw, box[1] + ry * bh)
                if st["uncertain"]:
                    dec, key = ("hold", "unknown") if st["stage"] == "unknown" and st["n_seen"] >= V.MIN_FRAMES else ("unsure", "unsure")
                elif st["stage"] == "ripe":
                    dec, key = ("cut", "cut") if k0 is not None else ("hold", "hold")
                else:
                    dec, key = ("hold", "unknown") if st["stage"] == "unknown" else ("wait", st["stage"])
                if tid in last_dec and last_dec[tid] != key:
                    changes[tid] += 1
                last_dec[tid] = key
                items.append((m, box, dec, key, k0, st["ripe_ratio"], kc, tid))
                rows.append(dict(t=round(i / fps, 3), track=tid, conf=round(c, 3), key=key, ripe_ratio=round(float(st["ripe_ratio"]), 3),
                                 k0_conf=round(kc, 3), k0_x=None if k0 is None else round(float(k0[0]), 1),
                                 k0_y=None if k0 is None else round(float(k0[1]), 1)))
        t_model.append(time.perf_counter() - t0)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        over = rgb.copy()
        for m, _, dec, *_ in items:
            over[m] = COL[dec]
        rgb = cv2.addWeighted(over, 0.22, rgb, 0.78, 0)
        for m, _, dec, *_ in items:
            cs, _h = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, cs, -1, COL[dec], 3, cv2.LINE_AA)
        for _m, _b, _d, _k, k0, *_ in items:
            if k0 is None:
                continue
            p = tuple(int(round(v)) for v in k0)
            cv2.line(rgb, (p[0] - 34, p[1]), (p[0] + 34, p[1]), (255, 255, 255), 9, cv2.LINE_AA)
            cv2.line(rgb, (p[0] - 34, p[1]), (p[0] + 34, p[1]), COL["cut"], 5, cv2.LINE_AA)
            cv2.circle(rgb, p, 12, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(rgb, p, 8, COL["cut"], -1, cv2.LINE_AA)
        im = Image.fromarray(rgb)
        dr = ImageDraw.Draw(im, "RGBA")
        placed = []
        for _m, box, dec, key, k0, rr, kc, tid in sorted(items, key=lambda q: q[4] is None):      # 절단점 이름표를 먼저 놓는다
            t = TXT[key] + (f" · 신뢰도 {kc:.2f}" if key == "cut" else "")
            x, y = (k0[0] + 46, k0[1] - 20) if k0 is not None else (box[0], box[1] - 44)
            w = dr.textlength(t, font=f_lab)
            x, y = min(max(8, x), W - w - 30), min(max(66, y), H - 60)
            for _ in range(8):                                                                    # 겹치면 아래로 민다
                r = (x - 8, y - 2, x + w + 10, y + 38)
                hit = next((q for q in placed if r[0] < q[2] and q[0] < r[2] and r[1] < q[3] and q[1] < r[3]), None)
                if hit is None:
                    break
                y = hit[3] + 4
            r = (x - 8, y - 2, x + w + 10, y + 38)
            placed.append(r)
            dr.rounded_rectangle(r, 8, fill=COL[dec] + (225,))
            dr.text((x, y), t, font=f_lab, fill=(255, 255, 255))
        dr.rectangle((0, 0, W, 54), fill=(20, 20, 20, 190))
        dr.text((20, 8), "베리굿 · 딸기 찾기 → 숙도 → 절단점", font=f_bar, fill=(255, 255, 255))
        dr.text((640, 13), "학습에 안 쓴 국내 하우스 영상 · 정답 없음(눈으로 확인)", font=f_small, fill=(220, 220, 220))
        ff.stdin.write(np.asarray(im).tobytes())
        n_frames += 1
        if n_frames % 300 == 0:
            print(f"{i / fps:.1f}s frames {n_frames} model {np.mean(t_model):.3f}s", flush=True)
    ff.stdin.close()
    ff.wait()
    if rows:
        with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    by_track = defaultdict(Counter)
    for r in rows:
        by_track[r["track"]][r["key"]] += 1
    s = dict(source=Path(a.source).name, frames=n_frames, out_fps=fps / a.step, model_ms_mean=1000 * float(np.mean(t_model)),
             model_ms_median=1000 * float(np.median(t_model)), conf_min=conf_min, k0_thr=k0_thr, ripe_min=B.RIPE_MIN,
             tracks=len(by_track), tracks_ge5=sum(sum(c.values()) >= 5 for c in by_track.values()),
             detections=len(rows), det_by_key=dict(Counter(r["key"] for r in rows)),
             tracks_with_cut=sum(c["cut"] > 0 for c in by_track.values()), decision_changes_total=sum(changes.values()))
    out.with_suffix(".json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
