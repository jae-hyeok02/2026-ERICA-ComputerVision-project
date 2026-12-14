"""줄기 다시 보기(modules/stem_recheck.py)가 수확 판단을 바꾸나 — 정답 없는 쇼츠 36개(dataset/w15_shorts/raw, 720p)로 확인.

  python eval/w15_recheck.py run     # 영상마다 10fps 로 추적·숙도·가시율·절단점 → runs/w15_recheck/calls.csv (절단점을 부른 기록)
  python eval/w15_recheck.py score   # 두 규칙 비교 → results/week14/recheck.json, runs/w15_recheck/sheet_*.jpg (새로 수확된 딸기 그림)

계산 전에 정한 것 (2026-12-13):
- 같은 예측 기록에 두 규칙을 적용해 비교한다 (모델·기준값 같음, 절단점 신뢰도 기준 0.92, 가시율 65%)
  baseline = 14주차 시연 규칙: 최근 0.3초(10fps 에서 3번) 신뢰도 중앙값 ≥ 0.92
  recheck  = 다시 보기: 지금까지 신뢰도 ≥ 0.92 인 프레임이 0.3초 분량(3번) 이상 쌓이면 수확, 그 프레임들의 절단점 위치 중앙값
- 대상 = 완숙 딸기 추적: 숙도 합치기에서 완숙(불확실 아님)·가시율 65% 이상으로 절단점을 5번 이상 부른 추적 ID
- 지표: ① 한 번이라도 수확 판단을 받은 비율 ② 완숙 프레임 중 수확 판단 비율 ③ 수확↔보류 바뀐 횟수(딸기당) — 영상 단위 bootstrap 95%
- 정답이 없어 '맞게 잘랐나'는 잴 수 없다. 새로 수확된 딸기는 그림으로 절단점 위치를 확인한다 (참고, 채점 아님)
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules import b_ripeness as B  # noqa: E402
from modules import e_harvest as E  # noqa: E402
from modules import gate as G  # noqa: E402
from modules import view_fusion as V  # noqa: E402
from modules.stem_recheck import StemRecheck  # noqa: E402

SRC = ROOT / "dataset" / "w15_shorts" / "raw"
RUN = ROOT / "runs" / "w15_recheck"
OUT = ROOT / "results" / "week14"
FPS_PROC = 10                       # 처리 fps (30fps 영상에서 3장마다 1장)
WIN = K_MIN = 3                     # 0.3초 분량 (14주차 시연: 30fps 에서 9장)
MIN_CALLS = 5
COLS = ["video", "frame", "tid", "vis", "conf", "relx", "rely", "x1", "y1", "x2", "y2"]


def run():
    from ultralytics import YOLO
    RUN.mkdir(parents=True, exist_ok=True)
    cp_w, k0_thr = E.load_c_config()
    cp = YOLO(str(cp_w))
    unet, AN = E.load_unet()
    conf_min = G.load_conf_threshold()
    done = set()
    path = RUN / "calls.csv"
    if path.exists():
        done = {r["video"] for r in csv.DictReader(open(path, encoding="utf-8"))}
    fp = open(path, "a", newline="", encoding="utf-8")
    w = csv.writer(fp)
    if not done:
        w.writerow(COLS)
    for vp in sorted(SRC.glob("*.mp4")):
        if vp.stem in done:
            continue
        seg = YOLO(str(E.A_WEIGHTS))
        fusion = V.TrackFusion()
        vhist = defaultdict(list)
        cap = cv2.VideoCapture(str(vp))
        step = max(1, int(round(cap.get(cv2.CAP_PROP_FPS) / FPS_PROC)))
        fi, first, n = -1, True, 0
        while True:
            ok, img = cap.read()
            fi += 1
            if not ok:
                break
            if fi % step:
                continue
            res = seg.track(img, persist=not first, tracker="bytetrack.yaml", imgsz=E.A_IMGSZ, conf=E.A_CONF_FLOOR, retina_masks=True, verbose=False)[0]
            first = False
            if res.masks is None or res.boxes.id is None:
                continue
            masks = [m.astype(bool) for m in res.masks.data.cpu().numpy()]
            keep = [(m, c, t) for m, c, t in zip(masks, res.boxes.conf.cpu().tolist(), res.boxes.id.int().cpu().tolist())
                    if m.any() and G.check(m, c, conf_min=conf_min).decision != "reject"]
            for (m, c, tid), v in zip(keep, E.visibility(unet, AN, [m for m, _, _ in keep])):
                vhist[tid] = (vhist[tid] + [v])[-WIN:]
                fusion.add(tid, fi, B.judge(img, m))
                st = fusion.decide(tid)
                if np.median(vhist[tid]) < E.VIS_MIN or st["stage"] != "ripe" or st["uncertain"]:
                    continue
                box = E.mask_box(m)
                p = E.crop_pose_predict(cp, img, box)
                bw, bh = box[2] - box[0], box[3] - box[1]
                rel = (None, None) if p["k0"] is None else ((p["k0"][0] - box[0]) / bw, (p["k0"][1] - box[1]) / bh)
                w.writerow([vp.stem, fi, tid, f"{np.median(vhist[tid]):.3f}", f"{p['k0_conf']:.4f}",
                            "" if rel[0] is None else f"{rel[0]:.4f}", "" if rel[1] is None else f"{rel[1]:.4f}", *[f"{b:.1f}" for b in box]])
                n += 1
        fp.flush()
        print(f"{vp.stem}: {fi} frames, {n} C calls", flush=True)
    fp.close()


def replay(rows, thr):
    """같은 기록에 두 규칙 → 추적마다 [(frame, baseline 점 or None, recheck 점 or None, row)]"""
    sr = StemRecheck(thr, win=WIN, k_min=K_MIN)
    out = defaultdict(list)
    for r in rows:                                   # 영상 안 프레임 순서 그대로
        key = (r["video"], int(r["tid"]))
        rel = None if not r["relx"] else (float(r["relx"]), float(r["rely"]))
        sr.add(key, float(r["conf"]), rel)
        out[key].append((int(r["frame"]), sr.baseline(key), sr.recheck(key), r))
    return out


def track_stats(seq, k):
    dec = [s[k] is not None for s in seq]
    return dict(ever=any(dec), frac=float(np.mean(dec)), switches=int(sum(a != b for a, b in zip(dec, dec[1:]))))


def score():
    rows = list(csv.DictReader(open(RUN / "calls.csv", encoding="utf-8")))
    _, thr = E.load_c_config()
    tr = {k: v for k, v in replay(rows, thr).items() if len(v) >= MIN_CALLS}
    vids = sorted({k[0] for k in tr})
    per = {k: dict(b=track_stats(v, 1), r=track_stats(v, 2)) for k, v in tr.items()}

    def agg(keys):
        ks = [k for k in keys]
        f = lambda m, q: float(np.mean([per[k][m][q] for k in ks])) if ks else float("nan")  # noqa: E731
        return {m: dict(ever=f(m, "ever"), frac=f(m, "frac"), switches=f(m, "switches")) for m in ("b", "r")}
    allk = list(per)
    res = dict(videos=len(vids), tracks=len(allk), thr=thr, win=WIN, k_min=K_MIN, fps=FPS_PROC, **{"all": agg(allk)})
    byv = defaultdict(list)
    for k in allk:
        byv[k[0]].append(k)
    rng = np.random.default_rng(0)
    D = []
    for _ in range(2000):
        ks = [k for j in rng.integers(len(vids), size=len(vids)) for k in byv[vids[j]]]
        a = agg(ks)
        D.append([a["r"][q] - a["b"][q] for q in ("ever", "frac", "switches")])
    D = np.array(D)
    res["diff_r_minus_b"] = {q: dict(diff=res["all"]["r"][q] - res["all"]["b"][q], ci=[float(np.percentile(D[:, i], 2.5)), float(np.percentile(D[:, i], 97.5))])
                             for i, q in enumerate(("ever", "frac", "switches"))}
    rec = [k for k in allk if per[k]["r"]["ever"] and not per[k]["b"]["ever"]]
    res["recovered_tracks"] = len(rec)
    res["recovered"] = [dict(video=k[0], tid=k[1], calls=len(tr[k])) for k in rec]
    (OUT / "recheck.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "recovered"}, ensure_ascii=False, indent=1))
    sheet(tr, rec)


def sheet(tr, rec):
    """새로 수확된 딸기: 처음 recheck 가 수확이라 한 프레임에 그 점을, 신뢰도 가장 높았던 프레임에 그 프레임의 점을 그려 나란히."""
    want = defaultdict(list)
    for k in rec:
        seq = tr[k]
        i0 = next(i for i, s in enumerate(seq) if s[2] is not None)
        ib = int(np.argmax([float(s[3]["conf"]) for s in seq]))
        want[k[0]].append((k, seq[i0], seq[ib]))
    tiles = []
    for vid, items in want.items():
        need = {s[0] for _, a, b in items for s in (a, b)}
        cap, fi, frames = cv2.VideoCapture(str(SRC / f"{vid}.mp4")), -1, {}
        while need - frames.keys():
            ok, img = cap.read()
            fi += 1
            if not ok:
                break
            if fi in need:
                frames[fi] = img
        for k, a, b in items:
            pair = []
            for s, pt, col in ((a, a[2], (61, 38, 215)), (b, None, (0, 200, 0))):
                img = frames.get(s[0])
                if img is None:
                    continue
                r = s[3]
                x1, y1, x2, y2 = (float(r[c]) for c in ("x1", "y1", "x2", "y2"))
                rel = pt if pt is not None else ((float(r["relx"]), float(r["rely"])) if r["relx"] else None)
                im = img.copy()
                cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                if rel is not None:
                    p = (int(x1 + rel[0] * (x2 - x1)), int(y1 + rel[1] * (y2 - y1)))
                    cv2.drawMarker(im, p, (255, 255, 255), cv2.MARKER_TILTED_CROSS, 22, 5)
                    cv2.drawMarker(im, p, col, cv2.MARKER_TILTED_CROSS, 22, 2)
                s2 = max(x2 - x1, y2 - y1) * 1.6
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 - (y2 - y1) * 0.35
                X1, Y1 = int(max(0, cx - s2 / 2)), int(max(0, cy - s2 / 2))
                crop = im[Y1:int(min(im.shape[0], cy + s2 / 2)), X1:int(min(im.shape[1], cx + s2 / 2))]
                crop = cv2.resize(crop, (220, 220))
                cv2.putText(crop, f"{k[0][:6]} #{k[1]} f{s[0]} c{float(r['conf']):.2f}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                pair.append(crop)
            if len(pair) == 2:
                tiles.append(np.hstack(pair + [np.full((220, 6, 3), 255, np.uint8)]))
    for s in range(0, len(tiles), 12):
        grid = tiles[s:s + 12]
        while len(grid) % 3:
            grid.append(np.full_like(tiles[0], 255))
        rows_ = [np.hstack(grid[i:i + 3]) for i in range(0, len(grid), 3)]
        cv2.imwrite(str(RUN / f"sheet_{s // 12}.jpg"), np.vstack(rows_), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run() if sys.argv[1] == "run" else score()
