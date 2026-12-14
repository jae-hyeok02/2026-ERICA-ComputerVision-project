"""시연용 쇼츠 고르기 — 받은 영상마다 0.5초 간격으로 수확 판단(modules/e_harvest.py, 사진 한 장씩)을 돌려 '수확' 판단이 많이 나오는 구간을 찾는다.

  python eval/w15_shorts_screen.py dataset/w15_shorts/raw   # → runs/w15_shorts/screen.json, sheet_*.jpg (영상마다 수확이 가장 많은 장면)

- 정답이 없는 영상이라 점수가 아니다. 시연할 영상을 고르는 용도 (고른 영상은 '잘 되는 장면'을 고른 것이라 성능 근거로 쓰지 않는다)
- 구간 점수 = 6초 창 안에서 표본 한 장당 '수확' 판단 수 평균
"""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules import e_harvest as E  # noqa: E402

OUT = ROOT / "runs" / "w15_shorts"
STEP, WIN = 0.5, 6.0


def screen(pipe, path):
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(3)), int(cap.get(4))
    dur = n / fps if fps else 0
    rows, best = [], (-1, None)
    t = 0.0
    while t < dur:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        if not ok:
            break
        dec, masks = pipe.decide(img)
        c = Counter(d.decision for d in dec)
        rows.append(dict(t=round(t, 2), **{k: c.get(k, 0) for k in ("harvest", "hold", "wait", "later", "ignore")}))
        if c.get("harvest", 0) > best[0]:
            best = (c.get("harvest", 0), E.draw(img, dec, masks), t)
        t += STEP
    cap.release()
    h = np.array([r["harvest"] for r in rows], float)
    k = max(1, int(WIN / STEP))
    sc = np.convolve(h, np.ones(k) / k, mode="valid") if len(h) >= k else np.array([h.mean() if len(h) else 0])
    j = int(np.argmax(sc))
    return dict(id=path.stem, size=[W, H], fps=fps, dur=round(dur, 1), samples=len(rows),
                harvest_per_sample=float(h.mean()) if len(h) else 0.0, frac_with_harvest=float((h > 0).mean()) if len(h) else 0.0,
                best_window=[rows[j]["t"] if rows else 0, round((rows[j]["t"] if rows else 0) + WIN, 2)], best_window_score=float(sc[j]),
                totals={k2: int(sum(r[k2] for r in rows)) for k2 in ("harvest", "hold", "wait", "later")}, best_t=best[2], rows=rows), best[1]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    src = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = E.HarvestPipeline()
    res, thumbs = [], []
    for p in sorted(src.glob("*.mp4")):
        r, im = screen(pipe, p)
        res.append(r)
        if im is not None:
            th = cv2.resize(im, (360, int(im.shape[0] * 360 / im.shape[1])))
            cv2.putText(th, f"{p.stem} w={r['best_window_score']:.2f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(th, f"{p.stem} w={r['best_window_score']:.2f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            thumbs.append((r["best_window_score"], th))
        print(f"{p.stem}: dur {r['dur']}s, harvest/sample {r['harvest_per_sample']:.2f}, best window {r['best_window']} score {r['best_window_score']:.2f}", flush=True)
    res.sort(key=lambda r: -r["best_window_score"])
    (OUT / "screen.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    thumbs.sort(key=lambda x: -x[0])
    for s in range(0, len(thumbs), 8):                       # 8장씩 한 장의 보기용 그림
        row = [t for _, t in thumbs[s:s + 8]]
        hh = max(t.shape[0] for t in row)
        row = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in row]
        cv2.imwrite(str(OUT / f"sheet_{s // 8}.jpg"), np.hstack(row), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
