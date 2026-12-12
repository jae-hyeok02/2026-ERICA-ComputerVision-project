"""14주차 ② — 13주차 타일링이 왜 크롭보다 낮았나: 정답 박스 기하만으로 진단 (모델·오차는 보지 않음, GPU 불필요).

  python eval/w14_tile_diag.py   # → results/week14/tile_diag.json

보는 것 (학습셋 줄기 보이는 딸기 k0_v=2)
 1 맥락 창 크기: 크롭과 같은 영역(박스 + 위 1.0h · 양옆 0.5w · 아래 0.2h)의 한 변 s. 타일이 이보다 작으면 줄기까지 담을 수 없다
 2 줄기까지 담긴 비율(coverage): 맥락 창(사진 밖은 자름)을 통째로 담은 타일이 하나라도 있는 딸기 비율
   — 13주차 타일 512(3×2), 타일 v2(512, 5×4), 타일 크기를 키운 후보
 3 모델 입력에서 딸기 크기: 딸기 박스 높이가 모델 입력에서 몇 px 인가 (크롭 384 · 타일 512 · 타일 512→768 · 전체 사진 1024)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_ablation as W  # noqa: E402

IMW, IMH = 1008, 756
OUT = ROOT / "results" / "week14" / "tile_diag.json"


def ctx(b):
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    return max(x1 - W.MS * w, 0), max(y1 - W.MT * h, 0), min(x2 + W.MS * w, IMW), min(y2 + W.MB * h, IMH)


def grid(T, nx, ny):
    xs = np.round(np.linspace(0, max(IMW - T, 0), nx)).astype(int)
    ys = np.round(np.linspace(0, max(IMH - T, 0), ny)).astype(int)
    return [(int(x), int(y)) for y in ys for x in xs]


def dense(T, step_max):
    """겹침이 충분하도록 이웃 타일 간격 ≤ step_max 가 되는 최소 격자."""
    nx = 1 if IMW <= T else int(np.ceil((IMW - T) / step_max)) + 1
    ny = 1 if IMH <= T else int(np.ceil((IMH - T) / step_max)) + 1
    return nx, ny


def covered(win, tiles, T):
    return any(win[0] >= tx and win[1] >= ty and win[2] <= tx + T and win[3] <= ty + T for tx, ty in tiles)


def pct(a, qs=(10, 25, 50, 75, 90, 95, 99)):
    return {f"p{q}": float(np.percentile(a, q)) for q in qs}


def main():
    rows = [r for r in W.rows_train() if int(r["k0_v"]) == 2]
    boxes = [W.box_of(r) for r in rows]
    bh = np.array([b[3] - b[1] for b in boxes])
    side = np.array([W.geom(b)[2] for b in boxes])          # 크롭 정사각형 한 변 (자르기 전)
    wins = [ctx(b) for b in boxes]
    wside = np.array([max(w[2] - w[0], w[3] - w[1]) for w in wins])   # 사진 밖을 자른 맥락 창의 긴 변

    def cov(T, nx, ny):
        ts = grid(T, nx, ny)
        c = np.array([covered(w, ts, T) for w in wins])
        return dict(T=T, nx=nx, ny=ny, n_tiles=len(ts), coverage=float(c.mean()), n_missing=int((~c).sum()))

    res = dict(n_visible=len(rows), image=[IMW, IMH])
    res["context_side_px"] = dict(**pct(wside), max=float(wside.max()),
                                  frac_gt_512=float((wside > 512).mean()), frac_gt_413=float((wside > 413).mean()))
    res["berry_h_px"] = pct(bh)
    res["w13"] = {"tile512_3x2": cov(512, 3, 2), "tile_v2_5x4": cov(512, 5, 4), "tile512_6x4(13주차 후보 중 최대)": cov(512, 6, 4)}
    # 왜 72% 에서 멈추나: 맥락 창이 타일보다 크면 어떤 격자로도 못 담는다
    res["w13_upper_bound_512"] = float((wside <= 512).mean())

    # 후보: 타일 크기를 키움. 겹침 = 맥락 창 p99 이상 (간격 ≤ T − p99)
    p99 = float(np.percentile(wside, 99))
    cands = []
    for T in (512, 576, 640, 704, 756):
        step = T - p99
        if step <= 0:
            cands.append(dict(T=T, note="타일이 맥락 창 p99 보다 작음", upper_bound=float((wside <= T).mean())))
            continue
        nx, ny = dense(T, step)
        cands.append(dict(**cov(T, nx, ny), upper_bound=float((wside <= T).mean())))
    res["candidates"] = cands

    # 모델 입력에서 딸기 박스 높이 (px)
    res["berry_h_in_model_px"] = {
        "crop384": pct(bh * 384 / side),
        "tile512_imgsz512": pct(bh),
        "tile512_imgsz768": pct(bh * 1.5),
        "full_imgsz1024": pct(bh * 1024 / IMW),
    }
    # 작은 딸기(박스 높이 하위 1/3) 에서 크롭이 몇 배로 들어가나
    small = bh <= np.percentile(bh, 100 / 3)
    res["small_berries"] = dict(n=int(small.sum()), crop_scale_median=float(np.median(384 / side[small])),
                                big_crop_scale_median=float(np.median(384 / side[~small])))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
