"""13주차 — 타일을 고쳐서 다시 학습하면 크롭만큼 되나? (조사 문서 docs/week13_methods_survey.md 의 3순위)

  python eval/w13_tile_v2.py grid     # 격자 고르기만 (정답 박스 기하, 학습 없음)
  python eval/w13_tile_v2.py train    # 3-fold 학습·예측 → runs/w13_abl/tile2s01_f*/done.json (끝난 겹은 건너뜀)
  python eval/w13_tile_v2.py report   # → results/week13/tile_v2.json
  python eval/w13_tile_v2.py smoke    # 1 epoch · 한 겹으로 배관만 확인 (결과는 버림)

결과를 보기 전에 정한 규칙 (2026-11-27). 진단(eval/w13_tile_why.py)에서 나온 세 원인을 함께 고친다.
 1 겹침    조각 크기는 512 그대로. 가로 n_x ∈ {3,4,5,6} · 세로 n_y ∈ {2,3,4} 개를 사진에 고르게 놓는 격자 중,
           학습 사진의 줄기 보이는 딸기(k0_v=2)에서 '맥락 창(박스 위 1.0h · 양옆 0.5w · 아래 0.2h, 사진 밖은 자름)을 통째로 담은 조각이
           있는' 비율이 95% 이상인 것 가운데 조각 수가 가장 적은 것 (같으면 비율이 높은 것). 95% 를 넘는 격자가 없으면 비율이 가장 높은 것.
           정답 박스 기하만 쓴다 — 모델·오차는 보지 않는다. 지금 격자(3×2)의 비율은 49.8%.
 2 라벨    박스가 조각에 50% 이상 들어온 딸기 중, 보임(v>0)인 K0·K1 가 조각 밖이면 '안 보임'으로 적지 않고 그 딸기를 학습에서 뺀다.
           빼는 딸기의 마스크 픽셀(3px 넓힘)은 회색(114)으로 칠해 '딸기가 아니다'로 배우지 않게 한다. 나머지는 지금 타일과 같다.
 3 합치기  같은 딸기로 묶인 예측 중 맥락 창을 통째로 담은 조각의 예측을 고른다 (eval/w13_tile_why.py 의 '맥락' 규칙, 정답 미사용).
 그 밖     σ 0.1 (크롭 기준선 c384s01 과 같게), 나머지 학습 설정은 tile512 와 같다(imgsz 512 · batch 24 · 100 epoch · pose 24 · 크롭 증강).
 판정      c384s01 과 짝지은 사진 단위 부트스트랩 2,000번 95% (eval/w13_report.py 와 같은 표본). 오차 중앙값 차이의 구간이
           0 을 포함하면 '타일도 크롭만큼 된다', 전부 0 위면 '타일은 여전히 크롭보다 낮다', 전부 0 아래면 '타일이 낫다'.
           tile512 와의 차이는 σ 까지 함께 바뀐 것이라 세 가지 수정만의 효과로 쓰지 않는다.
"""
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_ablation as W  # noqa: E402
import w13_report as Rp  # noqa: E402

OUT = ROOT / "results" / "week13" / "tile_v2.json"
DATA = ROOT / "dataset" / "w13_tile2_tmp"
NAME = "tile2s01"
IMW, IMH, T = 1008, 756, 512
E = dict(kind="tile", imgsz=512, batch=24, epochs=100, pose=24, aug=W.AUG_CROP)
GRID_JSON = ROOT / "results" / "week13" / "tile_v2_grid.json"


def ctx_window(b):
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    return max(x1 - W.MS * w, 0), max(y1 - W.MT * h, 0), min(x2 + W.MS * w, IMW), min(y2 + W.MB * h, IMH)


def inside(win, t):
    return win[0] >= t[0] and win[1] >= t[1] and win[2] <= t[0] + T and win[3] <= t[1] + T


def cover(win, t):
    ix = max(0.0, min(win[2], t[0] + T) - max(win[0], t[0]))
    iy = max(0.0, min(win[3], t[1] + T) - max(win[1], t[1]))
    return ix * iy / max((win[2] - win[0]) * (win[3] - win[1]), 1e-6)


def tiles_of(nx, ny):
    xs = np.round(np.linspace(0, IMW - T, nx)).astype(int)
    ys = np.round(np.linspace(0, IMH - T, ny)).astype(int)
    return [(int(x), int(y)) for y in ys for x in xs]


def choose_grid(rows):
    vis = [r for r in rows if int(r["k0_v"]) == 2]
    cand = []
    for nx in (3, 4, 5, 6):
        for ny in (2, 3, 4):
            ts = tiles_of(nx, ny)
            c = float(np.mean([any(inside(ctx_window(W.box_of(r)), t) for t in ts) for r in vis]))
            cand.append(dict(nx=nx, ny=ny, n=nx * ny, coverage=c))
    ok = [g for g in cand if g["coverage"] >= 0.95]
    pick = min(ok, key=lambda g: (g["n"], -g["coverage"])) if ok else max(cand, key=lambda g: (g["coverage"], -g["n"]))
    return pick, cand, len(vis)


def get_tiles():
    G = json.loads(GRID_JSON.read_text(encoding="utf-8"))
    return tiles_of(G["pick"]["nx"], G["pick"]["ny"])


# ------------------------------------------------------------------ 학습 조각
def label_tile(lab, labs, ip, tx, ty):
    """→ (YOLO 라벨 줄, 회색으로 칠할 딸기 id). W.label_lines 와 같되, 보임 키포인트가 조각 밖이면 그 딸기를 뺀다."""
    lines, drop = [], []
    for iid, (a1, b1, a2, b2) in W.gt_boxes(lab).items():
        bx = [a1 - tx, b1 - ty, a2 - tx, b2 - ty]
        cx1, cy1, cx2, cy2 = max(bx[0], 0), max(bx[1], 0), min(bx[2], T), min(bx[3], T)
        if cx2 <= cx1 or cy2 <= cy1 or (cx2 - cx1) * (cy2 - cy1) < 0.5 * (bx[2] - bx[0]) * (bx[3] - bx[1]):
            continue
        kp = [0.0, 0.0, 0, 0.0, 0.0, 0]
        r = labs.get((ip, str(iid)))
        out = False
        if r is not None:
            kp = []
            for x, y, v in ((r["k0_x"], r["k0_y"], r["k0_v"]), (r["k1_x"], r["k1_y"], r["k1_v"])):
                v = int(v)
                if v > 0:
                    px, py = float(x) - tx, float(y) - ty
                    if 0 <= px < T and 0 <= py < T:
                        kp += [px / T, py / T, v]
                        continue
                    out = True
                kp += [0.0, 0.0, 0]
        if out:
            drop.append(iid)
            continue
        vals = [0, (cx1 + cx2) / 2 / T, (cy1 + cy2) / 2 / T, (cx2 - cx1) / T, (cy2 - cy1) / T] + kp
        lines.append(" ".join(str(v) if isinstance(v, int) else f"{v:.6f}" for v in vals))
    return lines, drop


def build(rows, fo, tiles):
    if (DATA / "ok").exists():
        return DATA
    if DATA.exists():
        shutil.rmtree(DATA)
    labs = {(r["image_path"], r["instance_id"]): r for r in rows}
    (DATA / "images").mkdir(parents=True)
    (DATA / "labels").mkdir()
    lists = defaultdict(list)
    stat = dict(tiles=0, dropped=0, kept=0)
    k3 = np.ones((7, 7), np.uint8)
    for ip in sorted(fo):
        img = cv2.imread(str(ROOT / ip))
        assert img.shape[:2] == (IMH, IMW), (ip, img.shape)
        lab = cv2.imread(str(W.CLEAN / "train" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED)
        for tx, ty in tiles:
            ls, drop = label_tile(lab, labs, ip, tx, ty)
            stat["dropped"] += len(drop)
            if not ls:
                continue
            tile = img[ty:ty + T, tx:tx + T].copy()
            for iid in drop:
                m = cv2.dilate((lab[ty:ty + T, tx:tx + T] == iid).astype(np.uint8), k3) > 0
                tile[m] = 114
            st = f"{Path(ip).stem}_{tx}_{ty}"
            cv2.imwrite(str(DATA / "images" / f"{st}.png"), tile)
            (DATA / "labels" / f"{st}.txt").write_text("\n".join(ls) + "\n", encoding="utf-8")
            stat["tiles"] += 1
            stat["kept"] += len(ls)
            p = (DATA / "images" / f"{st}.png").as_posix()
            for k in range(W.K):
                lists[(k, "val" if fo[ip] == k else "train")].append(p)
    for (k, part), ls in lists.items():
        (DATA / f"f{k}_{part}.txt").write_text("\n".join(ls) + "\n", encoding="utf-8")
    for k in range(W.K):
        W.yaml_write(DATA / f"f{k}.yaml", DATA, DATA / f"f{k}_train.txt", DATA / f"f{k}_val.txt", 0.1)
    W.RUNS.mkdir(parents=True, exist_ok=True)
    (W.RUNS / "tile2_build_stat.json").write_text(json.dumps(stat), encoding="utf-8")   # 학습 조각은 끝나면 지우므로 runs/ 에 남긴다
    (DATA / "ok").write_text("1")
    print("build", stat, flush=True)
    return DATA


# ------------------------------------------------------------------ 예측 (맥락 규칙)
def raw_dets(model, img, tiles):
    out = []
    for t, (tx, ty) in enumerate(tiles):
        b, s, kx, kc = W.dets_full(model, img[ty:ty + T, tx:tx + T], E["imgsz"])
        for i in range(len(b)):
            x1, y1, x2, y2 = b[i]
            cut = ((x1 < 2 and tx > 0) or (y1 < 2 and ty > 0) or (x2 > T - 2 and tx + T < IMW) or (y2 > T - 2 and ty + T < IMH))
            out.append(dict(t=t, box=b[i] + np.array([tx, ty, tx, ty], float), s=float(s[i]) * (0.5 if cut else 1.0),
                            k=kx[i] + np.array([tx, ty]), kc=kc[i]))
    return out


def merge_ctx(dets, tiles):
    if not dets:
        return []
    B = np.array([d["box"] for d in dets])
    S = np.array([d["s"] for d in dets])
    keep = W.nms(B, S)
    groups = {k: [k] for k in keep}
    for i in range(len(dets)):
        if i in groups:
            continue
        for k in keep:
            if W.iou(B[i], B[k]) >= 0.5:
                groups[k].append(i)
                break
    out = []
    for k, g in groups.items():
        full = [i for i in g if inside(ctx_window(B[i]), tiles[dets[i]["t"]])]
        j = max(full, key=lambda i: S[i]) if full else max(g, key=lambda i: (cover(ctx_window(B[i]), tiles[dets[i]["t"]]), S[i]))
        out.append(dict(dets[j], s_rank=S[k]))
    return out


def predict(model, rows, idx, tiles):
    out, by = {}, defaultdict(list)
    for i in idx:
        by[rows[i]["image_path"]].append(i)
    for ip, ii in by.items():
        img = cv2.imread(str(ROOT / ip))
        lab = cv2.imread(str(W.CLEAN / "train" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED)
        sel = merge_ctx(raw_dets(model, img, tiles), tiles)
        if not sel:
            continue
        m = W.match(lab, np.array([d["box"] for d in sel]), np.array([d["s_rank"] for d in sel]))
        for i in ii:
            p = m.get(int(rows[i]["instance_id"]))
            if p is not None:
                d = sel[p]
                out[i] = dict(box=[float(v) for v in d["box"]], k0=d["k"][0].tolist(), c0=float(d["kc"][0]), k1=d["k"][1].tolist(), c1=float(d["kc"][1]))
    return out


def run_fold(k, rows, fo, norms, tiles, epochs=None, name=NAME, batch=None, limit=None):
    from ultralytics import YOLO
    import torch
    rd = W.RUNS / f"{name}_f{k}"
    if (rd / "done.json").exists():
        return
    d = build(rows, fo, tiles)
    idx = [i for i, r in enumerate(rows) if fo[r["image_path"]] == k]
    if limit:                                                  # smoke: 앞쪽 사진 몇 장만 예측
        keep = sorted({rows[i]["image_path"] for i in idx})[:limit]
        idx = [i for i in idx if rows[i]["image_path"] in keep]
    if rd.exists():
        shutil.rmtree(rd)
    ep = epochs or E["epochs"]
    t0 = time.time()
    YOLO(str(ROOT / "yolo11s-pose.pt")).train(data=str(d / f"f{k}.yaml"), epochs=ep, patience=ep, imgsz=E["imgsz"], batch=batch or E["batch"], pose=E["pose"],
                                              project=str(W.RUNS), name=f"{name}_f{k}", **E["aug"], **W.BASE)
    mins = (time.time() - t0) / 60
    torch.cuda.empty_cache()
    m = YOLO(str(rd / "weights" / "last.pt"))
    preds = predict(m, rows, idx, tiles)
    q = W.quick(rows, norms, preds, idx)
    (rd / "done.json").write_text(json.dumps(dict(name=name, fold=k, minutes=mins, n=len(idx), quick=q, tiles=tiles, epochs=ep,
                                                  preds={str(i): v for i, v in preds.items()})), encoding="utf-8")
    (rd / "weights" / "best.pt").unlink(missing_ok=True)
    print(f"[{time.strftime('%H:%M')}] {name} f{k} {mins:.1f}min {q}", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1]
    rows = W.rows_train()
    fo = W.folds(rows)
    norms = [float(np.sqrt(float(r["mask_area"]))) for r in rows]
    if cmd == "grid" or not GRID_JSON.exists():
        pick, cand, n = choose_grid(rows)
        GRID_JSON.write_text(json.dumps(dict(rule="coverage>=0.95 -> fewest tiles", n_visible=n, pick=pick, candidates=cand), ensure_ascii=False, indent=1),
                             encoding="utf-8")
        print("grid", pick, flush=True)
        if cmd == "grid":
            return
    tiles = get_tiles()
    if cmd == "smoke":
        run_fold(0, rows, fo, norms, tiles, epochs=1, name="tile2smoke", batch=8, limit=10)
        return
    if cmd == "train":
        for k in range(W.K):
            run_fold(k, rows, fo, norms, tiles)
        if all((W.RUNS / f"{NAME}_f{k}" / "done.json").exists() for k in range(W.K)) and DATA.exists():
            shutil.rmtree(DATA)                                  # 다 쓴 학습 조각은 지운다 (다시 만들 수 있음)
        print("DONE tile2", flush=True)
        return
    if cmd == "report":
        V = np.array([int(r["k0_v"]) for r in rows])
        K1 = np.array([int(r["k1_v"]) for r in rows])
        ims = [r["image_path"] for r in rows]
        uniq = sorted(set(ims))
        by = {u: np.array([i for i, x in enumerate(ims) if x == u]) for u in uniq}
        rng = np.random.default_rng(0)
        boots = [np.concatenate([by[uniq[j]] for j in rng.integers(len(uniq), size=len(uniq))]) for _ in range(2000)]
        allx = np.arange(len(rows))
        keys = ["median", "pck10", "auc", "hold95"]
        D = {n: Rp.load(n, rows) for n in (NAME, "c384s01", "tile512")}
        R = dict(grid=json.loads(GRID_JSON.read_text(encoding="utf-8")), models={})
        for n, d in D.items():
            if d is not None:
                R["models"][n] = {k: Rp.stats(d, V, K1, allx)[k] for k in keys}
        def pair(a, b):
            Ba, Bb = [Rp.stats(a, V, K1, q) for q in boots], [Rp.stats(b, V, K1, q) for q in boots]
            sa, sb = Rp.stats(a, V, K1, allx), Rp.stats(b, V, K1, allx)
            return {k: dict(diff=sa[k] - sb[k], ci=[float(np.percentile([x[k] - y[k] for x, y in zip(Ba, Bb)], q)) for q in (2.5, 97.5)]) for k in keys}
        if D[NAME] is not None:
            R["tile2_minus_c384s01"] = pair(D[NAME], D["c384s01"])
            if D["tile512"] is not None:
                R["tile2_minus_tile512"] = pair(D[NAME], D["tile512"])
            st = W.RUNS / "tile2_build_stat.json"
            if st.exists():
                R["build"] = json.loads(st.read_text(encoding="utf-8"))
        OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: R[k] for k in R if k != "grid"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
