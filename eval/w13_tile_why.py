"""13주차 — 타일링이 크롭보다 왜 낮았나. 학습은 다시 하지 않고, 3-fold 재실험(eval/w13_ablation.py)의 모델·예측으로만 잰다.

  python eval/w13_tile_why.py      # → results/week13/tile_why.json
  python eval/w13_tile_why.py fig  # → results/week13/tile_why.png (위 json 과 저장된 예측으로 그림만)

결과를 보기 전에 정한 분석 (테스트셋·검증셋은 쓰지 않는다. 학습 사진 3-fold 의 '학습에 안 쓴 사진'만)
A 경계에 붙은 예측   저장된 타일 예측에서 줄기 보이는 딸기(k0_v=2)의 예측 절단점이 타일 안쪽 경계선(x 248·496·512·760, y 244·512)
                    1.5px 안에 있으면 '경계에 붙음' — 절단점이 조각 밖이라 모델이 가장자리로 밀어낸 경우. 오차를 나머지와 비교.
B 볼 수 있었나       정답 기준으로, 딸기 박스와 절단점(8px 여유)을 함께 담은 조각이 있었는지 · 크롭과 같은 맥락 창
                    (박스 위 1.0h · 양옆 0.5w · 아래 0.2h, 사진 밖은 자름)을 통째로 담은 조각이 있었는지.
C 학습 라벨          학습 조각(박스 50% 이상 들어온 딸기)에서 원래 '보임'인 절단점이 조각 밖이라 '안 보임(v=0)'으로 적힌 비율. 크롭도 같이 센다.
D 합치는 규칙        같은 모델·같은 조각 예측을 다시 돌려(조각 번호 기록) 세 규칙을 비교한다.
                    지금   점수 순 NMS, 박스가 안쪽 경계에 닿으면 점수 절반 (eval/w13_ablation.dets_tile 과 같음 — 재현 확인)
                    맥락   같은 딸기로 묶인 예측 중, 예측 박스의 맥락 창을 통째로 담은 조각의 예측을 고름(여럿이면 점수 높은 것,
                           없으면 맥락 창을 가장 많이 담은 조각). 정답을 쓰지 않는 규칙.
                    상한   묶음 안에서 절단점 오차가 가장 작은 예측 (정답을 씀 — 합치는 규칙으로 얻을 수 있는 최대치)
E 딸기 크기          줄기 보이는 딸기를 박스 높이 3등분으로 나눠 전체 사진·타일·크롭의 오차를 비교 (저장된 예측).
구간은 eval/w13_report.py 와 같은 사진 단위 부트스트랩 2,000번 95%.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_ablation as W  # noqa: E402
import w13_report as Rp  # noqa: E402

OUT = ROOT / "results" / "week13" / "tile_why.json"
IMW, IMH = 1008, 756
EDGES_X, EDGES_Y = (248, 496, 512, 760), (244, 512)
TILES = [(tx, ty) for ty in W.TY for tx in W.TX]          # dets_tile 과 같은 순서


def ctx_window(b):
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    return max(x1 - W.MS * w, 0), max(y1 - W.MT * h, 0), min(x2 + W.MS * w, IMW), min(y2 + W.MB * h, IMH)


def inside(win, t, m=0.0):
    tx, ty = t
    return win[0] >= tx + m and win[1] >= ty + m and win[2] <= tx + W.TILE - m and win[3] <= ty + W.TILE - m


def cover(win, t):
    tx, ty = t
    ix = max(0.0, min(win[2], tx + W.TILE) - max(win[0], tx))
    iy = max(0.0, min(win[3], ty + W.TILE) - max(win[1], ty))
    return ix * iy / max((win[2] - win[0]) * (win[3] - win[1]), 1e-6)


def on_edge(p, tol=1.5):
    return any(abs(p[0] - e) <= tol for e in EDGES_X) or any(abs(p[1] - e) <= tol for e in EDGES_Y)


# ------------------------------------------------------------------ D: 조각 번호를 남기는 타일 예측
def raw_tile_dets(model, img, imgsz):
    H, Wd = img.shape[:2]
    out = []
    for t, (tx, ty) in enumerate(TILES):
        b, s, kx, kc = W.dets_full(model, img[ty:ty + W.TILE, tx:tx + W.TILE], imgsz)
        for i in range(len(b)):
            x1, y1, x2, y2 = b[i]
            cut = ((x1 < 2 and tx > 0) or (y1 < 2 and ty > 0) or (x2 > W.TILE - 2 and tx + W.TILE < Wd) or (y2 > W.TILE - 2 and ty + W.TILE < H))
            out.append(dict(t=t, box=b[i] + np.array([tx, ty, tx, ty], float), s=float(s[i]) * (0.5 if cut else 1.0),
                            k=kx[i] + np.array([tx, ty]), kc=kc[i]))
    return out


def merge(dets, rule):
    """→ 고른 예측 목록. 묶음 = 지금 규칙의 NMS 에서 같은 대표에 눌린 예측들."""
    if not dets:
        return []
    B = np.array([d["box"] for d in dets])
    S = np.array([d["s"] for d in dets])
    keep = W.nms(B, S)
    groups = {k: [k] for k in keep}
    for i in range(len(dets)):
        if i in groups:
            continue
        for k in keep:                                  # 점수 순으로 처음 걸린 대표에 묶음
            if W.iou(B[i], B[k]) >= 0.5:
                groups[k].append(i)
                break
    out = []
    for k, g in groups.items():
        j = k
        if rule == "ctx":
            full = [i for i in g if inside(ctx_window(B[i]), TILES[dets[i]["t"]])]
            j = max(full, key=lambda i: S[i]) if full else max(g, key=lambda i: (cover(ctx_window(B[i]), TILES[dets[i]["t"]]), S[i]))
        out.append(dict(dets[j], s_rank=S[k]))         # 순위·매칭 점수는 묶음 대표의 점수를 그대로 써서 매칭을 바꾸지 않는다
    return out


def run_merges(name, rows, fo):
    from ultralytics import YOLO
    e = W.EXP[name]
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["image_path"]].append(i)
    preds = {r: {} for r in ("now", "ctx", "oracle")}
    tile_of = {}
    for k in range(W.K):
        model = YOLO(str(W.RUNS / f"{name}_f{k}" / "weights" / "last.pt"))
        for ip, ii in by.items():
            if fo[ip] != k:
                continue
            img = cv2.imread(str(ROOT / ip))
            lab = cv2.imread(str(W.CLEAN / "train" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED)
            dets = raw_tile_dets(model, img, e["imgsz"])
            for rule in ("now", "ctx"):
                sel = merge(dets, rule)
                if not sel:
                    continue
                m = W.match(lab, np.array([d["box"] for d in sel]), np.array([d["s_rank"] for d in sel]))
                for i in ii:
                    p = m.get(int(rows[i]["instance_id"]))
                    if p is not None:
                        d = sel[p]
                        preds[rule][i] = dict(k0=d["k"][0].tolist(), c0=float(d["kc"][0]), k1=d["k"][1].tolist(), c1=float(d["kc"][1]))
                        if rule == "now":
                            tile_of[i] = d["t"]
            # 상한: '지금' 규칙으로 찾은 딸기마다, 그 딸기 묶음에서 오차가 가장 작은 예측
            for i in ii:
                if i not in preds["now"] or int(rows[i]["k0_v"]) == 0:
                    if i in preds["now"]:
                        preds["oracle"][i] = preds["now"][i]
                    continue
                r = rows[i]
                g = (W.box_of(r), np.array([float(r["k0_x"]), float(r["k0_y"])]))
                cand = [d for d in dets if W.iou(d["box"], g[0]) >= 0.5]
                d = min(cand, key=lambda d: np.hypot(*(d["k"][0] - g[1]))) if cand else None
                preds["oracle"][i] = preds["now"][i] if d is None else dict(k0=d["k"][0].tolist(), c0=float(d["kc"][0]), k1=d["k"][1].tolist(), c1=float(d["kc"][1]))
    return preds, tile_of


def as_arrays(preds, rows):
    n = len(rows)
    e0, e1, c0 = np.full(n, np.inf), np.full(n, np.inf), np.zeros(n)
    for i, v in preds.items():
        r, s = rows[i], float(np.sqrt(float(rows[i]["mask_area"])))
        c0[i] = v["c0"]
        if int(r["k0_v"]) > 0:
            e0[i] = np.hypot(v["k0"][0] - float(r["k0_x"]), v["k0"][1] - float(r["k0_y"])) / s
        if int(r["k1_v"]) > 0:
            e1[i] = np.hypot(v["k1"][0] - float(r["k1_x"]), v["k1"][1] - float(r["k1_y"])) / s
    det = np.zeros(n, bool)
    det[list(preds)] = True
    return dict(e0=e0, e1=e1, c0=c0, det=det)


def med(e):
    return dict(n=int(len(e)), median=float(np.median(e)) if len(e) else None, pck10=float((e <= .1).mean()) if len(e) else None)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = W.rows_train()
    fo = W.folds(rows)
    V = np.array([int(r["k0_v"]) for r in rows])
    K1 = np.array([int(r["k1_v"]) for r in rows])
    vis = np.where(V == 2)[0]
    ims = [r["image_path"] for r in rows]
    uniq = sorted(set(ims))
    by = {u: np.array([i for i, x in enumerate(ims) if x == u]) for u in uniq}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([by[uniq[j]] for j in rng.integers(len(uniq), size=len(uniq))]) for _ in range(2000)]
    R = {}

    # A
    R["A_edge"] = {}
    for name in ("tile512", "tile768"):
        p = {}
        for k in range(W.K):
            p.update({int(i): v for i, v in json.loads((W.RUNS / f"{name}_f{k}" / "done.json").read_text(encoding="utf-8"))["preds"].items()})
        d = Rp.load(name, rows)
        edge = np.array([i in p and on_edge(p[i]["k0"]) for i in vis])
        e = d["e0"][vis]
        R["A_edge"][name] = dict(n_visible=int(len(vis)), n_edge=int(edge.sum()), edge=med(e[edge]), rest=med(e[~edge]),
                                 miss_share_edge=float((edge & (e > .1)).sum() / max((e > .1).sum(), 1)))

    # B
    gt_box_k0, gt_ctx = 0, 0
    for i in vis:
        r = rows[i]
        b = W.box_of(r)
        k0 = (float(r["k0_x"]), float(r["k0_y"]))
        bk = (min(b[0], k0[0]), min(b[1], k0[1]), max(b[2], k0[0]), max(b[3], k0[1]))
        gt_box_k0 += any(inside(bk, t, 0) and inside((k0[0] - 8, k0[1] - 8, k0[0] + 8, k0[1] + 8), (t[0], t[1]), 0) for t in TILES)
        gt_ctx += any(inside(ctx_window(b), t) for t in TILES)
    R["B_coverage"] = dict(n_visible=int(len(vis)), tile_has_box_and_k0=gt_box_k0 / len(vis), tile_has_full_context=gt_ctx / len(vis))

    # C
    labs = {(r["image_path"], r["instance_id"]): r for r in rows}
    tot = lost = 0
    for ip in sorted(fo):
        lab = cv2.imread(str(W.CLEAN / "train" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED)
        for ty in W.TY:
            for tx in W.TX:
                for iid, (a1, b1, a2, b2) in W.gt_boxes(lab).items():
                    cx1, cy1, cx2, cy2 = max(a1 - tx, 0), max(b1 - ty, 0), min(a2 - tx, W.TILE), min(b2 - ty, W.TILE)
                    if cx2 <= cx1 or cy2 <= cy1 or (cx2 - cx1) * (cy2 - cy1) < 0.5 * (a2 - a1) * (b2 - b1):
                        continue
                    r = labs.get((ip, str(iid)))
                    if r is None or int(r["k0_v"]) != 2:
                        continue
                    tot += 1
                    px, py = float(r["k0_x"]) - tx, float(r["k0_y"]) - ty
                    lost += not (0 <= px < W.TILE and 0 <= py < W.TILE)
    ctot = clost = 0
    for r in rows:
        if int(r["k0_v"]) != 2:
            continue
        mx, my, s = W.geom(W.box_of(r))
        ctot += 1
        clost += not (mx - s / 2 <= float(r["k0_x"]) < mx + s / 2 and my - s / 2 <= float(r["k0_y"]) < my + s / 2)
    R["C_labels"] = dict(tile_visible_k0_instances=tot, tile_written_invisible=lost, tile_share=lost / max(tot, 1),
                         crop_visible_k0=ctot, crop_outside=clost, crop_share=clost / max(ctot, 1))

    # D
    R["D_merge"] = {}
    base = Rp.load("c384", rows)
    Bc = [Rp.stats(base, V, K1, b) for b in boots]
    for name in ("tile512", "tile768"):
        preds, tile_of = run_merges(name, rows, fo)
        saved = Rp.load(name, rows)
        D = {r: as_arrays(p, rows) for r, p in preds.items()}
        same = np.allclose(np.where(np.isfinite(D["now"]["e0"]), D["now"]["e0"], -1), np.where(np.isfinite(saved["e0"]), saved["e0"], -1), atol=1e-4)
        out = dict(reproduces_saved=bool(same))
        Bn = {r: [Rp.stats(D[r], V, K1, b) for b in boots] for r in D}
        full = {r: Rp.stats(D[r], V, K1, np.arange(len(rows))) for r in D}
        full["c384"], Bn["c384"] = Rp.stats(base, V, K1, np.arange(len(rows))), Bc
        for r in D:
            out[r] = dict(median=full[r]["median"], pck10=full[r]["pck10"], auc=full[r]["auc"], hold95=full[r]["hold95"])
            for ref in ("now", "c384"):
                if r != ref:
                    dd = [x["median"] - y["median"] for x, y in zip(Bn[r], Bn[ref])]
                    out[r][f"diff_vs_{ref}"] = dict(diff=full[r]["median"] - full[ref]["median"], ci=[float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))])
        R["D_merge"][name] = out

    # E
    h = np.array([float(rows[i]["y2"]) - float(rows[i]["y1"]) + 1 for i in vis])
    cuts = np.percentile(h, [100 / 3, 200 / 3])
    R["E_size"] = dict(height_cuts_px=[float(c) for c in cuts], bins={})
    for name in ("full_cr", "tile512", "tile768", "c384"):
        e = Rp.load(name, rows)["e0"][vis]
        R["E_size"]["bins"][name] = [med(e[h < cuts[0]]), med(e[(h >= cuts[0]) & (h < cuts[1])]), med(e[h >= cuts[1]])]

    OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(R, ensure_ascii=False, indent=1))


def fig():
    """발표용 그림: 경계에 붙은 예시 1개 · 합치는 규칙별 오차 · 숫자 세 개."""
    import matplotlib.pyplot as plt
    import w13_figs as F
    from w13_figs import BLUE, GRID, INK, MUTE, ORANGE, TEAL
    R = json.loads(OUT.read_text(encoding="utf-8"))
    rows = W.rows_train()
    p = {}
    for k in range(W.K):
        p.update({int(i): v for i, v in json.loads((W.RUNS / f"tile512_f{k}" / "done.json").read_text(encoding="utf-8"))["preds"].items()})
    # 예시: 위쪽 경계(y=244)에 붙은 보임 딸기 중 정답 절단점이 경계 위에 있는 것, 오차 중앙값에 가장 가까운 것 (고르는 규칙 고정)
    cand = []
    for i, v in p.items():
        r = rows[i]
        if int(r["k0_v"]) == 2 and abs(v["k0"][1] - 244) <= 1.5 and float(r["k0_y"]) < 244:
            e = np.hypot(v["k0"][0] - float(r["k0_x"]), v["k0"][1] - float(r["k0_y"])) / np.sqrt(float(r["mask_area"]))
            cand.append((e, i))
    cand.sort()
    e_ex, i_ex = cand[len(cand) // 2]
    r, v = rows[i_ex], p[i_ex]
    img = cv2.cvtColor(cv2.imread(str(ROOT / r["image_path"])), cv2.COLOR_BGR2RGB)
    b = W.box_of(r)
    h = b[3] - b[1]
    y0, y1 = int(max(b[1] - 1.6 * h, 0)), int(min(b[3] + 0.4 * h, IMH))
    cx = (b[0] + b[2]) / 2
    half = (y1 - y0) * 0.5
    x0, x1 = int(max(cx - half, 0)), int(min(cx + half, IMW))

    f = F.new("타일이 크롭보다 낮았던 이유 — 줄기가 잘린 조각의 답을 골랐다",
              "학습 사진 3-fold · 줄기 보이는 딸기 221개 · 같은 타일 512 모델에서 조각을 고르는 규칙만 바꿔 다시 채점 (다시 학습하지 않음)")
    ax = f.add_axes([0.05, 0.13, 0.24, 0.62])
    ax.imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
    ax.axhline(244, color="white", lw=2.5, ls=(0, (6, 4)))
    ax.text(x0 + 6, 244 - 8, "조각 경계 (y=244)", color=INK, fontsize=15, fontweight="bold", va="bottom",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))
    ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], h, fill=False, ec="white", lw=2))
    ax.scatter([float(r["k0_x"])], [float(r["k0_y"])], s=200, facecolor="none", edgecolor="white", lw=3.5, zorder=5)
    ax.scatter([v["k0"][0]], [v["k0"][1]], s=330, marker="x", color="white", lw=8, zorder=6)
    ax.scatter([v["k0"][0]], [v["k0"][1]], s=300, marker="x", color=ORANGE, lw=4.5, zorder=7)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.axis("off")
    ax.set_title("예시: 아래 조각은 딸기를 온전히 봤지만\n자를 점(흰 원)은 조각 밖 → 답(주황 X)이 경계에 붙음", loc="left", fontsize=16, color=INK, fontweight="bold", pad=8)

    D = R["D_merge"]["tile512"]
    ax = f.add_axes([0.35, 0.25, 0.27, 0.50])
    names = ["타일 · 지금 규칙 (박스만 봄)", "타일 · 맥락을 담은 조각 우선", "타일 · 정답으로 고름 (상한)", "크롭 384"]
    vals = [D["now"]["median"], D["ctx"]["median"], D["oracle"]["median"], D["now"]["median"] - D["now"]["diff_vs_c384"]["diff"]]
    y = np.arange(4)[::-1] * 1.4
    ax.barh(y, vals, 0.55, color=[BLUE, BLUE, BLUE, TEAL], zorder=3)
    for yi, vi, nm in zip(y, vals, names):
        ax.text(vi + 0.003, yi, f"{vi:.3f}", va="center", fontsize=17, color=INK)
        ax.text(0, yi + 0.36, nm, va="bottom", fontsize=16, color=INK)
    ax.set_yticks([])
    ax.set_ylim(-0.5, y[0] + 0.9)
    ax.set_xlim(0, 0.16)
    ax.set_xticks([0, 0.05, 0.10, 0.15])
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.set_title("자를 점 오차 중앙값 (작을수록 좋음)", loc="left", fontsize=18, fontweight="bold", color=INK, pad=12)
    c = D["ctx"]["diff_vs_now"]
    o = D["oracle"]["diff_vs_c384"]
    f.text(0.35, 0.165, f"맥락 규칙(정답을 안 씀): {c['diff']:+.3f} (95% {c['ci'][0]:+.3f} ~ {c['ci'][1]:+.3f})\n"
           f"정답으로 고른 상한 vs 크롭: {o['diff']:+.3f} (95% {o['ci'][0]:+.3f} ~ {o['ci'][1]:+.3f}) → 차이 없음",
           fontsize=15, color=INK, va="top")

    A, B, C = R["A_edge"]["tile512"], R["B_coverage"], R["C_labels"]
    facts = [(f"{100 * A['n_edge'] / A['n_visible']:.0f}%", f"답한 자를 점이 조각 경계선에\n붙은 딸기 ({A['n_edge']}/{A['n_visible']})",
              f"이 딸기들 오차 {A['edge']['median']:.2f} · 나머지 {A['rest']['median']:.2f}"),
             (f"{100 * C['tile_share']:.0f}%", "학습 조각에서 보이는 자를 점이\n조각 밖이라 '안 보임'으로 학습됨",
              f"크롭 {100 * C['crop_share']:.0f}% · 안 보임 AUC {D['now']['auc']:.2f} → 맥락 규칙 {D['ctx']['auc']:.2f}"),
             (f"{100 * B['tile_has_full_context']:.0f}%", "크롭만큼의 맥락(딸기 위 1배 높이)을\n통째로 담은 조각이 있는 딸기",
              f"딸기+자를 점만은 {100 * B['tile_has_box_and_k0']:.0f}% · 겹침 264px 로 부족")]
    for q, (big, t1, t2) in enumerate(facts):
        yy = 0.69 - q * 0.21
        f.text(0.665, yy, big, fontsize=40, fontweight="bold", color=ORANGE if q < 2 else BLUE, va="center")
        f.text(0.745, yy + 0.022, t1, fontsize=16, color=INK, va="center", linespacing=1.3)
        f.text(0.745, yy - 0.052, t2, fontsize=14, color=MUTE, va="center")
    f.text(0.05, 0.045, "상한은 정답으로 조각을 고른 값이라 실제로는 못 쓴다 — '타일 모델 자체는 크롭만큼 맞힐 수 있다'는 뜻. "
           "768 확대 타일은 batch(10 vs 24)도 달라 확대 효과를 따로 말할 수 없다.", fontsize=14, color=MUTE)
    F.save(f, "tile_why.png")


if __name__ == "__main__":
    fig() if sys.argv[1:] == ["fig"] else main()
