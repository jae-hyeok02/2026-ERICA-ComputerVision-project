"""13주차 모듈 D 발표(10분)용 그림 — 슬라이드 제목은 덱이 달고, 그림은 증거만 담는다(제목 없음, 큰 글씨, 같은 색 약속).

  python eval/w13_fig_d_slides.py      # → results/week13/d_slides/*.png

색 약속(모든 그림 같음): 타원 피팅 = 파랑, 한쪽 벌점 타원 = 주황, 딸기 모양 = 청록, 복원 안 함 = 회색.
이름에 주차를 붙이지 않는다 — 12주차 발표에서 타원 피팅은 13주차 예정으로만 말했다(사용자 지시 2026-11-27).
수치 출처: results/week12/d_view/flip_by_visibility.csv, results/week13/d_amodal/{metrics,ci,value,net}.json
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

import w13_figs as F
from w13_figs import BLUE, GRID, INK, MUTE, ORANGE, ROOT, TEAL

OUT = ROOT / "results" / "week13" / "d_slides"
GRAY = "#9a9d8f"
COL = {"none": GRAY, "hull12": BLUE, "ellipse13": ORANGE, "shape13": TEAL}
KO = {"none": "복원 안 함", "hull12": "타원 피팅", "ellipse13": "한쪽 벌점 타원", "shape13": "딸기 모양"}
DM = ROOT / "results" / "week13" / "d_amodal"
plt.rcParams.update({"font.size": 22})


CLEAN = True          # 발표 덱용: 그림 아래 설명 글을 넣지 않는다 (설명은 발표자 노트로)


def note(f, *a, **k):
    if not CLEAN:
        f.text(*a, **k)


def fig(w=16, h=9):
    return plt.figure(figsize=(w, h), dpi=120)


def save(f, name):
    OUT.mkdir(parents=True, exist_ok=True)
    f.savefig(OUT / name, bbox_inches="tight", pad_inches=0.12)        # 위아래 빈 띠 없이 (덱에서 그림을 꽉 채우게)
    plt.close(f)
    print("->", OUT / name)


def why():
    rows = [r for r in csv.DictReader(open(ROOT / "results" / "week12" / "d_view" / "flip_by_visibility.csv", encoding="utf-8")) if r["split"] == "train"]
    pct = lambda s: 100 * int(s.split("/")[0]) / max(int(s.split("/")[1]), 1)  # noqa: E731
    lab = [("안 가림" if r["true_vis"].startswith("1.00") else "~".join(f"{round(100 * float(t))}" for t in r["true_vis"].split("-")) + "%") for r in rows]
    miss = [pct(r["ripe_to_not"]) for r in rows]
    false = [pct(r["not_ripe_to_ripe"]) for r in rows]
    f = fig()
    ax = f.add_axes([0.08, 0.16, 0.88, 0.72])
    x = np.arange(len(lab))
    ax.bar(x - 0.2, miss, 0.38, color=ORANGE, label="완숙인데 '아직'이라 함 (놓침)", zorder=3)
    ax.bar(x + 0.2, false, 0.38, color=BLUE, label="덜 익었는데 '완숙'이라 함 (잘못 땀)", zorder=3)
    for xi, a, b in zip(x, miss, false):
        ax.text(xi - 0.2, a + 0.4, f"{a:.0f}%", ha="center", fontsize=22, color=INK)
        ax.text(xi + 0.2, b + 0.4, f"{b:.0f}%", ha="center", fontsize=22, color=INK)
    ax.set_xticks(x, lab, fontsize=24, color=INK)
    ax.set_xlabel("보이는 비율 (작을수록 많이 가림)", fontsize=22)
    ax.set_ylabel("숙도 판정이 바뀐 비율", fontsize=22)
    ax.set_ylim(0, 19)
    ax.set_yticks([])                               # 막대마다 % 가 적혀 있어 눈금은 되풀이다
    for sp in ("left", "top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc="upper right", frameon=False, fontsize=22)
    note(f, 0.08, 0.04, "12주차 합성 실험(학습 사진): 안 가린 딸기의 판정을 기준으로, 일부러 가렸을 때 판정이 바뀐 비율", fontsize=17, color=MUTE)
    save(f, "01_why.png")


def method():
    import w13_amodal as W
    par = W.to_np(json.loads((DM / "params.json").read_text(encoding="utf-8")))
    base = W.full_berries("val")
    S = W.make_samples(base, 200, per=6)
    cand = []
    for i, s in enumerate(S):
        if s["kind"] == "leaf" and 0.45 <= s["tv"] < 0.65:
            full = base[s["bi"]]["mask"]
            io = {m: (W.restore(m, s["vis"], par) & full).sum() / (W.restore(m, s["vis"], par) | full).sum() for m in ("hull12", "shape13")}
            cand.append((io["shape13"] - io["hull12"], i))
    cand.sort()
    _, i = cand[len(cand) // 2]                    # 고르는 규칙 고정: 잎 가림·보이는 비율 45~65% 중 개선폭이 중앙값인 예
    s = S[i]
    b = base[s["bi"]]
    full, vis = b["mask"], s["vis"]
    img = cv2.cvtColor(cv2.imread(str(ROOT / b["image"])), cv2.COLOR_BGR2RGB)
    H, Wd = full.shape
    canvas = np.zeros((H, Wd, 3), np.uint8)
    y0, x0 = b["y0"], b["x0"]
    ys, ye, xs, xe = max(y0, 0), min(y0 + H, img.shape[0]), max(x0, 0), min(x0 + Wd, img.shape[1])
    canvas[ys - y0:ye - y0, xs - x0:xe - x0] = img[ys:ye, xs:xe]
    occ = full & ~vis
    base_img = canvas.copy()
    base_img[occ] = (0.35 * base_img[occ] + 0.65 * np.array([120, 140, 110])).astype(np.uint8)   # 합성 가림(회녹색)
    yy, xx = np.nonzero(full)
    m = int(0.35 * max(np.ptp(yy), np.ptp(xx)))
    cy0, cy1, cx0, cx1 = max(yy.min() - m, 0), min(yy.max() + m, H), max(xx.min() - m, 0), min(xx.max() + m, Wd)
    panels = [("가린 딸기 (회녹색 = 합성 가림)", None)] + [(KO[k], k) for k in ("hull12", "ellipse13", "shape13")]
    f = fig()
    for q, (t, k) in enumerate(panels):
        ax = f.add_axes([0.02 + q * 0.245, 0.17, 0.225, 0.7])
        im = base_img.copy()
        if k is None:
            F.outline(im, vis, (255, 255, 255), 3)
        else:
            r = W.restore(k, vis, par)
            F.outline(im, full, (255, 255, 255), 3, dash=True)
            F.outline(im, r, F.rgb(COL[k]), 5)
            iou = (r & full).sum() / (r | full).sum()
            ax.text(0.5, -0.07, f"IoU {iou:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=30, fontweight="bold", color=COL[k])
        ax.imshow(im[cy0:cy1, cx0:cx1], interpolation="bicubic")
        ax.axis("off")
        ax.set_title(t, fontsize=21, color=INK, fontweight="bold", pad=10)
    note(f, 0.02, 0.03, "흰 점선 = 원래(정답) 모양 · 색 선 = 각 방법이 되살린 모양 · 예시 고르는 규칙: 잎 가림·보이는 비율 45~65% 중 개선폭이 중앙값인 딸기",
           fontsize=16, color=MUTE)
    f.text(0.02, 0.93, "흰 점선 = 원래(정답) 모양", fontsize=20, color=INK)
    save(f, "02_method.png")


def prior():
    p = json.loads((DM / "params.json").read_text(encoding="utf-8"))
    pr = p["prof"]
    mean, modes, sd = np.array(pr["mean"]), np.array(pr["modes"]), np.array(pr["sd"])
    g = np.linspace(0, 2 * np.pi, len(mean), endpoint=False)
    bscale = np.exp(p["asp_mu"])

    def xy(r):
        u, v = r * np.cos(g), r * np.sin(g) * bscale
        return np.r_[u, u[:1]], -np.r_[v, v[:1]]          # 끝(좁은 쪽)이 아래로
    f = fig()
    ax = f.add_axes([0.03, 0.08, 0.42, 0.84])
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t) * bscale, color=BLUE, lw=4, ls=(0, (6, 4)), label="타원")
    x, y = xy(mean)
    ax.fill(x, y, color=TEAL, alpha=0.25)
    ax.plot(x, y, color=TEAL, lw=5, label="딸기 1,005개 평균 윤곽")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.06), frameon=False, fontsize=22, ncol=2)
    note(f, 0.24, 0.035, "끝이 좁은 원뿔꼴 → 타원으로는 끝과 어깨가 안 맞는다", ha="center", fontsize=21, color=INK)
    for j in range(2):
        ax2 = f.add_axes([0.5 + j * 0.25, 0.2, 0.22, 0.62])
        for k, c, ls in ((-2, MUTE, (0, (5, 3))), (0, TEAL, "-"), (2, MUTE, "-")):      # 주황은 한쪽 벌점 타원 색이라 쓰지 않는다
            x, y = xy(mean + k * sd[j] * modes[j])
            ax2.plot(x, y, color=c, lw=4 if k == 0 else 3, ls=ls)
        ax2.set_aspect("equal")
        ax2.axis("off")
        f.text(0.61 + j * 0.25, 0.86, f"주성분 {j + 1}: {'길이·폭 비율' if j == 0 else '끝 뾰족함'}", fontsize=22, color=INK, ha="center", fontweight="bold")
    note(f, 0.5, 0.1, "회색 실선·점선 = 평균에서 ±2 표준편차 · 주성분 4개로 딸기마다 모양을 맞춘다", fontsize=17, color=MUTE)
    save(f, "03_prior.png")


def result():
    """평균 막대 + 95% 구간(딸기 단위 부트스트랩) + 시험마다 비교(점 하나 = 시험 하나). 출처 trials.json (eval/w13_amodal.py trials)."""
    T = json.loads((DM / "trials.json").read_text(encoding="utf-8"))
    C = json.loads((DM / "ci.json").read_text(encoding="utf-8"))["pairs"]
    ms = ["none", "hull12", "ellipse13", "shape13"]
    Q = T["methods"]
    cols = [("모양 IoU (클수록 좋음)", "iou", "{:.3f}", 1.0), ("가시율 오차 (작을수록 좋음)", "vis", "{:.3f}", 0.32)]
    f = fig()
    for j, (t, k, fm, top) in enumerate(cols):
        ax = f.add_axes([0.05 + j * 0.31, 0.2, 0.255, 0.62])
        v = [Q[m][f"{k}_mean"] for m in ms]
        lo = [Q[m][f"{k}_mean"] - Q[m][f"{k}_ci"][0] for m in ms]
        hi = [Q[m][f"{k}_ci"][1] - Q[m][f"{k}_mean"] for m in ms]
        ax.bar(range(4), v, 0.66, color=[COL[m] for m in ms], zorder=3)
        ax.errorbar(range(4), v, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=2.5, capsize=8, zorder=4)
        for x, y in enumerate(v):
            ax.text(x, y + hi[x] + top * 0.02, fm.format(y), ha="center", fontsize=22, color=INK, fontweight="bold" if ms[x] == "shape13" else "normal")
        ax.set_ylim(0, top * 1.14)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(t, fontsize=23, color=INK, fontweight="bold", loc="left", pad=12)
    # 시험마다 비교: 가로 = 타원 피팅, 세로 = 딸기 모양. 대각선 위 = 딸기 모양이 더 정확
    occ = [i for i, k in enumerate(T["kind"]) if k != "full"]
    a, b = np.array(Q["hull12"]["iou"])[occ], np.array(Q["shape13"]["iou"])[occ]
    w = T["shape13_beats_hull12"]
    ax = f.add_axes([0.70, 0.2, 0.27 * 9 / 16, 0.62])
    ax.scatter(a, b, s=9, color=TEAL, alpha=0.35, linewidths=0, zorder=3)
    ax.plot([0.2, 1], [0.2, 1], color=INK, lw=2, ls=(0, (5, 3)), zorder=4)
    ax.set_xlim(0.2, 1)
    ax.set_ylim(0.2, 1)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.tick_params(labelsize=16, length=0)
    ax.set_xlabel("타원 피팅 IoU", fontsize=18)
    ax.set_ylabel("딸기 모양 IoU", fontsize=18)
    ax.text(0.98, 0.24, f"대각선 위 = 딸기 모양이 더 정확\n{w['better']:,} / {w['n']:,}번 ({100 * w['better'] / w['n']:.0f}%)", fontsize=17, color=INK, va="bottom", ha="right",
            fontweight="bold", zorder=6, bbox=dict(facecolor=F.BG, edgecolor="none", pad=3))
    ax.set_title("시험마다 비교", fontsize=23, color=INK, fontweight="bold", loc="left", pad=12)
    xs = [0.05, 0.19, 0.33, 0.50]
    for q, m in enumerate(ms):
        f.add_artist(plt.Rectangle((xs[q], 0.1), 0.018, 0.035, color=COL[m], transform=f.transFigure))
        f.text(xs[q] + 0.025, 0.117, KO[m], fontsize=19, color=INK, va="center")
    c = C["shape13-hull12@0.25-0.98"]
    note(f, 0.05, 0.03, f"검증 사진 95개 × 가림 18가지 = 1,710번 · 딸기 모양이 타원 피팅보다 IoU {c['diff']:+.3f} (95% {c['ci'][0]:+.3f} ~ {c['ci'][1]:+.3f}) · 정답: 원래 마스크를 잘라 만든 합성 가림",
           fontsize=16, color=MUTE)
    save(f, "04_result.png")


def bins():
    M = json.loads((DM / "metrics.json").read_text(encoding="utf-8"))["val"]["methods"]
    C = json.loads((DM / "ci.json").read_text(encoding="utf-8"))["pairs"]
    ms = ["none", "hull12", "ellipse13", "shape13"]
    T = json.loads((DM / "trials.json").read_text(encoding="utf-8"))["methods"]
    lab = [f"{a}\n({b['n']}번)" for a, b in zip(["25~50%", "50~70%", "70~85%", "85~98%"], T["hull12"]["bins"])]
    f = fig()
    ax = f.add_axes([0.08, 0.2, 0.62, 0.7])
    for q, m in enumerate(ms):
        y = [b["iou"] for b in M[m]["bins"]]
        lo = [b["iou"] - b["iou_ci"][0] for b in T[m]["bins"]]
        hi = [b["iou_ci"][1] - b["iou"] for b in T[m]["bins"]]
        xx = np.arange(4) + (q - 1.5) * 0.04                      # 겹치지 않게 살짝 옆으로
        ax.errorbar(xx, y, yerr=[lo, hi], fmt="-o", color=COL[m], lw=5 if m == "shape13" else 3.5, ms=13, elinewidth=2.5, capsize=6, zorder=3, label=KO[m])
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=21, labelcolor=INK)
    c = C["shape13-hull12@0.25-0.5"]
    y0, y1 = M["hull12"]["bins"][0]["iou"], M["shape13"]["bins"][0]["iou"]
    ax.annotate("", xy=(-0.16, y1), xytext=(-0.16, y0), arrowprops=dict(arrowstyle="<->", color=INK, lw=2.5))
    if not CLEAN:                                   # 발표용(CLEAN)에서는 제목이 +0.092 를 말하고 구간은 노트로 → 그림 안 설명을 뺀다
        ax.text(0.1, y0 - 0.05, f"딸기 모양이 타원 피팅보다 +{c['diff']:.3f}\n(95% +{c['ci'][0]:.3f} ~ +{c['ci'][1]:.3f})", va="top", fontsize=20, color=INK,
                bbox=dict(facecolor=F.BG, edgecolor="none", pad=4), zorder=5)
    ax.set_xticks(range(4), lab, fontsize=21, color=INK)
    ax.set_xlabel("보이는 비율 (작을수록 많이 가림) · 세로 막대 = 95% 구간", fontsize=21)
    ax.set_ylabel("모양 IoU", fontsize=22)
    ax.set_ylim(0.38, 0.97)
    ax.set_xlim(-0.35, 3.2)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.tick_params(length=0)
    e = C["ellipse13-hull12@0.25-0.5"]
    e2 = C["ellipse13-hull12@0.85-0.98"]
    note(f, 0.08, 0.05, f"많이 가릴수록 차이가 커진다 · 한쪽 벌점 타원은 많이 가린 경우만 낫다(25~50% {e['diff']:+.3f}, 85~98% {e2['diff']:+.3f}) · 검증 1,710번",
           fontsize=16, color=MUTE)
    save(f, "05_bins.png")


def real():
    import w13_amodal as W
    par = W.to_np(json.loads((DM / "params.json").read_text(encoding="utf-8")))
    items = []
    for ip in W.images("val"):
        lab = cv2.imread(str(W.CLEAN / "val" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED)
        for i in np.unique(lab):
            if i == 0:
                continue
            m = lab == i
            ys, xs = np.nonzero(m)
            if len(xs) < 3500 or xs.min() < 60 or ys.min() < 60 or xs.max() > lab.shape[1] - 60 or ys.max() > lab.shape[0] - 60:
                continue
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            sol = len(xs) / max(cv2.contourArea(cv2.convexHull(np.vstack(cs))), 1)
            if 0.55 < sol < 0.86:
                items.append((sol, ip, int(i)))
    items.sort()
    sel = items[:: max(1, len(items) // 8)][:8][::2]          # w13_figs 의 8개 중 하나 건너 4개 (고르는 규칙 고정)
    f = fig()
    for q, (sol, ip, i) in enumerate(sel):
        img = cv2.cvtColor(cv2.imread(str(ROOT / ip)), cv2.COLOR_BGR2RGB)
        m = cv2.imread(str(W.CLEAN / "val" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED) == i
        im = img.copy()
        F.outline(im, W.restore("hull12", m), F.rgb(BLUE), 3)
        F.outline(im, W.restore("shape13", m, par), F.rgb(TEAL), 4)
        F.outline(im, m, (255, 255, 255), 2)
        ys, xs = np.nonzero(W.restore("shape13", m, par) | m)
        s = int(max(np.ptp(ys), np.ptp(xs)) * 0.62)
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        crop = im[max(cy - s, 0):cy + s, max(cx - s, 0):cx + s]
        ax = f.add_axes([0.02 + q * 0.245, 0.14, 0.23, 0.78])
        ax.imshow(crop, interpolation="bicubic")
        ax.axis("off")
    note(f, 0.02, 0.05, "흰 선 = 보이는 딸기 · 파랑 = 타원 피팅 · 청록 = 딸기 모양 · 검증 사진, 가린 정도 순으로 고르게 뽑음 · 정답 없음(눈으로 확인)", fontsize=17, color=MUTE)
    save(f, "06_real.png")


def value():
    p = DM / "value.json"
    if not p.exists():
        return
    V = json.loads(p.read_text(encoding="utf-8"))["train"]
    S = V["strategies"]
    rows = [("median_all", "지금: 모든 프레임 중앙값", GRAY), ("max_est_hull12", "타원 피팅 D로 가장 잘 보이는 1장", BLUE),
            ("max_est_shape13", "딸기 모양 D로 가장 잘 보이는 1장", TEAL), ("max_true_vis", "(상한) 정답 가시율로 고른 1장", MUTE)]
    f = fig()
    for j, (k, t) in enumerate((("false_ripe_n", "덜 익은 딸기를 '완숙'이라 함 (개)"), ("miss", "완숙을 놓침 (개)"))):
        ax = f.add_axes([0.33 + j * 0.35, 0.2, 0.27, 0.62])
        v = [S[r[0]][k] if k != "miss" else S[r[0]]["n_pos"] - S[r[0]]["ripe_hit_n"] for r in rows]
        ax.barh(range(4)[::-1], v, 0.62, color=[r[2] for r in rows], zorder=3)
        for y, x in zip(range(4)[::-1], v):
            ax.text(x, y, f" {x}", va="center", fontsize=22, color=INK)
        ax.set_yticks(range(4)[::-1], [r[1] for r in rows] if j == 0 else [""] * 4, fontsize=20, color=INK)
        ax.tick_params(length=0)
        ax.set_title(t, fontsize=22, color=INK, fontweight="bold", loc="left", pad=10)
        ax.xaxis.grid(True, color=GRID, zorder=0)
        ax.set_xlim(0, 19)
    n = S["median_all"]
    d = V["vs_median_all"]["max_est_shape13"]
    h = V["vs_median_all"]["max_est_hull12"]
    note(f, 0.03, 0.075, f"여러 프레임 합성 실험(eval/w13_d_value.py) · 딸기마다 8프레임 · 학습 사진 완숙 {n['n_pos']}개 · 덜 익음 {n['n_neg']:,}개", fontsize=16, color=MUTE)
    note(f, 0.03, 0.03, f"지금 방식과 J 차이: 타원 피팅 D {h['diff']:+.3f} (95% {h['ci'][0]:+.3f} ~ {h['ci'][1]:+.3f}) · 딸기 모양 D {d['diff']:+.3f} (95% {d['ci'][0]:+.3f} ~ {d['ci'][1]:+.3f})",
           fontsize=16, color=MUTE)
    save(f, "07_value.png")


def pick_example():
    """method() 와 같은 규칙: 잎 가림·보이는 비율 45~65% 중 개선폭(딸기 모양 - 타원 피팅)이 중앙값인 검증 표본."""
    import w13_amodal as W
    par = W.to_np(json.loads((DM / "params.json").read_text(encoding="utf-8")))
    base = W.full_berries("val")
    S = W.make_samples(base, 200, per=6)
    cand = []
    for i, s in enumerate(S):
        if s["kind"] == "leaf" and 0.45 <= s["tv"] < 0.65:
            full = base[s["bi"]]["mask"]
            io = {m: (W.restore(m, s["vis"], par) & full).sum() / (W.restore(m, s["vis"], par) | full).sum() for m in ("hull12", "shape13")}
            cand.append((io["shape13"] - io["hull12"], i))
    cand.sort()
    s = S[cand[len(cand) // 2][1]]
    b = base[s["bi"]]
    img = cv2.cvtColor(cv2.imread(str(ROOT / b["image"])), cv2.COLOR_BGR2RGB)
    H, Wd = b["mask"].shape
    canvas = np.zeros((H, Wd, 3), np.uint8)
    y0, x0 = b["y0"], b["x0"]
    ys, ye, xs, xe = max(y0, 0), min(y0 + H, img.shape[0]), max(x0, 0), min(x0 + Wd, img.shape[1])
    canvas[ys - y0:ye - y0, xs - x0:xe - x0] = img[ys:ye, xs:xe]
    return W, par, b["mask"], s["vis"], canvas


def evalflow():
    W, par, full, vis, canvas = pick_example()
    occ = full & ~vis
    occl = canvas.copy()
    occl[occ] = (0.35 * occl[occ] + 0.65 * np.array([120, 140, 110])).astype(np.uint8)
    r = W.restore("shape13", vis, par)
    iou = (r & full).sum() / (r | full).sum()
    yy, xx = np.nonzero(full)
    m = int(0.35 * max(np.ptp(yy), np.ptp(xx)))
    H, Wd = full.shape
    cy0, cy1, cx0, cx1 = max(yy.min() - m, 0), min(yy.max() + m, H), max(xx.min() - m, 0), min(xx.max() + m, Wd)
    a = canvas.copy()
    F.outline(a, full, (255, 255, 255), 4)
    b2 = occl.copy()
    F.outline(b2, vis, (255, 255, 255), 3)
    c = occl.copy()
    F.outline(c, r, F.rgb(TEAL), 5)
    d = occl.copy()
    F.outline(d, full, (255, 255, 255), 3, dash=True)
    F.outline(d, r, F.rgb(TEAL), 5)
    steps = [("1  완전한 딸기", "원래 모양을 안다", a), ("2  일부러 가림", "잎 · 직선 · 다른 딸기", b2),
             ("3  되살림", "보이는 부분만 보고", c), ("4  원래 모양과 비교", "IoU %.2f" % iou, d)]
    f = fig(16, 6.2)
    for q, (t, sub, im) in enumerate(steps):
        ax = f.add_axes([0.015 + q * 0.248, 0.2, 0.225, 0.62])
        ax.imshow(im[cy0:cy1, cx0:cx1], interpolation="bicubic")
        ax.axis("off")
        f.text(0.015 + q * 0.248, 0.9, t, fontsize=24, color=INK, fontweight="bold")
        f.text(0.015 + q * 0.248, 0.1, sub, fontsize=21, color=TEAL if q == 3 else MUTE, fontweight="bold" if q == 3 else "normal")
        if q < 3:
            f.text(0.245 + q * 0.248, 0.5, "\u2192", fontsize=34, color=MUTE, ha="center", va="center")
    save(f, "08_evalflow.png")


def real4():
    import w13_amodal as W
    par = W.to_np(json.loads((DM / "params.json").read_text(encoding="utf-8")))
    items = []
    for ip in W.images("val"):
        lab = cv2.imread(str(W.CLEAN / "val" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED)
        for i in np.unique(lab):
            if i == 0:
                continue
            mm = lab == i
            ys, xs = np.nonzero(mm)
            if len(xs) < 3500 or xs.min() < 60 or ys.min() < 60 or xs.max() > lab.shape[1] - 60 or ys.max() > lab.shape[0] - 60:
                continue
            cs, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            sol = len(xs) / max(cv2.contourArea(cv2.convexHull(np.vstack(cs))), 1)
            if 0.55 < sol < 0.86:
                items.append((sol, ip, int(i)))
    items.sort()
    sel = items[:: max(1, len(items) // 8)][:8][::2]
    f = fig(12, 10)
    for q, (sol, ip, i) in enumerate(sel):
        img = cv2.cvtColor(cv2.imread(str(ROOT / ip)), cv2.COLOR_BGR2RGB)
        mm = cv2.imread(str(W.CLEAN / "val" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED) == i
        im = img.copy()
        F.outline(im, W.restore("hull12", mm), F.rgb(BLUE), 3)
        F.outline(im, W.restore("shape13", mm, par), F.rgb(TEAL), 4)
        F.outline(im, mm, (255, 255, 255), 2)
        ys, xs = np.nonzero(W.restore("shape13", mm, par) | mm)
        s2 = int(max(np.ptp(ys), np.ptp(xs)) * 0.62)
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        crop = im[max(cy - s2, 0):cy + s2, max(cx - s2, 0):cx + s2]
        ax = f.add_axes([0.02 + (q % 2) * 0.49, 0.47 - (q // 2) * 0.45, 0.47, 0.43])
        ax.imshow(crop, interpolation="bicubic")
        ax.axis("off")
    f.text(0.02, 0.955, "흰 선 = 보이는 부분", fontsize=21, color=INK, va="center")
    f.text(0.3, 0.955, "파랑 = 타원 피팅", fontsize=21, color=BLUE, va="center", fontweight="bold")
    f.text(0.58, 0.955, "청록 = 딸기 모양", fontsize=21, color=TEAL, va="center", fontweight="bold")
    save(f, "06_real.png")


NETC = "#6b4c9a"     # 학습망 = 보라 (다른 방법 색과 겹치지 않게)


def net():
    p = DM / "net.json"
    if not p.exists():
        return
    R = json.loads(p.read_text(encoding="utf-8"))
    V = R["val"]
    lab = ["25~50%", "50~70%", "70~85%", "85~98%"]
    f = fig()
    ax = f.add_axes([0.07, 0.17, 0.4, 0.66])
    for k, c, t in (("shape13", TEAL, "딸기 모양"), ("net", NETC, "학습망 (U-Net)")):
        y = [bb["iou"] for bb in V[k]["bins"]]
        ax.plot(range(4), y, "-o", color=c, lw=4.5, ms=12, label=t, zorder=3)
    ax.set_xticks(range(4), lab, fontsize=20, color=INK)
    ax.set_xlabel("보이는 비율 (작을수록 많이 가림)", fontsize=19)
    ax.set_ylabel("모양 IoU", fontsize=19)
    ax.set_ylim(0.76, 1.0)
    ax.set_yticks([0.8, 0.85, 0.9, 0.95, 1.0])
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.tick_params(length=0)
    ax.legend(loc="lower right", frameon=False, fontsize=19, labelcolor=INK)
    ax.set_title("가림 정도별", fontsize=22, color=INK, loc="left", pad=12, fontweight="bold")
    ax2 = f.add_axes([0.6, 0.17, 0.36, 0.66])
    kinds = [("leaf", "잎"), ("edge", "직선"), ("berry", "다른 딸기")]
    L = R["loko"]
    for i, (k, t) in enumerate(kinds):
        y = 2 - i
        v1, v2, v3 = L[k]["shape13"], L[k]["net_all"], L[k]["net_unseen"]
        ax2.plot([min(v1, v3), max(v2, v3)], [y, y], color=GRID, lw=3, zorder=1)
        ax2.scatter([v1], [y], s=260, color=TEAL, zorder=3)
        ax2.scatter([v2], [y], s=260, color=NETC, zorder=3)
        ax2.scatter([v3], [y], s=260, facecolor=F.BG, edgecolor=NETC, linewidth=3.5, zorder=4)
        d = L[k]["unseen_minus_shape13"]["diff"]
        ax2.text(v3, y + 0.24, f"{d:+.3f}", ha="center", fontsize=18, color=INK)
    ax2.set_yticks([2, 1, 0], [t for _, t in kinds], fontsize=21, color=INK)
    ax2.set_ylim(-0.6, 2.7)
    ax2.set_xlim(0.78, 0.98)
    ax2.set_xlabel("모양 IoU", fontsize=19)
    ax2.xaxis.grid(True, color=GRID, zorder=0)
    ax2.tick_params(length=0)
    ax2.spines["left"].set_visible(False)
    ax2.set_title("본 적 없는 가림 종류에서도", fontsize=22, color=INK, loc="left", pad=12, fontweight="bold")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", ms=14, color=TEAL, label="딸기 모양"),
          Line2D([], [], marker="o", ls="", ms=14, color=NETC, label="학습망"),
          Line2D([], [], marker="o", ls="", ms=14, markerfacecolor=F.BG, markeredgecolor=NETC, markeredgewidth=3, label="학습망 (그 가림 빼고 학습)")]
    ax2.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.38, -0.13), ncol=3, frameon=False, fontsize=15, labelcolor=INK, columnspacing=0.8, handletextpad=0.3)
    save(f, "09_net.png")

# ------------------------------------------------------------------ 타원 피팅 결과 (처음 방법) — 2026-11-27 추가
def ellipse_res():
    """타원 피팅만 했을 때의 결과: 가림 정도 구간마다 '타원 피팅 IoU 가 그 구간 중앙값'인 시험 1개(고르는 규칙 고정, 잘 된 것만 고르지 않음)
    + 구간별 IoU 와 95% 구간(딸기 단위 부트스트랩). 출처 trials.json (eval/w13_amodal.py trials, 'ci' 와 같은 표본)."""
    import w13_amodal as W
    T = json.loads((DM / "trials.json").read_text(encoding="utf-8"))
    Q = T["methods"]["hull12"]
    par = W.to_np(json.loads((DM / "params.json").read_text(encoding="utf-8")))
    base = W.full_berries("val")
    S = W.make_samples(base, 200, per=6)
    assert len(S) == len(T["tv"]) and all(abs(s["tv"] - t) < 1e-9 for s, t in zip(S, T["tv"]))   # 같은 표본인지 확인
    iou = np.array(Q["iou"])
    picks = []
    for lo, hi in W.BINS[:3]:
        ii = [i for i, s in enumerate(S) if s["kind"] != "full" and lo <= s["tv"] < hi]
        ii.sort(key=lambda i: iou[i])
        picks.append(ii[len(ii) // 2])
    f = fig()
    for q, i in enumerate(picks):
        s = S[i]
        b = base[s["bi"]]
        full, vis = b["mask"], s["vis"]
        img = cv2.cvtColor(cv2.imread(str(ROOT / b["image"])), cv2.COLOR_BGR2RGB)
        H, Wd = full.shape
        canvas = np.zeros((H, Wd, 3), np.uint8)
        y0, x0 = b["y0"], b["x0"]
        ys, ye, xs, xe = max(y0, 0), min(y0 + H, img.shape[0]), max(x0, 0), min(x0 + Wd, img.shape[1])
        canvas[ys - y0:ye - y0, xs - x0:xe - x0] = img[ys:ye, xs:xe]
        occ = full & ~vis
        canvas[occ] = (0.35 * canvas[occ] + 0.65 * np.array([120, 140, 110])).astype(np.uint8)
        r = W.restore("hull12", vis, par)
        F.outline(canvas, full, (255, 255, 255), 3, dash=True)
        F.outline(canvas, r, F.rgb(BLUE), 5)
        yy, xx = np.nonzero(full | r)
        sw = int(1.35 * max(np.ptp(yy), np.ptp(xx)))               # 세 예시를 같은 크기 세로 직사각형(3:4)으로 — 슬라이드 높이를 채운다
        sh = sw * 4 // 3
        cy, cx = (yy.min() + yy.max()) // 2, (xx.min() + xx.max()) // 2
        pad = np.zeros((H + 2 * sh, Wd + 2 * sh, 3), np.uint8)
        pad[sh:sh + H, sh:sh + Wd] = canvas
        crop = pad[cy - sh // 2 + sh: cy + sh // 2 + sh, cx - sw // 2 + sh: cx + sw // 2 + sh]
        ax = f.add_axes([0.01 + q * 0.2, 0.16, 0.19, 0.19 * 16 / 9 * 4 / 3])
        ax.imshow(crop, interpolation="bicubic")
        ax.axis("off")
        ax.set_title(f"보이는 부분 {100 * s['tv']:.0f}%", fontsize=21, color=INK, fontweight="bold", pad=10)
        ax.text(0.5, -0.06, f"IoU {iou[i]:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=28, fontweight="bold", color=BLUE)
    f.text(0.01, 0.73, "흰 점선 = 원래(정답) 모양 · 파랑 = 타원 피팅 · 회녹색 = 일부러 가린 부분", fontsize=19, color=INK)
    ax = f.add_axes([0.64, 0.16, 0.35, 0.6])
    lab = ["25~50%", "50~70%", "70~85%", "85~98%", "안 가림"]
    v = [bb["iou"] for bb in Q["bins"]] + [Q["iou_full"]]
    lo = [bb["iou"] - bb["iou_ci"][0] for bb in Q["bins"]] + [0]
    hi = [bb["iou_ci"][1] - bb["iou"] for bb in Q["bins"]] + [0]
    ax.bar(range(5), v, 0.62, color=[BLUE] * 4 + [GRAY], zorder=3)
    ax.errorbar(range(4), v[:4], yerr=[lo[:4], hi[:4]], fmt="none", ecolor=INK, elinewidth=2.5, capsize=7, zorder=4)
    for x, y in enumerate(v):
        ax.text(x, y + hi[x] + 0.015, f"{y:.2f}", ha="center", fontsize=20, color=INK)
    ax.set_xticks(range(5), [f"{a}\n({b['n']}번)" for a, b in zip(lab[:4], Q["bins"])] + ["안 가림\n(95개)"], fontsize=16, color=INK)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([])
    for sp in ("left", "top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("타원 피팅 모양 IoU (막대 = 95% 구간)", fontsize=21, color=INK, fontweight="bold", loc="left", pad=12)
    save(f, "12_ellipse_result.png")


# ------------------------------------------------------------------ 깊이 카메라 — 2026-11-27 추가
DARK = "#1E3D2F"      # 덱의 진한 초록. 방법 색(파랑·주황·청록·보라)과 겹치지 않게 깊이 그림은 진한 초록·회색만 쓴다
LIGHT = "#cfc9b8"


def depth_err():
    """사진만 보는 깊이 모델 14종: 실제보다 몇 배 멀게 봤나 / 배율 한 번 맞춘 뒤 거리 오차. 출처 results/week13/depth_analysis.json"""
    from w13_fig_depth import KOD
    A = json.loads((ROOT / "results" / "week13" / "depth_analysis.json").read_text(encoding="utf-8"))
    Mo, Ba = A["models"], A["baseline"]
    names = sorted(Mo, key=lambda n: Mo[n]["known"]["cal"]["mae"])
    best = names[0]
    y = np.arange(len(names))[::-1]
    f = fig()
    panels = [("실제보다 몇 배 멀게 봤나", [1 + Mo[n]["known"]["bias"] for n in names], "×{:.1f}", 1.0, "실제 거리"),
              ("배율을 한 번 맞춘 뒤 거리 오차", [Mo[n]["known"]["cal"]["mae"] for n in names], "{:.0f}mm", Ba["const"]["mae"],
               f"늘 {100 * Ba['const_m']:.1f}cm 라고 답: {Ba['const']['mae']:.0f}mm")]
    for j, (t, v, fm, base, bl) in enumerate(panels):
        ax = f.add_axes([0.25 + j * 0.39, 0.09, 0.3, 0.78])
        ax.barh(y, v, 0.66, color=[DARK if n == best else GRAY for n in names], zorder=3)
        for yi, vi, n in zip(y, v, names):
            ax.text(vi + max(v) * 0.02, yi, fm.format(vi), va="center", fontsize=18, color=INK, zorder=6,
                    fontweight="bold" if n == best else "normal", bbox=dict(facecolor=F.BG, edgecolor="none", pad=1.5))   # 기준 점선 위에 겹쳐도 읽히게
        ax.axvline(base, color=INK, lw=2.5, ls=(0, (5, 3)), zorder=4)
        ax.text(base + max(v) * 0.02, len(names) - 0.1, bl, fontsize=17, color=INK, fontweight="bold", va="bottom")
        ax.set_yticks(y, [KOD[n] for n in names] if j == 0 else [""] * len(names), fontsize=18, color=INK)
        ax.set_xlim(0, max(v) * 1.25)
        ax.set_ylim(-0.7, len(names) + 0.9)
        ax.set_xticks([])
        for sp in ("left", "top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(t, loc="left", fontsize=22, fontweight="bold", color=INK, pad=10)
    save(f, "10_depth.png")


def depth_cam():
    """깊이 카메라 예: 색 사진 / 깊이 카메라(검은 곳 = 못 잰 곳) + 줄기 449개를 제대로 잰 비율. 출처 depth_analysis.json 'camera'."""
    import w13_depth_compare as D
    A = json.loads((ROOT / "results" / "week13" / "depth_analysis.json").read_text(encoding="utf-8"))
    c = A["camera"]
    sc = D.scenes()
    k = next(q for q in (40, 80, 120, 160, 200) if (D.OUT / f"map_dp2-l_{q}.npy").exists())    # depth_maps.png 와 같은 장면
    img = cv2.cvtColor(cv2.imread(sc[k] + "_rgb.png"), cv2.COLOR_BGR2RGB)
    gt = np.load(sc[k] + "_rdepth.npy").astype(np.float32) / 1000
    f = fig()
    h = 0.62
    w = h * 9 / 16 * img.shape[1] / img.shape[0]
    for q, (t, m) in enumerate((("색 사진", img), ("깊이 카메라 — 검은 곳은 못 잰 곳", gt))):
        ax = f.add_axes([0.02 + q * (w + 0.02), 0.3, w, h])
        if m.ndim == 3:
            ax.imshow(m)
        else:
            cm = plt.get_cmap("YlGnBu").copy()
            cm.set_bad("black")
            ax.imshow(np.ma.masked_where(m < 0.1, m), cmap=cm, vmin=0.15, vmax=0.45)
        ax.axis("off")
        ax.set_title(t, fontsize=22, loc="left", color=INK, fontweight="bold", pad=10)
    ax = f.add_axes([0.02, 0.08, 2 * w + 0.02, 0.1])
    parts = [(c["ok"], DARK, "제대로 잼", "white"), (c["empty"], GRAY, "비어 있음", INK), (c["background"], LIGHT, "뒤 배경을 잡음", INK)]
    x0 = 0
    for n, col, t, tc in parts:
        ax.barh(0, n, left=x0, color=col, height=0.8)
        ax.text(x0 + n / 2, 0, f"{t} {n}", ha="center", va="center", fontsize=20, color=tc, fontweight="bold")
        x0 += n
    ax.set_xlim(0, c["stems"])
    ax.axis("off")
    ax.set_title(f"줄기 {c['stems']}개를 깊이 카메라로 재면", fontsize=22, loc="left", color=INK, fontweight="bold", pad=8)
    save(f, "11_depth_camera.png")


def extra3():
    """부록: 조사 문서의 남은 후보 3개 — σ 0.1 크롭 모델 대비 절단점 오차 중앙값 차이와 95% 구간(짝지은 bootstrap).
    출처 results/week13/{next,tile_v2,rtmpose,c_final_sigk}.json. 빨강(덱 강조색) = 개선 후보와 그 확인, 회색 = 나머지."""
    from matplotlib.transforms import blended_transform_factory as blend
    R = ROOT / "results" / "week13"
    nx = json.loads((R / "next.json").read_text(encoding="utf-8"))["variants"]
    tl = json.loads((R / "tile_v2.json").read_text(encoding="utf-8"))["tile2_minus_c384s01"]["median"]
    rt = json.loads((R / "rtmpose.json").read_text(encoding="utf-8"))
    ck = R / "c_final_sigk.json"

    def verdict(ci, better, same, worse):
        return better if ci[1] < 0 else (worse if ci[0] > 0 else same)
    rows = [("h", "키포인트별 σ   (지금: 절단점 0.1 · 꽃받침 0.1)")]
    for k, (a, b) in (("k005", (0.05, 0.1)), ("k007", (0.07, 0.1)), ("k1015", (0.1, 0.15)), ("k007k1015", (0.07, 0.15))):
        m = nx[k]["vs_c384s01"]["median"]
        rows.append(("d", f"절단점 {a} · 꽃받침 {b}", m["diff"], m["ci"], k == "k007k1015", verdict(m["ci"], "개선 후보", "차이 없음", "나빠짐"), 4))
    if ck.exists():
        c = json.loads(ck.read_text(encoding="utf-8"))
        e, v = c["external"]["diff_median"], c["val"]["diff_median"]
        rows.append(("d", f"  └ 새 농장 사진 {c['external']['n']}개", e["diff"], e["ci"], e["ci"][1] < 0, verdict(e["ci"], "확인됨", "확인 안 됨", "나빠짐"), 4))
        rows.append(("d", f"  └ 검증셋 {c['val']['n_visible']}개", v["diff"], v["ci"], False, "방향만", 4))
    rows += [("h", "타일 다시 학습"), ("d", "5×4 조각 · σ 0.1", tl["diff"], tl["ci"], False, verdict(tl["ci"], "개선", "크롭만큼", "나빠짐"), 4),
             ("h", "RTMPose-s")]
    for n, t in (("rtms", "미리 정한 설정"), ("rtms_nf", "좌우 뒤집기 뺌 (사후)")):
        m = rt[f"{n}_minus_c384s01"]["median"]
        rows.append(("d", t, m["diff"], m["ci"], False, verdict(m["ci"], "RTMPose 가 낫다", "차이 없음", "YOLO 가 낫다"), 3))
    lo, hi = -0.03, 0.032                              # 검증셋 22개 구간 끝(+0.030)까지 보이게
    f = fig(16, 7)                                     # 덱 부록 칸(가로로 긴 칸)을 채우게 낮게
    ax = f.add_axes([0.3, 0.16, 0.33, 0.8])
    ys = np.arange(len(rows))[::-1].astype(float)
    tr = blend(ax.transAxes, ax.transData)
    ax.axvline(0, color=INK, lw=1.5, zorder=1)
    for y, r in zip(ys, rows):
        if r[0] == "h":
            ax.text(-0.9, y, r[1], transform=tr, fontsize=21, fontweight="bold", color=INK, va="center", ha="left",
                    bbox=dict(facecolor=F.BG, edgecolor="none", pad=2), zorder=5)
            continue
        _, lab, d, ci, hl, vd, nd = r
        col = "#D7261E" if hl else GRAY                  # 덱 강조색(빨강)과 맞춤
        fw = "bold" if hl else "normal"
        ax.text(-0.03, y, lab, transform=tr, fontsize=19, color=INK, va="center", ha="right", fontweight=fw)
        if ci[0] > hi:                                   # 범위 밖(RTMPose): 오른쪽 끝에 화살표로 표시
            ax.annotate("", xy=(hi, y), xytext=(hi - 0.012, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=3, mutation_scale=28), zorder=3)
        else:
            ax.plot([ci[0], min(ci[1], hi)], [y, y], color=col, lw=4, solid_capstyle="round", zorder=2)
            ax.plot(d, y, "o", color=col, ms=15, zorder=3)
        fmt = f"{{:+.{nd}f}}"
        ax.text(1.04, y, f"{fmt.format(d)}  ({fmt.format(ci[0])} ~ {fmt.format(ci[1])})", transform=tr, fontsize=18, color=INK,
                va="center", ha="left", fontweight=fw)
        ax.text(1.9, y, vd, transform=tr, fontsize=19, color=col if hl else INK, va="center", ha="left", fontweight="bold")
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([-0.02, 0, 0.02], ["-0.02", "0", "+0.02"], fontsize=18, color=INK)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_xlabel("σ 0.1 크롭 모델과의 오차 중앙값 차이", fontsize=17, color=INK, labelpad=8)
    ax.text(0, -0.175, "← 더 정확", transform=ax.transAxes, fontsize=17, color=INK, ha="left", va="top")
    ax.text(1, -0.175, "더 부정확 →", transform=ax.transAxes, fontsize=17, color=INK, ha="right", va="top")
    ax.text(1.04, len(rows) - 0.1, "차이  (95% 구간)", transform=tr, fontsize=17, color=MUTE, va="bottom", ha="left")
    ax.text(1.9, len(rows) - 0.1, "판정", transform=tr, fontsize=17, color=MUTE, va="bottom", ha="left")
    save(f, "13_extra3.png")


def pca_k():
    """부록: 딸기 모양 사전의 주성분 개수 — 학습셋 사후 점검(eval/w13_amodal_k.py). 왼쪽 = 개수별 모양 IoU(세로 막대 = 4개와의 차이 95% 구간),
    오른쪽 = 누적 설명 분산. 딸기 모양 색(청록), 4개만 진하게."""
    d = json.loads((DM / "pca_k.json").read_text(encoding="utf-8"))
    ks = sorted(int(k) for k in d["k"])
    iou = np.array([d["k"][str(k)]["iou"] for k in ks])
    b4 = d["k"]["4"]["iou"]
    lo = np.array([b4 + d["k"][str(k)]["ci"][0] for k in ks])
    hi = np.array([b4 + d["k"][str(k)]["ci"][1] for k in ks])
    f = fig(16, 8)
    ax = f.add_axes([0.07, 0.15, 0.5, 0.72])
    x = np.arange(len(ks))
    for q, k in enumerate(ks):
        c = TEAL if k == 4 else GRAY
        if k != 4:
            ax.plot([q, q], [lo[q], hi[q]], color=c, lw=4, solid_capstyle="round", zorder=2)
        ax.plot(q, iou[q], "o", color=c, ms=20 if k == 4 else 15, zorder=3)
        ax.text(q, max(iou[q], hi[q]) + 0.003, f"{iou[q]:.3f}", ha="center", fontsize=18, color=TEAL if k == 4 else INK,
                fontweight="bold" if k == 4 else "normal")
    i3, i6 = ks.index(3), ks.index(6)
    ax.axvspan(i3 - 0.4, i6 + 0.4, color=TEAL, alpha=0.08, zorder=0)
    ax.text((i3 + i6) / 2, 0.836, "3~6개: 4개와 차이 없음", ha="center", fontsize=19, color=TEAL, fontweight="bold")
    ax.set_xticks(x, [str(k) for k in ks], fontsize=20, color=INK)
    ax.set_xlabel("주성분 개수 (0 = 평균 모양만)", fontsize=20, color=INK)
    ax.set_ylabel("모양 IoU", fontsize=20, color=INK)
    ax.set_ylim(0.83, 0.895)
    ax.tick_params(axis="y", labelsize=17, colors=INK)
    for sp in ("right", "top"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_title(f"가린 딸기 {d['n_samples']}건 (학습 사진) · 세로 막대 = 4개와의 차이 95% 구간", fontsize=18, color=INK, loc="left", pad=12)
    ax2 = f.add_axes([0.66, 0.15, 0.32, 0.72])
    cv = d["cum_var"]
    kk = list(range(1, 13))
    vv = [100 * cv[str(k)] for k in kk]
    ax2.bar(kk, vv, color=[TEAL if k == 4 else LIGHT for k in kk], width=0.7)
    ax2.axhline(98, color=INK, lw=1.5, ls="--")
    ax2.text(0.6, 99.5, "흔한 규칙: 98%", fontsize=17, color=INK, va="bottom")
    ax2.text(4, vv[3] + 2, f"{vv[3]:.0f}%", ha="center", fontsize=20, color=TEAL, fontweight="bold")
    ax2.text(12, vv[11] - 7, f"{vv[11]:.0f}%", ha="center", fontsize=17, color=INK)          # 98% 점선과 겹치지 않게 막대 안쪽
    ax2.set_ylim(0, 108)
    ax2.set_xticks([1, 4, 8, 12], ["1", "4", "8", "12"], fontsize=18, color=INK)
    ax2.tick_params(axis="y", labelsize=16, colors=INK)
    ax2.set_xlabel("주성분 개수", fontsize=20, color=INK)
    ax2.set_ylabel("설명하는 모양 차이 (누적 %)", fontsize=19, color=INK)
    for sp in ("right", "top"):
        ax2.spines[sp].set_visible(False)
    save(f, "14_pca_k.png")


def overfit():
    """지난주 질문 Q2 이어서 — 과적합이었나. 가중치 24·100 epoch 3-fold 평균.
    왼쪽 = 점 위치 손실(÷ 가중치, ×1000): 학습 사진(회색) vs 학습에 안 쓴 사진(빨강). 오른쪽 = 학습에 안 쓴 사진의 절단점 오차(10 epoch 마다 체크포인트).
    출처 runs/w13_abl/p24e100_f*/results.csv(로그) · results/week13/ablation.json(curve)."""
    import pandas as pd
    RUN = ROOT / "runs" / "w13_abl"
    RED = "#D7261E"
    tr, va = [], []
    for k in range(3):
        d = pd.read_csv(RUN / f"p24e100_f{k}" / "results.csv")
        d.columns = [c.strip() for c in d.columns]
        tr.append(d["train/pose_loss"].to_numpy() / 24 * 1000)
        va.append(d["val/pose_loss"].to_numpy() / 24 * 1000)
    tr, va = np.mean(tr, 0), np.mean(va, 0)
    ep = np.arange(1, len(tr) + 1)
    J = json.loads((ROOT / "results" / "week13" / "ablation.json").read_text(encoding="utf-8"))
    cv = J["runs"]["p24e100"]["curve"]
    ce = [q["epoch"] for q in cv[0]]
    cy = np.mean([[q["median"] for q in k] for k in cv], 0)
    e40 = J["runs"]["p24e40"]["median"]
    f = fig(16, 7)
    ax = f.add_axes([0.06, 0.15, 0.5, 0.74])
    ax.fill_between(ep, tr, va, where=va >= tr, color=RED, alpha=0.08, lw=0)
    ax.plot(ep, tr, color=GRAY, lw=3, label="학습 사진")
    ax.plot(ep, va, color=RED, lw=3, label="학습에 안 쓴 사진")
    ax.axvline(40, color=INK, lw=1.2, ls="--")
    ax.text(41, 10.6, "40 epoch", fontsize=18, color=INK)
    im = int(np.argmin(va))
    ax.annotate(f"{im + 1} epoch 까지 계속 내려감", xy=(im + 1, va[im]), xytext=(55, 6.4), fontsize=19, color=RED, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=2))
    ax.text(96, 2.33, "벌어진 틈", fontsize=17, color=RED, ha="center", va="center")
    ax.set_ylim(0, 11.5)
    ax.set_xlim(0, 101)
    ax.set_xlabel("epoch", fontsize=20, color=INK)
    ax.set_title("점 위치 손실 (÷ 가중치, ×1000)", fontsize=21, color=INK, loc="left", fontweight="bold", pad=12)
    ax.legend(frameon=False, fontsize=19, loc="upper right")
    ax.tick_params(labelsize=17, colors=INK)
    for sp in ("right", "top"):
        ax.spines[sp].set_visible(False)
    ax.yaxis.grid(True, color=GRID)
    ax2 = f.add_axes([0.66, 0.15, 0.32, 0.74])
    ax2.axvspan(78, 102, color=GRAY, alpha=0.15, lw=0)
    ax2.text(90, 0.272, "거의 평평", fontsize=17, color=INK, ha="center")
    ax2.plot(ce, cy, "o-", color=RED, lw=3, ms=10)
    for e in (40, 100):
        y = cy[ce.index(e)]
        ax2.text(e + 3, y + 0.006, f"{y:.3f}", fontsize=20, color=RED, ha="left", fontweight="bold")
    ax2.axvline(40, color=INK, lw=1.2, ls="--")
    ax2.set_ylim(0.1, 0.29)
    ax2.set_xlim(5, 102)
    ax2.set_xticks([10, 40, 70, 100])
    ax2.set_xlabel("epoch", fontsize=20, color=INK)
    ax2.set_title("학습에 안 쓴 사진의 절단점 오차", fontsize=21, color=INK, loc="left", fontweight="bold", pad=12)
    ax2.tick_params(labelsize=17, colors=INK)
    for sp in ("right", "top"):
        ax2.spines[sp].set_visible(False)
    ax2.yaxis.grid(True, color=GRID)
    ax2.text(44, 0.106, f"40 epoch 로 따로 학습하면 {e40:.3f}", fontsize=16, color=MUTE)
    save(f, "15_overfit.png")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for fn in (sys.argv[1:] or ["why", "method", "prior", "result", "bins", "real4", "value", "evalflow", "net", "depth_err", "depth_cam", "ellipse_res", "extra3", "pca_k", "overfit"]):
        globals()[fn]()
