"""14주차 발표 그림. python eval/w14_figs.py lr  → results/week14/*.png (1920×1080)

색·글꼴은 13주차 그림(eval/w13_figs.py)과 같게 맞춘다. 계열 이름을 그림에 직접 적어 색만으로 구분하지 않는다.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "week14"
RUNS = ROOT / "runs" / "w14_lr"
BG, INK, MUTE, GRID = "#fff7e6", "#2a3320", "#606552", "#e5dece"
BLUE, ORANGE, TEAL = "#2a6fc4", "#c2601a", "#1a9a6c"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "axes.edgecolor": GRID, "font.size": 17,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False})


def new(title, sub, w=19.2, h=10.8):
    f = plt.figure(figsize=(w, h), dpi=100)
    f.text(0.05, 0.925, title, fontsize=34, fontweight="bold", color=INK, va="center")
    f.text(0.05, 0.868, sub, fontsize=18, color=MUTE, va="center")
    return f


def save(f, name):
    OUT.mkdir(parents=True, exist_ok=True)
    f.savefig(OUT / name)
    plt.close(f)
    print("->", OUT / name)


def lr_col(arm, k):
    with open(RUNS / f"{arm}_f{k}" / "results.csv", encoding="utf-8") as fh:
        rs = list(csv.DictReader(fh))
    return [int(r["epoch"]) for r in rs], [float(r["lr/pg0"]) for r in rs]


def fig_lr():
    """5장(PPT 7번) — 보여 줄 것 하나: 'ReduceLROnPlateau 처음 설정은 학습률을 너무 일찍 낮춰 덜 학습했고, 오차가 나빠졌다 (0.057 → 0.080)'.
    맨 위 제목·부제·범례 줄·각주 없음, 선 이름은 선 옆에 직접, 축마다 뜻을 적음 (2026-12-07 사용자 요청, lr_compare.png 와 같은 방식).
    크기는 PPT 그림 자리(11.06×4.91in)에 맞춘 1920×852. 색: 파랑 = 지금 방식(선형 감소 100 epoch), 주황 = ReduceLROnPlateau 처음 설정.
    처음 설정은 fold 3개를 같은 주황 가는 선으로 (fold 구분은 메시지가 아님)."""
    J = json.loads((OUT / "lr.json").read_text(encoding="utf-8"))
    R = J["runs"]
    d = J["R1_minus_R0"]["median"]
    folds = R["R1"]["folds"]
    first = [fo["reduce_at"][0] for fo in folds]                      # 첫 감소 epoch (41 · 43 · 60)
    ran = [fo["epochs_ran"] for fo in folds]                          # 멈춘 epoch (100 · 81 · 98)
    f = plt.figure(figsize=(19.2, 8.52), dpi=100)
    # ① 왼쪽: 학습률 — 처음 설정은 41~60 epoch 에 첫 감소, 금방 바닥까지 떨어져 81~100 epoch 에서 멈춤
    ax = f.add_axes([0.085, 0.15, 0.30, 0.70])
    ax.axvspan(min(first), max(first), color=ORANGE, alpha=0.12, lw=0)
    ax.annotate(f"첫 감소\n{min(first)}~{max(first)} epoch\n(너무 이름)", (min(first), 3e-5), (20, 1.2e-5), color=ORANGE, fontsize=15,
                fontweight="bold", ha="center", va="center", linespacing=1.3, arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4))
    for k in range(3):
        e, lr = lr_col("R1", k)
        ax.plot(e, lr, color=ORANGE, lw=2.6, alpha=0.9)
        ax.plot([e[-1]], [lr[-1]], "o", color=ORANGE, ms=8)
    e, lr = lr_col("R0", 0)
    ax.plot(e, lr, color=BLUE, lw=4.2)
    ax.plot([e[-1]], [lr[-1]], "o", color=BLUE, ms=9)
    ax.text(103, 4e-5, "지금 방식\n100 epoch 까지\n천천히 줄임", color=BLUE, fontsize=15, fontweight="bold", va="center", linespacing=1.3)
    ax.text(103, 2.0e-6, f"처음 설정\n{min(ran)}~{max(ran)} epoch 에서 멈춤\n(최대 300 epoch 계획)", color=ORANGE, fontsize=15, fontweight="bold",
            va="bottom", linespacing=1.3)
    ax.text(4, 2.5e-3, "처음 설정: 정체 10 epoch 마다 ×0.1", color=ORANGE, fontsize=14.5, fontweight="bold", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 4e-3)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0, 165)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("epoch (학습 데이터를 몇 바퀴 돌았나)")
    ax.set_ylabel("학습률 (한 번에 고치는 폭, 로그 눈금)")
    ax.set_title("① 학습률 (fold 3개)", loc="left", fontsize=20, fontweight="bold", color=INK, pad=14)
    # ② 오른쪽: 절단점 오차 — 처음 설정이 끝까지 위
    ax = f.add_axes([0.49, 0.15, 0.315, 0.70])
    ends = {}
    for arm, c, lw in (("R1", ORANGE, 3.6), ("R0", BLUE, 4.2)):
        cv = err_curve(arm)
        rr = [fo["epochs_ran"] for fo in R[arm]["folds"]]
        xe, ye = sum(rr) / len(rr), R[arm]["median"]
        ax.plot([p[0] for p in cv] + [xe], [p[1] for p in cv] + [ye], color=c, lw=lw)
        ax.plot([xe], [ye], "o", color=c, ms=12)
        ends[arm] = (xe, ye)
    (x0, y0), (x1, y1) = ends["R0"], ends["R1"]
    ax.annotate("", (x0 + 6, y1), (x0 + 6, y0), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.6))
    ax.text(x0 + 9, (y0 + y1) / 2, f"{d['diff']:+.3f}", fontsize=17, fontweight="bold", color=INK, va="center")
    ax.text(30, 0.235, "처음 설정이 끝까지 위 → 나빠짐", fontsize=22, fontweight="bold", color=INK, ha="left", va="top")
    ax.text(30, 0.205, f"처음 설정 vs 지금 방식  {d['diff']:+.3f}  (95% {d['ci'][0]:+.3f} ~ {d['ci'][1]:+.3f})\n"
            "95% 구간이 모두 0 위 = 우연이 아님", fontsize=15, color=MUTE, ha="left", va="top", linespacing=1.55)
    ax.set_xlim(0, 125)
    ax.set_xticks(range(0, 101, 20))
    ax.set_ylim(0, 0.25)
    ax.set_xlabel("epoch (학습 데이터를 몇 바퀴 돌았나)")
    ax.set_ylabel("절단점 오차 중앙값 (딸기 크기 대비)\n0.05 = 딸기 크기의 5% 빗나감", linespacing=1.9, labelpad=12)
    ax.set_title("② 절단점 오차 (3 fold 합침, 낮을수록 좋음)", loc="left", fontsize=20, fontweight="bold", color=INK, pad=14)
    for arm, c, lab, yf in (("R1", ORANGE, f"ReduceLROnPlateau\n처음 설정  {y1:.3f}", 0.47), ("R0", BLUE, f"지금 방식\n선형 감소 100 epoch  {y0:.3f}", 0.22)):
        ax.annotate(lab, ends[arm], (0.825, yf), textcoords="figure fraction", color=c, fontsize=17, fontweight="bold", va="center", ha="left",
                    linespacing=1.3, arrowprops=dict(arrowstyle="-", color=c, lw=1.2, shrinkA=4, shrinkB=8))
    save(f, "lr_plateau.png")


def err_curve(arm, K=3):
    """10 epoch 마다 잰 절단점 오차 중앙값 (3 fold 합침). eval/w14_lr.py score --curve 와 같은 계산을
    runs/w14_lr/<arm>_f*/score_cache.json 에서 다시 한다 (lr.json 은 5차 이후 --curve 없이 다시 써져 곡선이 빠짐)."""
    per = {}
    for k in range(K):
        C = json.loads((RUNS / f"{arm}_f{k}" / "score_cache.json").read_text())
        for ep, d in C.get("curve", {}).items():
            per.setdefault(int(ep), {})[k] = list(d.values())
    return [(ep + 1, float(np.median(sum(fk.values(), [])))) for ep, fk in sorted(per.items()) if len(fk) == K and ep > 0]   # epochN.pt = N+1 epoch 학습 후


def loss_curve(arm, col, K=3):
    """results.csv 의 손실(col)을 3 fold 평균. 세 fold 모두 있는 epoch 까지만 (R1b 는 fold 마다 멈춘 epoch 이 달라 180 까지)."""
    L = []
    for k in range(K):
        with open(RUNS / f"{arm}_f{k}" / "results.csv", encoding="utf-8") as fh:
            rs = [{kk.strip(): v for kk, v in r.items()} for r in csv.DictReader(fh)]
        L.append([float(r[col]) for r in rs])
    n = min(len(x) for x in L)
    return np.arange(1, n + 1), np.mean([x[:n] for x in L], 0)


def fig_lr_loss():
    """3장(PPT 3번) — 학습률 그래프에 손실 곡선을 더함 (2026-12-07 사용자 요청, 13주차 '학습 사진 vs 학습에 안 쓴 사진' 손실 그림 방식).
    보여 줄 것: 학습 사진 손실은 오래 할수록 더 내려가지만, 학습에 안 쓴 사진 손실은 중간부터 더 내려가지 않는다.
    손실 = results.csv 의 점 위치 손실(train/pose_loss · val/pose_loss, 가중치 24 가 곱해진 기록 값 그대로 — 세 방식 모두 24 라 그대로 비교 가능).
    '학습에 안 쓴 사진' = 학습 fold 사진 중 떼어 둔 15% (fold 당 딸기 약 50개라 출렁임). 3 fold 평균.
    크기는 PPT 3장 그림 자리(5.94×4.64in) 비율. 색: 파랑 = 200 epoch(채택, 2026-12-07), 청록 = 100 epoch(기존), 주황 점선 = 고친 ReduceLROnPlateau."""
    S = {"R0": (TEAL, "-", 3.0, "100 epoch (기존)"), "R2": (BLUE, "-", 3.6, "200 epoch (채택)"), "R1b": (ORANGE, "--", 3.0, "고친 ReduceLROnPlateau")}
    FW, FH = 15.0, 15.0 * 4.64 / 5.94
    f = plt.figure(figsize=(FW, FH), dpi=100)
    # ① 학습률
    ax = f.add_axes([0.1, 0.62, 0.86, 0.31])
    for arm in ("R0", "R1b", "R2"):
        c, ls, lw, _ = S[arm]
        e, lr = lr_col(arm, 0)
        ax.plot(e, lr, color=c, lw=lw, ls=ls)
        ax.plot([e[-1]], [lr[-1]], "o", color=c, ms=8)
    ax.text(102, 4e-5, "100 epoch (기존)", color=TEAL, fontsize=15, fontweight="bold", va="center")
    ax.text(203, 3e-5, "200 epoch (채택)", color=BLUE, fontsize=15, fontweight="bold", va="center")
    ax.text(60, 2.5e-3, "고친 ReduceLROnPlateau", color=ORANGE, fontsize=15, fontweight="bold", ha="center", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 5e-3)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0, 250)
    ax.set_xlabel("epoch")
    ax.set_ylabel("학습률 (로그 눈금)", labelpad=10)
    ax.set_title("① 학습률 (fold 0)", loc="left", fontsize=19, fontweight="bold", color=INK, pad=10)
    # ② 학습 사진 손실 · ③ 학습에 안 쓴 사진 손실
    panels = [("② 학습 사진 손실", "train/pose_loss", (0, 0.5), "오래 할수록 더 내려감"),
              ("③ 학습에 안 쓴 사진 손실", "val/pose_loss", (0, 2.0), "중간부터 더 내려가지 않음")]
    for j, (title, col, ylim, msg) in enumerate(panels):
        ax = f.add_axes([0.1 + j * 0.47, 0.09, 0.39, 0.4])
        for arm in ("R0", "R1b", "R2"):
            c, ls, lw, _ = S[arm]
            x, y = loss_curve(arm, col)
            ax.plot(x, y, color=c, lw=lw * (0.8 if j == 1 else 1), ls=ls)
            ax.plot([x[-1]], [y[-1]], "o", color=c, ms=8)
            ax.text(x[-1] + 4, y[-1], f"{y[-1]:.2f}", color=c, fontsize=14, fontweight="bold", va="center")
        ax.text(0.97, 0.95, msg, transform=ax.transAxes, fontsize=17, fontweight="bold", color=INK, ha="right", va="top")
        ax.set_xlim(0, 250)
        ax.set_ylim(*ylim)
        ax.set_xlabel("epoch (학습 데이터를 몇 바퀴 돌았나)")
        if j == 0:
            ax.set_ylabel("점 위치 손실 (낮을수록 잘 맞춤)")
        ax.set_title(title, loc="left", fontsize=19, fontweight="bold", color=INK, pad=10)
    save(f, "lr_loss.png")


def lr_rate_panel(ax, S):
    """학습률을 줄인 방식 칸 (fold 0) — lr_compare.png 왼쪽 칸과 lr_rate.png(PPT 2장)가 같이 씀.
    셋 다 학습률을 바닥(0.00004 이하)까지 줄이고 끝냈다."""
    low = max(float(lr_col(a, 0)[1][-1]) for a in S)                       # 셋의 마지막 학습률 중 가장 큰 값 (R0 0.0000398)
    assert low <= 4e-5, low
    ax.axhspan(1e-6, 4e-5, color=GRID, alpha=0.6, lw=0)
    ax.text(4, 1.3e-6, "학습률 0.00004 이하 (거의 안 바뀜)\n셋 다 여기까지 줄이고 끝냄", fontsize=15, color=MUTE, va="bottom", linespacing=1.4)
    for arm in ("R0", "R1b", "R2"):
        c, ls, lw, _ = S[arm]
        e, lr = lr_col(arm, 0)
        ax.plot(e, lr, color=c, lw=lw, ls=ls)
        ax.plot([e[-1]], [lr[-1]], "o", color=c, ms=9)
    ax.text(60, 2.5e-3, "ReduceLROnPlateau (고친 설정)", color=ORANGE, fontsize=14.5, fontweight="bold", ha="center", va="bottom")
    ax.text(100, 2.6e-5, "100 epoch", color=S["R0"][0], fontsize=15, fontweight="bold", ha="center", va="top")
    ax.text(182, 2.0e-5, "200 epoch" + chr(10) + "(채택)", color=S["R2"][0], fontsize=15, fontweight="bold", ha="left", va="top", linespacing=1.3)
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 4e-3)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0, 235)
    ax.set_xlabel("epoch (학습 데이터를 몇 바퀴 돌았나)")
    ax.set_ylabel("학습률 (한 번에 고치는 폭, 로그 눈금)")
    ax.set_title("① 학습률을 줄인 방식 (fold 0)", loc="left", fontsize=20, fontweight="bold", color=INK, pad=14)


LR_S = {"R0": (TEAL, "-", 3.4, "기존 · 100 epoch"),
        "R2": (BLUE, "-", 4.2, "채택 · 200 epoch"),
        "R1b": (ORANGE, "--", 3.4, "ReduceLROnPlateau\n(고친 설정, 사후)")}


def fig_lr_rate():
    """PPT 2장 오른쪽 그림 (686×740) — lr_compare.png 왼쪽 칸만 따로. 색은 lr_compare 와 같음 (파랑 = 채택 200 epoch)."""
    f = plt.figure(figsize=(6.86, 7.40), dpi=100)
    ax = f.add_axes([0.19, 0.115, 0.76, 0.80])
    lr_rate_panel(ax, LR_S)
    save(f, "lr_rate.png")


def fig_lr_all():
    """6장(PPT 8번) — 보여 줄 것 하나: '학습률을 어떻게 줄이든, 충분히 줄이고 끝내면 오차는 같은 곳(0.054~0.057)에 도착한다'.
    맨 위 제목·부제·범례 줄·각주 없음, 선 이름은 선 끝에 직접 (2026-12-07 사용자 요청). R1(처음 설정)은 lr_plateau.png(PPT 7번)에서 다루므로 뺌.
    크기는 PPT 그림 자리(11.06×4.91in)에 맞춘 1920×852. 색: 파랑 = 채택한 방식(200 epoch, 2026-12-07 사용자 결정), 청록 = 기존 100 epoch, 주황 = ReduceLROnPlateau.
    축마다 무엇인지 글로 적음 (같은 날 두 번째 요청: 회색 선은 구분이 어려움, 축 설명 없음)."""
    J = json.loads((OUT / "lr.json").read_text(encoding="utf-8"))
    R = J["runs"]
    d1, d2 = J["R2_minus_R0"]["median"], J["R1b_minus_R2"]["median"]
    S = LR_S
    f = plt.figure(figsize=(19.2, 8.52), dpi=100)
    # ① 왼쪽: 학습률을 줄인 방식 — 셋 다 학습률을 바닥(0.00004 이하)까지 줄이고 끝냈다
    ax = f.add_axes([0.085, 0.15, 0.27, 0.70])
    lr_rate_panel(ax, S)
    # ② 오른쪽: 결과 — 셋 다 같은 곳에 도착
    ax = f.add_axes([0.47, 0.15, 0.345, 0.70])
    ends = {}
    for arm in ("R0", "R1b", "R2"):
        c, ls, lw, _ = S[arm]
        cv = err_curve(arm)
        ran = [fo["epochs_ran"] for fo in R[arm]["folds"]]
        xe, ye = sum(ran) / len(ran), R[arm]["median"]
        ax.plot([p[0] for p in cv] + [xe], [p[1] for p in cv] + [ye], color=c, lw=lw, ls=ls)
        ax.plot([xe], [ye], "o", color=c, ms=12)
        ends[arm] = (xe, ye)
    lo_, hi_ = min(y for _, y in ends.values()), max(y for _, y in ends.values())
    ax.axhspan(lo_ - 0.002, hi_ + 0.002, xmin=0.36, xmax=0.95, color="#d6cbb0", alpha=0.7, lw=0)
    ax.text(50, 0.235, f"셋 다 {lo_:.3f}~{hi_:.3f} · 200 epoch 가 가장 낮음", fontsize=22, fontweight="bold", color=INK, ha="left", va="top")
    ax.text(50, 0.205, f"200 vs 100 epoch  {d1['diff']:+.3f}  (95% {d1['ci'][0]:+.3f} ~ {d1['ci'][1]:+.3f})\n"
            f"고친 ReduceLROnPlateau vs 200 epoch  {d2['diff']:+.3f}  (95% {d2['ci'][0]:+.3f} ~ {d2['ci'][1]:+.3f})\n"
            "95% 구간이 모두 0 을 걸침 = 차이는 우연의 범위", fontsize=15, color=MUTE, ha="left", va="top", linespacing=1.55)
    ax.set_xlim(0, 225)
    ax.set_xticks(range(0, 201, 50))
    ax.set_ylim(0, 0.25)
    ax.set_xlabel("epoch (학습 데이터를 몇 바퀴 돌았나)")
    ax.set_ylabel("절단점 오차 중앙값 (딸기 크기 대비)\n0.05 = 딸기 크기의 5% 빗나감", linespacing=1.9, labelpad=12)
    ax.set_title("② 절단점 오차 (낮을수록 좋음)", loc="left", fontsize=20, fontweight="bold", color=INK, pad=14)
    # 선 이름 + 마지막 값
    xe, ye = ends["R0"]
    ax.annotate(f"{S['R0'][3]}  {ye:.3f}", (xe, ye), (xe - 2, 0.022), color=S["R0"][0], fontsize=17, fontweight="bold", va="center", ha="center",
                arrowprops=dict(arrowstyle="-", color=S["R0"][0], lw=1.2))
    for arm, yf in (("R1b", 0.50), ("R2", 0.20)):
        c, _, _, lab = S[arm]
        ax.annotate(f"{lab}  {ends[arm][1]:.3f}", ends[arm], (0.83, yf), textcoords="figure fraction", color=c, fontsize=17, fontweight="bold",
                    va="center", ha="left", arrowprops=dict(arrowstyle="-", color=c, lw=1.2, shrinkA=4, shrinkB=8))
    save(f, "lr_compare.png")


def fig_tile():
    """8장(PPT 10번) — 보여 줄 것 하나: '줄기까지 100% 담기는 704 타일은 같은 조건에서 크롭과 차이가 없다'.
    맨 위 제목·부제·각주 없음, 축마다 뜻을 적음 (2026-12-07 사용자 요청, lr_compare.png 와 같은 방식). 크기는 PPT 그림 자리(11.06×4.91in)에 맞춘 1920×852.
    뺀 것: 줄기까지 담긴 비율 막대(PPT 9번 tile_schematic 에서 다룸) · 크롭 batch 8 대조(조건 카드로) · 처리 시간(8-1장 crop_vs_tile 에서 다룸).
    색: 파랑 = 크롭(지금 방식), 청록 = 타일 704 (crop_vs_tile.png 와 같음)."""
    J = json.loads((OUT / "tile_v3.json").read_text(encoding="utf-8"))
    X = json.loads((OUT / "tile_v3_extra.json").read_text(encoding="utf-8"))
    R, C = J["runs"], J["cmp"]
    d, p = C["tile3_minus_R0"]["median"], X["pck10"]["tile3_minus_R0"]
    names = ["크롭 384\n(지금 방식)", "타일 704\n(줄기 100% 담김)"]
    cols = [BLUE, TEAL]
    f = plt.figure(figsize=(19.2, 8.52), dpi=100)
    panels = [
        ("① 절단점 오차 (낮을수록 좋음)", [R["R0"]["median"], R["tile3"]["median"]], (0, 0.105), "{:.3f}",
         "절단점 오차 중앙값 (딸기 크기 대비)\n0.05 = 딸기 크기의 5% 빗나감",
         f"타일 vs 크롭  {d['diff']:+.3f}\n(95% {d['ci'][0]:+.3f} ~ {d['ci'][1]:+.3f})"),
        ("② PCK@0.1 (높을수록 좋음)", [R["R0"]["pck10"] * 100, R["tile3"]["pck10"] * 100], (0, 112), "{:.1f}%",
         "PCK@0.1 (%)\n딸기 크기 10% 안에 찍은 비율",
         f"타일 vs 크롭  {p['diff'] * 100:+.1f}%p\n(95% {p['ci'][0] * 100:+.1f} ~ {p['ci'][1] * 100:+.1f})"),
    ]
    for j, (title, vals, ylim, fmt, ylab, dtxt) in enumerate(panels):
        ax = f.add_axes([0.1 + j * 0.5, 0.17, 0.36, 0.68])
        ax.bar([0, 1], vals, color=cols, width=0.55)
        for i, v in enumerate(vals):
            ax.text(i, v + ylim[1] * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=26, fontweight="bold", color=cols[i])
        top = max(vals) + ylim[1] * 0.145
        ax.plot([0, 0, 1, 1], [top - ylim[1] * 0.025, top, top, top - ylim[1] * 0.025], color=INK, lw=1.4)
        ax.text(0.5, top + ylim[1] * 0.015, "차이 없음", fontsize=21, fontweight="bold", color=INK, ha="center", va="bottom")
        ax.text(1.36, top - ylim[1] * 0.02, dtxt + "\n95% 구간이 0 을 걸침", fontsize=15, color=MUTE, ha="left", va="top", linespacing=1.45)
        ax.set_xticks([0, 1], names, fontsize=17)
        for t, c in zip(ax.get_xticklabels(), cols):
            t.set_color(c)
            t.set_fontweight("bold")
        ax.set_xlim(-0.5, 2.25)
        ax.set_ylim(*ylim)
        ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08, 0.10] if j == 0 else [0, 25, 50, 75, 100])
        ax.set_ylabel(ylab, linespacing=1.9, labelpad=12)
        ax.set_title(title, loc="left", fontsize=20, fontweight="bold", color=INK, pad=14)
    save(f, "tile_v3.png")


def fig_vis():
    """10장(PPT 12번) — 보여 줄 것 하나: '가시율 60% 미만 딸기는 줄기가 10개 중 1개만 보이고, 보여도 절단점이 자주 빗나간다'.
    2026-12-07 사용자 요청: 가시율 구간별 막대 하나만 남김 (기준 τ 를 바꿔 가며 본 오른쪽 선 그래프는 삭제 — 핵심 숫자는 슬라이드 아래 한 줄에 있음),
    맨 위 제목·부제·맨 아래 글씨 없음, 축마다 뜻을 적음. 크기는 PPT 그림 자리(11.06×4.91in)에 맞춘 1920×852.
    색: 청록 = 줄기가 보이는 비율, 파랑 = 절단점 성공, 주황 = 60% 기준 / 60% 미만 구간."""
    J = json.loads((OUT / "vis_gate.json").read_text(encoding="utf-8"))
    B = J["bins"]
    low = [b for b in B if b["hi"] <= 0.6 + 1e-9]
    n_low, att_low = sum(b["n"] for b in low), sum(b["c_attempts"] for b in low)
    ok_low = sum(round(b["c_attempts"] * b["c_success_rate"]) for b in low if b["c_attempts"])
    f = plt.figure(figsize=(19.2, 8.52), dpi=100)
    ax = f.add_axes([0.075, 0.2, 0.9, 0.66])
    x = np.arange(len(B))
    ax.axvspan(-0.5, len(low) - 0.5, color=ORANGE, alpha=0.10, lw=0)
    ax.axvline(len(low) - 0.5, color=ORANGE, lw=2.5, ls="--")
    ax.text(len(low) - 0.45, 104, "60% 기준", color=ORANGE, fontsize=17, fontweight="bold", ha="left", va="center")
    ax.text((len(low) - 1) / 2, 104, f"60% 미만 → '나중에' ({n_low}개, {n_low / J['n'] * 100:.0f}%)", color=ORANGE, fontsize=17,
            fontweight="bold", ha="center", va="center")
    ax.text((len(low) - 1) / 2, 82, f"줄기가 10개 중 1개만 보임\n\n'줄기 보임' 판정을 통과한 {att_low}개는\n{'둘 다' if att_low == 2 and ok_low == 0 else f'{ok_low}개 성공,'} 절단 실패 → 60% 기준이 걸러 냄",
            color=INK, fontsize=15.5, ha="center", va="top", linespacing=1.35)
    w = 0.36
    ax.bar(x - w / 2 - 0.01, [b["stem_visible"] * 100 for b in B], width=w, color=TEAL, label="줄기가 보이는 비율")
    ax.bar(x + w / 2 + 0.01, [b["pck20_visible"] * 100 for b in B], width=w, color=BLUE, label="줄기 보이는 딸기 중 절단점 성공 비율 (오차 ≤ 딸기 크기 20%)")
    for i, b in enumerate(B):
        ax.text(i - w / 2 - 0.01, b["stem_visible"] * 100 + 1.5, f"{b['stem_visible'] * 100:.0f}%", ha="center", va="bottom", fontsize=17, fontweight="bold", color=TEAL)
        ax.text(i + w / 2 + 0.01, b["pck20_visible"] * 100 + 1.5, f"{b['pck20_visible'] * 100:.0f}%", ha="center", va="bottom", fontsize=17, fontweight="bold", color=BLUE)
    ax.legend(frameon=False, fontsize=16, loc="lower right", bbox_to_anchor=(1.0, 1.04), ncols=2, handlelength=1.4, columnspacing=2.2)
    ax.set_xticks(x, [f"{int(b['lo'] * 100)}~{int(round(b['hi'] * 100))}%\n({b['n']}개)" for b in B], fontsize=16)
    ax.set_xlim(-0.5, len(B) - 0.5)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("딸기 가시율 구간 (보이는 면적 ÷ 가림 없는 전체 면적) · 괄호 = 딸기 수", labelpad=8)
    ax.set_ylabel("비율 (%)")
    save(f, "vis_gate.png")


def fig_a1():
    C = json.loads((OUT / "vis_gate_cmp_R0_A1.json").read_text(encoding="utf-8"))
    L = json.loads((OUT / "lr.json").read_text(encoding="utf-8"))
    M, R = C["models"], L["runs"]
    d = L["A1_minus_R0"]["median"]
    f = new("'애매' 줄기를 '안 보임'으로 학습하면 오히려 나빠진다 — 채택 안 함",
            "모듈 C 크롭 pose · 학습 사진 3-fold · 같은 학습 조건에서 학습 라벨의 K0 '애매' 41개만 '안 보임'으로 바꿈 · 수확 판단 = 가시율 60% ∧ 줄기 보임 판정")
    items = [("절단점 오차 중앙값\n(줄기 보이는 221개, 낮을수록 좋음)", R["R0"]["median"], R["A1"]["median"], "{:.3f}", f"{d['diff']:+.3f} (95% {d['ci'][0]:+.3f} ~ {d['ci'][1]:+.3f}) 나빠짐"),
             ("자른 것 중 성공률", M["R0"]["success_rate"] * 100, M["A1"]["success_rate"] * 100, "{:.1f}%",
              f"{C['success_rate_diff']['diff'] * 100:+.1f}%p (95% {C['success_rate_diff']['ci'][0] * 100:+.1f} ~ {C['success_rate_diff']['ci'][1] * 100:+.1f}) 차이 없음"),
             ("성공한 딸기 수 (500개 중)", M["R0"]["success"], M["A1"]["success"], "{:.0f}개",
              f"{C['success_diff']['diff']:+.0f} (95% {C['success_diff']['ci'][0]:+.0f} ~ {C['success_diff']['ci'][1]:+.0f}) 성공을 잃음")]
    for j, (title, a, b, fmt, note) in enumerate(items):
        ax = f.add_axes([0.06 + j * 0.315, 0.2, 0.25, 0.5])
        ax.bar([0, 1], [a, b], color=[BLUE, ORANGE], width=0.6)
        for x, y in ((0, a), (1, b)):
            ax.text(x, y * 1.02, fmt.format(y), ha="center", fontsize=20, fontweight="bold", color=INK)
        ax.set_xticks([0, 1], ["R0 (지금)", "A1 (애매→안 보임)"], fontsize=16)
        ax.set_ylim(0, max(a, b) * 1.25)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(title, loc="left", fontsize=18, fontweight="bold", color=INK, pad=14)
        ax.text(0.0, -0.22, note, transform=ax.transAxes, fontsize=14, color=ORANGE if "차이 없음" not in note else MUTE)
    f.text(0.05, 0.04, f"실패 내역 R0 → A1: 줄기 안 보임 {M['R0']['fail_hidden']} → {M['A1']['fail_hidden']} · 애매 {M['R0']['fail_ambig']} → {M['A1']['fail_ambig']} · "
           f"절단점 빗나감 {M['R0']['fail_err']} → {M['A1']['fail_err']} — 애매를 줄이는 대신 절단점 위치 학습이 나빠짐", fontsize=15, color=MUTE)
    save(f, "a1_ambig.png")


def _box(ax, x, y, w, h, text, fc, ec=None, tc=INK, fs=17, bold=False):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc=fc, ec=ec or fc, lw=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", linespacing=1.4)


def _arrow(ax, x0, y0, x1, y1, color=MUTE, text=None, tx=0, ty=0, fs=14):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2, mutation_scale=18))
    if text:
        ax.text((x0 + x1) / 2 + tx, (y0 + y1) / 2 + ty, text, fontsize=fs, color=color, ha="center", va="center")


def fig_flow():
    """14주차 최종 수확 판단 흐름 (한 장 사진 기준). 새로 정한 값은 가시율 60% 하나."""
    f = new("수확 판단 최종 흐름 — 이번 주에 가시율 60% 기준을 넣었다",
            "사진 한 장 → 딸기마다 수확 · 보류 · 나중에 · 기다림 · 무시 중 하나 · 기준값은 모두 학습·검증 사진으로 정했고 이번 주 새 값은 가시율 60% (선례 그대로)")
    ax = f.add_axes([0.03, 0.06, 0.94, 0.74])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    GREEN, PALE, LIME = "#1E3D2F", "#E9E3D2", "#C8E86B"
    ys, h, w = 0.72, 0.17, 0.135
    xs = [0.012, 0.177, 0.342, 0.507, 0.672, 0.837]
    steps = [("A  딸기 분할\nYOLO11s-seg", PALE, INK), ("거르기\n신뢰도 < 0.37 ·\n모양 이상", PALE, INK), ("D  가시율\nU-Net 으로\n전체 모양 복원", TEAL, "white"),
             ("B  숙도\n익은 색 비율", PALE, INK), ("C  절단점\n위쪽 크롭 384 →\n크롭 pose", PALE, INK), ("수확\n절단점 K0 를 자름", GREEN, LIME)]
    for (t, fc, tc), x in zip(steps, xs):
        _box(ax, x, ys, w, h, t, fc, tc=tc, fs=16, bold=True)
    for a, b in zip(xs[:-1], xs[1:]):
        _arrow(ax, a + w + 0.003, ys + h / 2, b - 0.003, ys + h / 2)
    # 아래 갈래
    yb, hb = 0.36, 0.17
    branch = [(xs[1], "무시\n딸기가 아님", PALE, INK, "버림"), (xs[2], "나중에 (14주차 추가)\n가시율 < 60%\n→ 다른 딸기를 딴 뒤\n   다시 본다", ORANGE, "white", "가시율 < 60%"),
              (xs[3], "기다림\n미숙 · 부분숙\n(판단 불가면 보류)", PALE, INK, "완숙 아님"), (xs[4], "보류\n줄기 안 보임\n(K0 신뢰도 낮음)\n→ 다시 본다", PALE, INK, "줄기 안 보임")]
    for x, t, fc, tc, lab in branch:
        _box(ax, x, yb, w, hb, t, fc, tc=tc, fs=14, bold=x == xs[2])
        _arrow(ax, x + w / 2, ys - 0.005, x + w / 2, yb + hb + 0.005, color=ORANGE if x == xs[2] else MUTE, text=lab, tx=0.008, ty=0.0, fs=14)
        ax.texts[-1].set_ha("left")
    # 아래 설명
    notes = [
        ("순서", "수확할 딸기가 여럿이면 가시율이 높은 것부터 딴다 (HarvestPoint-ACT 2026 '가림 적은 것부터' 와 같은 생각) — 학습 사진에서 먼저 딸 딸기 성공률 86.7% vs 나머지 79.2%"),
        ("근거", "가시율 60% = Gené-Mola 외 2023(사과, 13주차 4장) 기준을 그대로 씀 · 학습 사진 완숙 후보 500개에서 위험 2개(둘 다 실패)만 걸렀고 성공 손실 없음"),
        ("유지", "C 는 크롭 384 · 선형 감소 100 epoch 그대로 (ReduceLROnPlateau · 200 epoch · 704 타일 모두 차이 없음) · 거르기 0.37 · B 30/80% 규칙 그대로"),
    ]
    for i, (k, t) in enumerate(notes):
        y = 0.22 - i * 0.085
        ax.text(0.0, y, k, fontsize=16, fontweight="bold", color=TEAL if k == "근거" else INK, va="center")
        ax.text(0.055, y, t, fontsize=14.5, color=INK, va="center")
    save(f, "final_flow.png")


def fig_tile_photo(row=139):
    """512 타일 vs 704 타일 — 실제 학습 사진(StrawDI train)에서 딸기 + 줄기 영역이 한 타일에 다 들어가나.
    예시 딸기: 학습셋 절단점 라벨 row 139 (train/img/911.png #2, 줄기 보임). 13주차 512 타일(3×2)에서는 딸기와 가장 많이 겹치는 조각 밖으로
    절단점이 나가는 23개 중 하나 (eval 은 결과 표 그대로, 이 그림은 예시). 13주차 d_slides 그림처럼 실제 사진을 쓴다(StrawDI 파생, 덱은 비공개)."""
    import cv2
    from matplotlib.patches import Rectangle
    sys.path.insert(0, str(ROOT / "eval"))
    import w13_ablation as W
    D = json.loads((OUT / "tile_diag.json").read_text(encoding="utf-8"))
    r = W.rows_train()[row]
    img = cv2.cvtColor(cv2.imread(str(ROOT / r["image_path"])), cv2.COLOR_BGR2RGB)
    H, Wd = img.shape[:2]
    b = W.box_of(r)
    bw, bh = b[2] - b[0], b[3] - b[1]
    ctx = (max(b[0] - 0.5 * bw, 0), max(b[1] - bh, 0), min(b[2] + 0.5 * bw, Wd), min(b[3] + 0.2 * bh, H))
    k0 = (float(r["k0_x"]), float(r["k0_y"]))

    def best(grid, T):
        return max(grid, key=lambda t: max(0, min(b[2], t[0] + T) - max(b[0], t[0])) * max(0, min(b[3], t[1] + T) - max(b[1], t[1])))
    cases = [(512, [(x, y) for y in (0, 244) for x in (0, 248, 496)], "13주차 타일 512 (3×2)", D["w13"]["tile512_3x2"]["coverage"], ORANGE),
             (704, [(int(x), int(y)) for y in (0, 52) for x in (0, 76, 152, 228, 304)], "14주차 타일 704 (5×2)", 1.0, TEAL)]
    f = new("512 타일은 큰 딸기의 줄기를 자른다 — 704 로 키우면 줄기까지 들어간다",
            f"실제 학습 사진 · 점선 = 딸기 + 줄기 영역(크롭과 같은 영역) · × = 사람이 찍은 절단점 · 이 영역이 512px 보다 큰 딸기 {D['context_side_px']['frac_gt_512'] * 100:.0f}% "
            f"(줄기 보이는 {D['n_visible']}개 기준)")
    for j, (T, grid, title, cov, col) in enumerate(cases):
        y0 = 0.45 - j * 0.42
        t = [g for g in grid if ctx[0] >= g[0] and ctx[1] >= g[1] and ctx[2] <= g[0] + T and ctx[3] <= g[1] + T]
        t = t[0] if t else best(grid, T)
        k0_in = t[0] <= k0[0] < t[0] + T and t[1] <= k0[1] < t[1] + T
        # 왼쪽: 전체 사진 + 타일 격자
        ax = f.add_axes([0.05, y0, 0.36, 0.34])
        ax.imshow(img)
        for g in grid:
            ax.add_patch(Rectangle(g, T, T, fill=False, ec="white", lw=1.0, ls=":", alpha=0.85))
        ax.add_patch(Rectangle(t, T, T, fill=False, ec=col, lw=4))
        ax.add_patch(Rectangle((ctx[0], ctx[1]), ctx[2] - ctx[0], ctx[3] - ctx[1], fill=False, ec="white", lw=2.2, ls="--"))
        ax.plot(*k0, marker="x", color="yellow", ms=16, mew=4)
        ax.set_xlim(0, Wd)
        ax.set_ylim(H, 0)
        ax.axis("off")
        ax.set_title(f"{title} — 굵은 상자 = 이 딸기를 담는 조각", loc="left", fontsize=17, fontweight="bold", color=INK, pad=8)
        # 가운데: 모델이 보는 조각
        ax = f.add_axes([0.43, y0, 0.27, 0.34])
        x1, y1 = t
        tile = img[y1:y1 + T, x1:x1 + T]
        ax.imshow(tile, extent=(x1, x1 + tile.shape[1], y1 + tile.shape[0], y1))
        ax.add_patch(Rectangle((ctx[0], ctx[1]), ctx[2] - ctx[0], ctx[3] - ctx[1], fill=False, ec="white", lw=2.2, ls="--"))
        if k0_in:
            ax.plot(*k0, marker="x", color="yellow", ms=16, mew=4)
        ax.set_xlim(x1, x1 + T)
        ax.set_ylim(y1 + T, y1)
        for s in ax.spines.values():
            s.set_edgecolor(col)
            s.set_linewidth(4)
            s.set_visible(True)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"모델이 보는 조각 ({T}×{T})", loc="left", fontsize=17, fontweight="bold", color=INK, pad=8)
        # 오른쪽: 결과
        msg = "줄기와 절단점이 조각 안에 있음" if k0_in else "절단점이 조각 밖 — 줄기가 잘림"
        f.text(0.72, y0 + 0.26, msg, fontsize=22, fontweight="bold", color=col)
        f.text(0.72, y0 + 0.19, f"줄기까지 담긴 딸기 {cov * 100:.0f}%", fontsize=20, color=INK)
        extra = (f"512 는 어떻게 깔아도 최대 {D['w13_upper_bound_512'] * 100:.0f}%" if T == 512
                 else "줄기 보이는 딸기 221개 모두 한 조각에 들어감")
        f.text(0.72, y0 + 0.13, extra, fontsize=15, color=MUTE)
        res = "오차 0.129 (13주차, 크롭 0.080)" if T == 512 else "오차 0.062 vs 크롭 0.057 → 차이 없음"
        f.text(0.72, y0 + 0.07, res, fontsize=18, color=col, fontweight="bold")
    save(f, "tile_schematic.png")


def fig_crop_vs_tile(row=139):
    """크롭 vs 타일 704 — 같은 실제 학습 사진(train/img/911.png #2)에서 모델이 보는 입력 비교. 맨 위 제목·부제 없음(2026-12-07 사용자 요청).
    숫자: 학습 3-fold · 줄기 보이는 딸기 221개 (results/week14/lr.json R0, tile_v3.json, tile_v3_extra.json)."""
    import cv2
    from matplotlib.patches import Rectangle
    sys.path.insert(0, str(ROOT / "eval"))
    import w13_ablation as W
    T3 = json.loads((OUT / "tile_v3.json").read_text(encoding="utf-8"))
    X = json.loads((OUT / "tile_v3_extra.json").read_text(encoding="utf-8"))
    r = W.rows_train()[row]
    bgr = cv2.imread(str(ROOT / r["image_path"]))
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, Wd = img.shape[:2]
    b = W.box_of(r)
    k0 = (float(r["k0_x"]), float(r["k0_y"]))
    crop, (x0, y0, s) = W.crop_img(img, b, 384, "resize")          # 크롭 모델 입력과 같은 방법 (딸기 박스 + 위 1배 · 옆 0.5배 · 아래 0.2배 → 384)
    k0c = ((k0[0] - x0) * 384 / s, (k0[1] - y0) * 384 / s)
    T = 704
    grid = [(int(x), int(y)) for y in (0, 52) for x in (0, 76, 152, 228, 304)]
    bw, bh = b[2] - b[0], b[3] - b[1]
    ctx = (max(b[0] - 0.5 * bw, 0), max(b[1] - bh, 0), min(b[2] + 0.5 * bw, Wd), min(b[3] + 0.2 * bh, H))
    tile = next(g for g in grid if ctx[0] >= g[0] and ctx[1] >= g[1] and ctx[2] <= g[0] + T and ctx[3] <= g[1] + T)
    FH, rh = 10.8, 0.37                                             # 가로를 줄임 (2026-12-07): 숫자 칸 없음 — 숫자는 PPT 표에
    FW = rh * FH * (Wd / H + 1) / (1 - 3 * 0.035)                  # 사진 두 칸 + 여백 3개에 딱 맞는 너비
    f = plt.figure(figsize=(FW, FH), dpi=100)

    pw, sw = rh * FH * (Wd / H) / FW, rh * FH / FW                  # 원본 사진 칸 · 모델 입력(정사각형) 칸 너비
    x1, x2 = 0.035, 0.035 + pw + 0.035
    rows_ = [("크롭 — 딸기마다 한 조각", BLUE, "crop"), ("타일 704 — 사진을 10조각으로", TEAL, "tile")]
    for j, (title, col, kind) in enumerate(rows_):
        y = 0.535 - j * 0.465
        ax = f.add_axes([x1, y, pw, rh])
        ax.imshow(img)
        if kind == "crop":
            ax.add_patch(Rectangle((x0, y0), s, s, fill=False, ec=col, lw=4))
        else:
            for g in grid:
                ax.add_patch(Rectangle(g, T, T, fill=False, ec="white", lw=1.0, ls=":", alpha=0.85))
            ax.add_patch(Rectangle(tile, T, T, fill=False, ec=col, lw=4))
        ax.plot(*k0, marker="x", color="yellow", ms=15, mew=4)
        ax.set_xlim(0, Wd)
        ax.set_ylim(H, 0)
        ax.axis("off")
        ax.set_title(title, loc="left", fontsize=21, fontweight="bold", color=col, pad=10)
        ax = f.add_axes([x2, y, sw, rh])
        if kind == "crop":
            ax.imshow(crop)
            ax.plot(*k0c, marker="x", color="yellow", ms=15, mew=4)
            lab = "모델 입력 384×384\n딸기를 가운데, 늘 비슷한 크기로"
        else:
            tx, ty = tile
            ax.imshow(img[ty:ty + T, tx:tx + T])
            ax.plot(k0[0] - tx, k0[1] - ty, marker="x", color="yellow", ms=15, mew=4)
            lab = "모델 입력 704×704\n원본 픽셀 그대로, 딸기 위치·크기 제각각"
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(4)
            sp.set_visible(True)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(lab, loc="left", fontsize=15, color=INK, pad=8, linespacing=1.3)
    f.text(x1, 0.018, "× = 사람이 찍은 절단점 · 실제 학습 사진 · 크롭 위 회색 = 사진 밖이라 회색으로 채운 부분", fontsize=13.5, color=MUTE)
    save(f, "crop_vs_tile.png")


def fig_tile_schematic():
    """(이전 도식 — 2026-12-06 사용자 요청으로 실제 사진 그림 fig_tile_photo 로 바꿈, 쓰지 않음)
    512 타일 vs 704 타일 — 딸기 + 줄기 영역(크롭과 같은 영역)이 한 타일에 다 들어가나 (도식, 사진 아님)."""
    from matplotlib.patches import Ellipse, Rectangle
    D = json.loads((OUT / "tile_diag.json").read_text(encoding="utf-8"))
    f = new("512 타일은 큰 딸기의 줄기를 자른다 — 704 로 키우면 모두 들어간다",
            f"딸기 + 줄기 영역(크롭과 같은 영역)의 한 변: 중앙값 {D['context_side_px']['p50']:.0f}px · 최대 {D['context_side_px']['max']:.0f}px · "
            f"512px 보다 큰 딸기 {D['context_side_px']['frac_gt_512'] * 100:.0f}% (줄기 보이는 {D['n_visible']}개 기준) · 아래는 도식")
    bx = (520, 330, 720, 590)                              # 예시 딸기 박스 (높이 260px — 큰 딸기)
    w_, h_ = bx[2] - bx[0], bx[3] - bx[1]
    ctx = (bx[0] - 0.5 * w_, bx[1] - 1.0 * h_, bx[2] + 0.5 * w_, bx[3] + 0.2 * h_)
    for j, (T, grid, title, cov) in enumerate(((512, [(x, y) for y in (0, 244) for x in (0, 248, 496)], "13주차 타일 512 (3×2)", D["w13"]["tile512_3x2"]["coverage"]),
                                               (704, [(int(x), int(y)) for y in (0, 52) for x in (0, 76, 152, 228, 304)], "14주차 타일 704 (5×2)", 1.0))):
        ax = f.add_axes([0.05 + j * 0.48, 0.12, 0.42, 0.6])
        ax.add_patch(Rectangle((0, 0), 1008, 756, fc="#F3EAD3", ec=MUTE, lw=1.5))
        fit = [t for t in grid if ctx[0] >= t[0] and ctx[1] >= t[1] and ctx[2] <= t[0] + T and ctx[3] <= t[1] + T]
        for t in grid:
            ax.add_patch(Rectangle(t, T, T, fill=False, ec=BLUE, lw=1.0, ls=":", alpha=0.6))
        if fit:
            ax.add_patch(Rectangle(fit[0], T, T, fill=False, ec=TEAL, lw=3.5))
        else:
            best = max(grid, key=lambda t: (min(ctx[2], t[0] + T) - max(ctx[0], t[0])) * (min(ctx[3], t[1] + T) - max(ctx[1], t[1])))
            ax.add_patch(Rectangle(best, T, T, fill=False, ec=ORANGE, lw=3.5))
        ax.add_patch(Rectangle((ctx[0], ctx[1]), ctx[2] - ctx[0], ctx[3] - ctx[1], fill=False, ec=INK, lw=2.2, ls="--"))
        ax.add_patch(Ellipse(((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2 + 10), w_, h_ * 0.95, fc="#D0342C", ec="none"))
        cx = (bx[0] + bx[2]) / 2
        ax.plot([cx, cx - 15, cx - 40], [bx[1] + 15, bx[1] - 90, bx[1] - 220], color="#3F7A2E", lw=4)    # 줄기
        ax.plot([cx - 15], [bx[1] - 60], "x", color=INK, ms=14, mew=3)                                   # 절단점
        ax.set_xlim(-10, 1018)
        ax.set_ylim(766, -10)
        ax.set_aspect("equal")
        ax.axis("off")
        msg = "줄기까지 담긴 타일 있음" if fit else "어느 타일에도 줄기까지 다 안 들어감"
        ax.set_title(f"{title} — 줄기까지 담긴 딸기 {cov * 100:.0f}%", loc="left", fontsize=19, fontweight="bold", color=INK, pad=12)
        ax.text(0, 800, f"이 딸기: {msg}", fontsize=16, color=TEAL if fit else ORANGE, fontweight="bold", va="top")
    f.text(0.05, 0.04, "점선 상자 = 크롭과 같은 영역(딸기 + 줄기) · 파란 점선 = 타일 · 굵은 상자 = 그 영역과 가장 많이 겹치는 타일 · × = 절단점 · "
           f"512 는 어떻게 깔아도 최대 {D['w13_upper_bound_512'] * 100:.0f}% 까지만 담을 수 있음", fontsize=14, color=MUTE)
    save(f, "tile_schematic.png")


def fig_fail():
    import csv as _csv
    J = json.loads((OUT / "vis_gate.json").read_text(encoding="utf-8"))
    R = list(_csv.DictReader(open(OUT / "vis_gate_per_berry.csv", encoding="utf-8")))
    t = J["t95"]
    kv = np.array([int(r["k0_v"]) for r in R])
    v = np.array([float(r["visibility"]) for r in R])
    c = np.array([float(r["k0_conf"]) for r in R])
    e = np.array([float(r["k0_err"]) if r["k0_err"] else np.inf for r in R])
    good = (kv == 2) & (e <= 0.2)
    att = (v >= 0.6) & (c >= t)
    n_s, n_h, n_a, n_e = int((att & good).sum()), int((att & (kv == 0)).sum()), int((att & (kv == 1)).sum()), int((att & (kv == 2) & ~good).sum())
    miss = good & ~att
    f = new("남은 실패는 '줄기' 문제다 — 딸기는 다 보이는데 줄기만 숨어 있다",
            f"학습 사진 완숙 후보 {len(R)}개 · 가시율 60% 기준 적용 후 자르기로 한 {int(att.sum())}개 · 절단점 = 크롭 모델 3-fold 예측")
    ax = f.add_axes([0.06, 0.5, 0.88, 0.18])
    parts = [(n_s, TEAL, f"성공 {n_s}"), (n_h, ORANGE, f"줄기 안 보이는데 자름 {n_h}"), (n_a, "#E0A458", f"줄기 애매한데 자름 {n_a}"), (n_e, BLUE, f"절단점 빗나감 {n_e}")]
    x0 = 0
    for nn, col, lab in parts:
        ax.barh(0, nn, left=x0, color=col, height=0.6)
        if nn >= 8:
            ax.text(x0 + nn / 2, 0, lab if nn > 30 else str(nn), ha="center", va="center", fontsize=17, color="white", fontweight="bold")
        x0 += nn
    ax.set_xlim(0, x0)
    ax.axis("off")
    ax.set_title(f"자르기로 한 {x0}개의 결과 — 실패 {x0 - n_s}개 중 {n_h + n_a}개가 줄기 판정", loc="left", fontsize=19, fontweight="bold", color=INK, pad=10)
    xx = 0.06
    for nn, col, lab in parts:
        f.text(xx, 0.45, "■ " + lab, fontsize=16, color=col, fontweight="bold")
        xx += 0.035 + 0.0105 * len(lab)
    ax = f.add_axes([0.06, 0.12, 0.88, 0.24])
    rng = np.random.default_rng(0)
    groups = [("실패 (자르기로 했는데 틀림)", att & ~good, ORANGE), ("놓침 (자를 수 있었는데 보류)", miss & (v >= 0.6), BLUE), ("성공", att & good, TEAL)]
    for i, (lab, m, col) in enumerate(groups):
        y = 2 - i
        xs = v[m] * 100
        ax.scatter(xs, y + rng.uniform(-0.18, 0.18, len(xs)), s=40, color=col, alpha=0.75)
        ax.text(57, y, f"{lab}  {int(m.sum())}개 · 가시율 중앙값 {np.median(xs):.0f}%", fontsize=15, color=col, va="center", ha="right")
    ax.set_xlim(20, 101)
    ax.set_ylim(-0.6, 2.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.axvline(60, color=ORANGE, lw=1.5, ls="--")
    ax.set_xlabel("딸기 가시율 (%)")
    ax.set_title("딸기 가시율로는 실패를 가를 수 없다 — 실패도, 놓친 것도 가시율 99% 근처", loc="left", fontsize=19, fontweight="bold", color=INK, pad=10)
    save(f, "fail_breakdown.png")


if __name__ == "__main__":
    {"lr": fig_lr, "lr_all": fig_lr_all, "lr_rate": fig_lr_rate, "lr_loss": fig_lr_loss, "tile": fig_tile, "vis": fig_vis, "a1": fig_a1,
     "flow": fig_flow, "tile_schematic": fig_tile_photo, "fail": fig_fail, "crop_vs_tile": fig_crop_vs_tile}[sys.argv[1]]()
