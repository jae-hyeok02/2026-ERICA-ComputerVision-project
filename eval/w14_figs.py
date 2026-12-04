"""14주차 발표 그림. python eval/w14_figs.py lr  → results/week14/*.png (1920×1080)

색·글꼴은 13주차 그림(eval/w13_figs.py)과 같게 맞춘다. 계열 이름을 그림에 직접 적어 색만으로 구분하지 않는다.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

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
    J = json.loads((OUT / "lr.json").read_text(encoding="utf-8"))
    R = J["runs"]
    d = J["R1_minus_R0"]["median"]
    f = new("ReduceLROnPlateau — 정체 판정이 너무 일찍 걸려 덜 학습함",
            f"모듈 C 크롭 pose · 학습 사진 3-fold · 줄기 보이는 딸기 221개 · R1 - R0 오차 중앙값 {d['diff']:+.3f} (95% {d['ci'][0]:+.3f} ~ {d['ci'][1]:+.3f}) → 나빠짐")
    # 왼쪽: 학습률
    ax = f.add_axes([0.06, 0.14, 0.40, 0.62])
    e, lr = lr_col("R0", 0)
    ax.plot(e, lr, color=BLUE, lw=3.5)
    ax.text(e[-1] + 2, lr[-1], "R0 선형 감소", color=BLUE, fontsize=17, va="center", fontweight="bold")
    for k, ls in zip(range(3), ("-", "--", ":")):
        e, lr = lr_col("R1", k)
        ax.plot(e, lr, color=ORANGE, lw=3, ls=ls, label=f"R1 fold {k} — {e[-1]} epoch 에서 멈춤")
    ax.legend(frameon=False, fontsize=15, loc="upper right", labelcolor=ORANGE, handlelength=2.6)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0, 150)
    ax.set_xlabel("epoch")
    ax.set_title("학습률 (로그 눈금)", loc="left", fontsize=20, fontweight="bold", color=INK, pad=14)
    # 오른쪽: 10 epoch 마다 K0 오차
    ax = f.add_axes([0.56, 0.14, 0.40, 0.62])
    for arm, c, lab in (("R0", BLUE, "R0 선형 감소"), ("R1", ORANGE, "R1 ReduceLROnPlateau")):
        cv = [p for p in R[arm].get("curve", []) if p["epoch"] > 0]
        xs = [p["epoch"] + 1 for p in cv]               # epochN.pt = N+1 epoch 학습 후
        ys = [p["median"] for p in cv]
        ran = [fo["epochs_ran"] for fo in R[arm]["folds"]]
        xe = sum(ran) / len(ran)
        ax.plot(xs + [xe], ys + [R[arm]["median"]], color=c, lw=3.5, marker="o", ms=7)
        ax.text(xe + 2, R[arm]["median"], f"{lab}\n끝 {R[arm]['median']:.3f}", color=c, fontsize=16, va="center", fontweight="bold")
    ax.set_xlim(0, 135)
    ax.set_ylim(0, 0.26)
    ax.set_xlabel("epoch")
    ax.set_title("절단점 오차 중앙값 (딸기 크기 대비, 낮을수록 좋음)", loc="left", fontsize=20, fontweight="bold", color=INK, pad=14)
    f.text(0.05, 0.04, "R1: 내부 검증 손실(fold 당 딸기 약 50개)이 10 epoch 안 내려가면 학습률 ×0.1, 3번 뒤 정체면 멈춤 · 최대 300 epoch 이었지만 81~100 epoch 에서 멈춤 · "
           "박스 = 12주차 k0_v2", fontsize=14, color=MUTE)
    save(f, "lr_plateau.png")


def fig_lr_all():
    J = json.loads((OUT / "lr.json").read_text(encoding="utf-8"))
    R = J["runs"]
    d1, d2 = J["R2_minus_R0"]["median"], J["R1b_minus_R2"]["median"]
    f = new("더 오래 학습해도, 정체 때 학습률을 낮춰도 절단점 오차는 거의 같다",
            "모듈 C 크롭 pose · 학습 사진 3-fold · 줄기 보이는 딸기 221개 · 차이의 95% 구간이 모두 0 을 걸침 → 차이 없음 (R1 처음 설정만 나빠짐)")
    S = {"R0": (BLUE, "-", "R0 선형 감소 · 100 epoch"), "R2": (TEAL, "-", "R2 선형 감소 · 200 epoch"),
         "R1": (ORANGE, ":", "R1 ReduceLROnPlateau (처음 설정)"), "R1b": (ORANGE, "-", "R1b ReduceLROnPlateau (고친 설정, 사후)")}
    ax = f.add_axes([0.06, 0.14, 0.38, 0.55])
    hs = []
    for arm in ("R0", "R2", "R1", "R1b"):
        c, ls, lab = S[arm]
        e, lr = lr_col(arm, 0)
        hs += ax.plot(e, lr, color=c, lw=3.2, ls=ls, label=lab)
    f.legend(handles=hs, frameon=False, fontsize=16, loc="center left", bbox_to_anchor=(0.05, 0.80), ncols=4, handlelength=2.6)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0, 240)
    ax.set_xlabel("epoch")
    ax.set_title("학습률 (fold 0, 로그 눈금)", loc="left", fontsize=20, fontweight="bold", color=INK, pad=14)
    ax = f.add_axes([0.54, 0.14, 0.42, 0.55])
    ax.text(0.98, 0.97, f"R2 − R0 (더 오래)  {d1['diff']:+.3f}  (95% {d1['ci'][0]:+.3f} ~ {d1['ci'][1]:+.3f})\n"
            f"R1b − R2 (학습률 방식)  {d2['diff']:+.3f}  (95% {d2['ci'][0]:+.3f} ~ {d2['ci'][1]:+.3f})".replace("−", "-"),
            transform=ax.transAxes, ha="right", va="top", fontsize=16, color=INK, linespacing=1.6)
    ends = []
    for arm in ("R0", "R2", "R1", "R1b"):
        c, ls, lab = S[arm]
        cv = [p for p in R[arm].get("curve", []) if p["epoch"] > 0]
        xs = [p["epoch"] + 1 for p in cv]
        ys = [p["median"] for p in cv]
        ran = [fo["epochs_ran"] for fo in R[arm]["folds"]]
        xe = sum(ran) / len(ran)
        ax.plot(xs + [xe], ys + [R[arm]["median"]], color=c, lw=3, ls=ls, marker="o", ms=5)
        ends.append((xe, R[arm]["median"], c, arm))
    for xe, y, c, arm in ends:
        ax.plot([xe], [y], "o", color=c, ms=11)
    lab_y = {"R0": 0.040, "R2": 0.030, "R1": 0.095, "R1b": 0.085}
    for xe, y, c, arm in ends:
        ax.annotate(f"{arm} {y:.3f}", (xe, y), (xe + (6 if arm != "R0" else -8), lab_y[arm]), color=c, fontsize=16, fontweight="bold",
                    ha="left" if arm != "R0" else "right", arrowprops=dict(arrowstyle="-", color=c, lw=1))
    ax.set_xlim(0, 260)
    ax.set_ylim(0, 0.26)
    ax.set_xlabel("epoch")
    ax.set_title("절단점 오차 중앙값 (딸기 크기 대비, 낮을수록 좋음) · 큰 점 = 마지막", loc="left", fontsize=19, fontweight="bold", color=INK, pad=14)
    f.text(0.05, 0.04, "R1b: 학습률 0.002 고정 → 100 epoch 이후 정체(20 epoch) 때 ×0.1, 3번 뒤 정체면 멈춤 (180~226 epoch 에서 멈춤) · R1 은 정체 판정이 너무 일찍 걸린 처음 설정 · "
           "박스 = 12주차 k0_v2", fontsize=14, color=MUTE)
    save(f, "lr_compare.png")


if __name__ == "__main__":
    {"lr": fig_lr, "lr_all": fig_lr_all}[sys.argv[1]]()
