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


def fig_tile():
    J = json.loads((OUT / "tile_v3.json").read_text(encoding="utf-8"))
    X = json.loads((OUT / "tile_v3_extra.json").read_text(encoding="utf-8"))
    D = json.loads((OUT / "tile_diag.json").read_text(encoding="utf-8"))
    R, C = J["runs"], J["cmp"]
    d, p = C["tile3_minus_R0"]["median"], X["pck10"]["tile3_minus_R0"]
    f = new("타일도 줄기까지 담기게 자르면 크롭과 차이 없다",
            "모듈 C 절단점 · 학습 사진 3-fold · 줄기 보이는 딸기 221개 · 같은 학습 조건(100 epoch · σ 0.1 · 같은 85% 학습 사진)")
    # 왼쪽: 줄기까지 담긴 비율
    ax = f.add_axes([0.06, 0.16, 0.36, 0.58])
    labs = ["13주차\n타일 512 (3×2)", "13주차\n타일 v2 512 (5×4)", "14주차\n타일 v3 704 (5×2)"]
    vals = [D["w13"]["tile512_3x2"]["coverage"], D["w13"]["tile_v2_5x4"]["coverage"], 1.0]
    cols = [GRID, GRID, TEAL]
    ax.bar(range(3), [v * 100 for v in vals], color=cols, width=0.62, edgecolor=[MUTE, MUTE, TEAL], linewidth=1.5)
    for i, v in enumerate(vals):
        ax.text(i, v * 100 + 2, f"{v * 100:.0f}%", ha="center", fontsize=22, fontweight="bold", color=TEAL if i == 2 else INK)
    ax.axhline(D["w13_upper_bound_512"] * 100, color=ORANGE, lw=2, ls="--")
    ax.text(-0.42, D["w13_upper_bound_512"] * 100 + 2, f"512 타일의 한계 {D['w13_upper_bound_512'] * 100:.0f}% (영역이 512보다 큰 딸기 18%)", color=ORANGE, fontsize=14)
    ax.set_xticks(range(3), labs, fontsize=15)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.set_title("딸기 + 줄기 영역이 통째로 들어간 타일이 있는 딸기", loc="left", fontsize=19, fontweight="bold", color=INK, pad=14)
    # 오른쪽: 오차 · PCK
    ax = f.add_axes([0.55, 0.16, 0.41, 0.58])
    rows_ = [("크롭 384 · batch 32 (R0)", R["R0"], BLUE), ("크롭 384 · batch 8 (대조)", R["R0b8"], BLUE), ("타일 v3 704 · batch 8", R["tile3"], TEAL)]
    for i, (lab, r, c) in enumerate(rows_):
        y = 2 - i
        ax.barh(y, r["median"], color=c, height=0.5, alpha=0.9 if i != 1 else 0.45)
        ax.text(r["median"] + 0.002, y, f"{r['median']:.3f}  ·  PCK@0.1 {r['pck10'] * 100:.1f}%", va="center", fontsize=17, color=INK)
    ax.set_yticks([2, 1, 0], [r[0] for r in rows_], fontsize=16)
    ax.set_xlim(0, 0.105)
    ax.set_xlabel("절단점 오차 중앙값 (딸기 크기 대비, 낮을수록 좋음)")
    ax.set_title("같은 조건으로 학습한 결과", loc="left", fontsize=19, fontweight="bold", color=INK, pad=14)
    f.text(0.05, 0.80, f"타일 v3 - 크롭(R0):  오차 {d['diff']:+.3f} (95% {d['ci'][0]:+.3f} ~ {d['ci'][1]:+.3f})  ·  "
           f"PCK@0.1 {p['diff'] * 100:+.1f}%p (95% {p['ci'][0] * 100:+.1f} ~ {p['ci'][1] * 100:+.1f})  →  둘 다 차이 없음",
           fontsize=18, color=TEAL, fontweight="bold")
    T = X["timing"]
    f.text(0.05, 0.04, f"처리 시간(사진 1장, 딸기 평균 {T['berries_per_image_mean']:.1f}개): 크롭 {T['crop_ms_median']:.0f}ms (k0_v2 검출 + 딸기마다 크롭) · 타일 {T['tile_ms_median']:.0f}ms (조각 10장) · "
           "크롭 박스 = 12주차 k0_v2, 타일은 스스로 찾음", fontsize=14, color=MUTE)
    save(f, "tile_v3.png")


def fig_vis():
    J = json.loads((OUT / "vis_gate.json").read_text(encoding="utf-8"))
    B, T, V = J["bins"], J["taus"], J["verdict"]["tau0.6_minus_none"]
    f = new("가시율이 낮은 딸기는 줄기가 거의 안 보인다 — 60% 기준은 남은 위험 2개를 걸렀다",
            f"학습 사진 완숙 후보 딸기 {J['n']}개 · 가시율 = 보이는 면적 ÷ U-Net 으로 되살린 전체 면적 · 절단점 = 크롭 모델 3-fold 예측 · 가시율 60% 미만 {J['frac_below']['0.6'] * 100:.0f}%")
    ax = f.add_axes([0.06, 0.16, 0.40, 0.58])
    labs = [f"{int(b['lo'] * 100)}~{int(round(b['hi'] * 100))}%\n({b['n']}개)" for b in B]
    x = np.arange(len(B))
    ax.bar(x - 0.2, [b["stem_visible"] * 100 for b in B], width=0.38, color=TEAL, label="줄기가 보이는 비율")
    ax.bar(x + 0.2, [b["pck20_visible"] * 100 for b in B], width=0.38, color=BLUE, label="줄기 보이는 딸기 중 절단점 성공 (오차 ≤ 20%)")
    for i, b in enumerate(B):
        ax.text(i - 0.2, b["stem_visible"] * 100 + 1.5, f"{b['stem_visible'] * 100:.0f}", ha="center", fontsize=13, color=TEAL)
        ax.text(i + 0.2, b["pck20_visible"] * 100 + 1.5, f"{b['pck20_visible'] * 100:.0f}", ha="center", fontsize=13, color=BLUE)
    ax.axvline(1.5, color=ORANGE, lw=2.5, ls="--")
    ax.text(1.4, 93, "60% 기준", color=ORANGE, fontsize=15, fontweight="bold", ha="right")
    ax.set_xticks(x, labs, fontsize=13)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.set_xlabel("가시율 구간")
    h, l = ax.get_legend_handles_labels()
    f.legend(h, l, frameon=False, fontsize=15, loc="center left", bbox_to_anchor=(0.05, 0.80), ncols=2)
    ax.set_title("가시율 구간별", loc="left", fontsize=20, fontweight="bold", color=INK, pad=14)
    ax = f.add_axes([0.56, 0.16, 0.40, 0.58])
    ts = [t for t in T if t["tau"] > 0]
    xs = [t["tau"] * 100 for t in ts]
    ax.plot(xs, [t["success_rate"] * 100 for t in ts], color=BLUE, lw=3.5, marker="o", ms=8, label="자른 것 중 성공률")
    ax.plot(xs, [t["attempt_rate"] * 100 for t in ts], color=TEAL, lw=3.5, marker="o", ms=8, label="자르기로 한 비율 (전체 500개 중)")
    t0 = T[0]
    ax.axhline(t0["success_rate"] * 100, color=BLUE, lw=1.5, ls=":")
    ax.text(31, t0["success_rate"] * 100 - 4, f"가시율 거르기 없음 {t0['success_rate'] * 100:.1f}%", color=BLUE, fontsize=13)
    for tv, lab in ((50, "50% (Hemming)"), (60, "60% (Gené-Mola) ★")):
        ax.axvline(tv, color=ORANGE, lw=2, ls="--")
        ax.text(tv + 0.8 if tv == 60 else tv - 0.8, 14 if tv == 60 else 6, lab, color=ORANGE, fontsize=14,
                fontweight="bold" if tv == 60 else "normal", ha="left" if tv == 60 else "right")
    ax.set_xlim(28, 92)
    ax.set_ylim(0, 100)
    ax.set_xlabel("가시율 기준 τ (%) — 이 값 미만이면 '나중에'")
    ax.legend(frameon=False, fontsize=15, loc="center right")
    ax.set_title("기준을 바꿔 가며 (자르기로 함 = 가시율 ≥ τ ∧ 줄기 보임 판정)", loc="left", fontsize=18, fontweight="bold", color=INK, pad=14)
    s = V["success_rate"]
    f.text(0.05, 0.04, f"60% 기준 vs 거르기 없음: 자른 것 중 성공률 {s['diff'] * 100:+.1f}%p (95% {s['ci'][0] * 100:+.1f} ~ {s['ci'][1] * 100:+.1f}) → 차이 없음 · "
           "가시율 60% 미만 45개 중 '줄기 보임' 판정을 통과한 건 2개뿐(둘 다 실패) — 대부분은 이미 '줄기 안 보임'으로 보류됨", fontsize=14, color=MUTE)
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
    {"lr": fig_lr, "lr_all": fig_lr_all, "tile": fig_tile, "vis": fig_vis, "a1": fig_a1,
     "flow": fig_flow, "tile_schematic": fig_tile_photo, "fail": fig_fail}[sys.argv[1]]()
