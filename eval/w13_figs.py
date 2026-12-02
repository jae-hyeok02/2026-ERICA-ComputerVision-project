"""13주차 발표 그림. python eval/w13_figs.py amodal|ablation|loss|depth  → results/week13/*.png (1920×1080)

색은 12주차 덱(배경 #fff7e6, 글자 #2a3320)에 맞추되, 덱의 초록·주황 쌍은 색각 이상에서 구분이 안 돼(ΔE 1.8)
계열 색은 검증을 통과한 파랑 #2a6fc4 · 주황 #c2601a · 청록 #1a9a6c 를 쓴다. 이름을 그림에 직접 적어 색만으로 구분하지 않는다.
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
OUT = ROOT / "results" / "week13"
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


# ---------------------------------------------------------------- 모듈 D
def outline(img, m, col, th, dash=False):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in cs:
        c = c.reshape(-1, 2)
        if not dash:
            cv2.polylines(img, [c], True, col, th, cv2.LINE_AA)
        else:
            for k in range(0, len(c) - 8, 16):
                cv2.polylines(img, [c[k:k + 9]], False, col, th, cv2.LINE_AA)


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def fig_amodal():
    import w13_amodal as W
    from modules import d_amodal as A
    par = W.to_np(json.loads((W.OUT / "params.json").read_text(encoding="utf-8")))
    M = json.loads((W.OUT / "metrics.json").read_text(encoding="utf-8"))["val"]
    ms, cols = ["hull12", "ellipse13", "shape13"], [BLUE, ORANGE, TEAL]
    names = ["12주차 · 볼록 껍질 타원", "13주차 · 한쪽 벌점 타원", "13주차 · 딸기 모양"]
    # 1) 막대: 가시율 구간별 IoU
    f = new("가려진 딸기 모양 되살리기 — 얼마나 맞았나", f"검증 사진의 완전한 딸기 {M['n_berries']}개를 일부러 가리고(잎·직선·다른 딸기) 되살린 모양을 원래 모양과 비교 · {M['methods']['hull12']['n']:,}번")
    ax = f.add_axes([0.06, 0.24, 0.55, 0.5])
    labs = [f"{int(100 * b['lo'])}~{int(100 * b['hi'])}%" for b in M["methods"]["hull12"]["bins"]]
    x = np.arange(len(labs))
    for k, (m, c, n) in enumerate(zip(ms, cols, names)):
        v = [b["iou"] for b in M["methods"][m]["bins"]]
        ax.bar(x + (k - 1) * 0.27, v, 0.25, color=c, label=n, zorder=3)
        for xi, vi in zip(x, v):
            ax.text(xi + (k - 1) * 0.27, vi + 0.008, f"{vi:.2f}", ha="center", fontsize=14, color=INK)
    ax.set_xticks(x, labs)
    ax.set_xlabel("보이는 비율 (작을수록 많이 가림)", fontsize=17)
    ax.set_ylim(0, 1.0)
    ax.set_title("겹친 비율 IoU (1 = 완전히 같음)", loc="left", fontsize=19, fontweight="bold", color=INK, pad=14)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.legend(frameon=False, fontsize=16, loc="upper left", ncols=3, bbox_to_anchor=(-0.02, -0.14))
    for j, (k, t, fm) in enumerate([("iou", "모양 IoU 평균", "{:.3f}"), ("vis_mae", "가시율 오차", "{:.3f}"), ("dlen", "길이 오차", "{:.1%}")]):
        y = 0.70 - j * 0.2
        f.text(0.67, y, t, fontsize=19, fontweight="bold", color=INK)
        for q, (m, c, n) in enumerate(zip(ms, cols, ["12주차", "타원", "딸기 모양"])):
            f.text(0.67 + q * 0.105, y - 0.045, n, fontsize=15, color=MUTE)
            f.text(0.67 + q * 0.105, y - 0.1, fm.format(M["methods"][m][k]), fontsize=29, fontweight="bold", color=c)
    f.text(0.05, 0.045, "값은 학습셋 합성 가림으로 정하고 검증셋에서 확인 · 테스트셋 미사용 · 정답 출처: 자동 계산(사람이 그린 원래 마스크를 잘라 만든 가림)", fontsize=15, color=MUTE)
    save(f, "d_amodal_bars.png")
    # 2) 실제로 가려진 딸기 (정답 없음)
    import csv
    items = []
    for ip in W.images("val"):
        lab = cv2.imread(str(W.CLEAN / "val" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED)
        img = None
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
    sel = items[:: max(1, len(items) // 8)][:8]
    f = new("실제로 가려진 딸기에 적용", "검증 사진 · 가려진 정도가 큰 순으로 고르게 8개(잘 된 것만 고르지 않음) · 정답이 없어 눈으로만 확인")
    for q, (sol, ip, i) in enumerate(sel):
        img = cv2.cvtColor(cv2.imread(str(ROOT / ip)), cv2.COLOR_BGR2RGB)
        m = cv2.imread(str(W.CLEAN / "val" / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED) == i
        vis = img.copy()
        outline(vis, W.restore("hull12", m), rgb(BLUE), 2)
        outline(vis, W.restore("shape13", m, par), rgb(TEAL), 3)
        outline(vis, m, (255, 255, 255), 2)
        ys, xs = np.nonzero(W.restore("shape13", m, par) | m)
        cx, cy, r = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2, int(max(np.ptp(xs), np.ptp(ys)) * 0.72)
        y0, x0 = max(cy - r, 0), max(cx - r, 0)
        ax = f.add_axes([0.05 + (q % 4) * 0.228, 0.47 - (q // 4) * 0.37, 0.345 * 1080 / 1920, 0.345])
        ax.imshow(vis[y0:cy + r, x0:cx + r], aspect="auto")
        ax.axis("off")
    f.text(0.05, 0.045, "흰 선 = 보이는 딸기   파란 선 = 12주차 타원   청록 선 = 13주차 딸기 모양", fontsize=17, color=INK)
    save(f, "d_amodal_real.png")


# ---------------------------------------------------------------- 모듈 C 재실험
def load_ab():
    return json.loads((OUT / "ablation.json").read_text(encoding="utf-8"))


def forest(ax, R, names, labels, key, fmt, good="low", hl=None, pct=False):
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        v, (lo, hi) = R[n][key], R[n]["ci"][key]
        c = TEAL if n == hl else BLUE
        ax.plot([lo, hi], [yi, yi], color=c, lw=3, solid_capstyle="round", zorder=2)
        ax.plot(v, yi, "o", ms=12, color=c, mec=BG, mew=2, zorder=3)
        ax.text(1.02, yi, fmt.format(100 * v if pct else v), transform=ax.get_yaxis_transform(), va="center", fontsize=19, fontweight="bold", color=INK)
    ax.set_yticks(y, labels, fontsize=17, color=INK)
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(names) - 0.4)
    if pct:
        ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")


def fig_ablation():
    J = load_ab()
    R, P = J["runs"], J["pairs"]
    n4 = [n for n in ("p12e40", "p12e100", "p24e40", "p24e100") if n in R]
    if len(n4) == 4:
        f = new("손실 가중치와 epoch, 하나씩만 바꿔 다시 실험", "학습 사진을 3등분해 학습에 안 쓴 사진으로 채점 · 과경 보임 221개(12주차는 22개) · 나머지 조건·시드 동일 · 막대 = 95% 구간")
        lab = ["가중치 12 · 40 epoch", "가중치 12 · 100 epoch", "가중치 24 · 40 epoch", "가중치 24 · 100 epoch"]
        ax = f.add_axes([0.21, 0.24, 0.27, 0.5])
        forest(ax, R, n4, lab, "median", "{:.3f}")
        ax.set_title("절단점 오차 중앙값 (낮을수록 좋음)", loc="left", fontsize=19, fontweight="bold", color=INK, pad=14)
        ax = f.add_axes([0.60, 0.24, 0.27, 0.5])
        forest(ax, R, n4, [""] * 4, "pck10", "{:.1f}%", pct=True)
        ax.set_title("10% 안에 찍은 비율 (높을수록 좋음)", loc="left", fontsize=19, fontweight="bold", color=INK, pad=14)
        a, b, c = P["p24e100-p12e100"]["median"], P["p24e100-p24e40"]["median"], P["p24e40-p12e100"]["median"]
        g = lambda q: f"{q['diff']:+.3f} (95% {q['lo']:+.3f} ~ {q['hi']:+.3f})"  # noqa: E731
        f.text(0.05, 0.135, f"가중치만 12→24 (100 epoch): {g(a)}      epoch만 40→100 (가중치 24): {g(b)}", fontsize=18, color=INK, fontweight="bold")
        f.text(0.05, 0.085, f"12주차 비교(24·40 epoch에서 12·100 epoch를 뺀 값): {g(c)} → 구간에 0이 들어 있어 차이라고 할 수 없음", fontsize=18, color=INK)
        f.text(0.05, 0.04, "체크포인트는 모두 마지막 epoch(평가 사진으로 고르지 않음) · 정답 출처: 사람이 찍은 절단점 · 검증·테스트셋 미사용", fontsize=15, color=MUTE)
        save(f, "c_weight_epoch.png")
    order = [n for n in ("p24e100", "full_cr", "tile512", "tile768", "c384", "c384half", "n576", "c576", "c384s01") if n in R]
    from w13_report import KO
    f = new("입력 방식 비교 — 전체 사진, 타일, 크롭", "같은 사진 나누기·같은 딸기 221개·가중치 24·100 epoch · 크롭은 전체 사진 모델이 찾은 박스로 자름 · 막대 = 95% 구간")
    lab = [KO[n] if n != "p24e100" else "전체 사진 1024 (12주차 증강)" for n in order]
    ax = f.add_axes([0.25, 0.14, 0.25, 0.64])
    forest(ax, R, order, lab, "pck10", "{:.1f}%", pct=True, hl="c384")
    ax.set_title("10% 안에 찍은 비율 (높을수록 좋음)", loc="left", fontsize=18, fontweight="bold", color=INK, pad=12)
    ax = f.add_axes([0.62, 0.14, 0.25, 0.64])
    forest(ax, R, order, [""] * len(order), "hold95", "{:.0f}%", pct=True, hl="c384")
    ax.set_title("안전 조건에서 괜히 보류한 비율 (낮을수록 좋음)", loc="left", fontsize=18, fontweight="bold", color=INK, pad=12)
    f.text(0.05, 0.045, "안전 조건 = 안 보이는 줄기를 95% 이상 '안 보임'으로 잡는 임계값 · 청록 = 12주차에 쓴 방식", fontsize=15, color=MUTE)
    save(f, "c_input.png")


def fig_loss():
    import pandas as pd
    RUN = ROOT / "runs" / "w13_abl"

    def mean(n, col):
        L = []
        for k in range(3):
            d = pd.read_csv(RUN / f"{n}_f{k}" / "results.csv")
            d.columns = [c.strip() for c in d.columns]
            L.append(d[col].to_numpy())
        return np.mean(L, 0)
    f = new("손실 곡선 다시 보기 — 같은 100 epoch, 가중치로 나눈 값", "3-fold 평균 · 점 위치 손실은 로그에 가중치가 곱해져 있어 12와 24를 나란히 놓으면 안 됨 → 가중치로 나눠 같은 눈금으로")
    for j, (col, t, div) in enumerate([("val/pose_loss", "점 위치 손실 ÷ 가중치 (×1000)", True), ("val/kobj_loss", "보임 신뢰도 손실", False)]):
        ax = f.add_axes([0.07 + j * 0.31, 0.2, 0.26, 0.54])
        for n, c, w, l in (("p12e100", BLUE, 12, "가중치 12"), ("p24e100", ORANGE, 24, "가중치 24")):
            y = mean(n, col) / (w / 1000 if div else 1)
            ax.plot(np.arange(1, len(y) + 1), y, color=c, lw=2.5, label=l)
        ax.set_ylim(0, 12 if div else 0.5)
        ax.legend(frameon=False, fontsize=16, loc="upper right")
        ax.set_title(t, loc="left", fontsize=19, fontweight="bold", color=INK, pad=12)
        ax.set_xlabel("epoch", fontsize=16)
        ax.yaxis.grid(True, color=GRID)
    R = load_ab()["runs"]
    ax = f.add_axes([0.69, 0.2, 0.22, 0.54])
    for n, c, l in (("p12e100", BLUE, "가중치 12"), ("p24e100", ORANGE, "가중치 24")):
        cv = R[n]["curve"]
        ep = [q["epoch"] for q in cv[0]]
        y = np.mean([[q["median"] for q in k] for k in cv], 0)
        ax.plot(ep, y, "o-", color=c, lw=2.5, ms=7, label=l)
        ax.text(ep[-1], y[-1] + 0.008, f"{y[-1]:.3f}", color=INK, fontsize=16, ha="center", fontweight="bold")
    ax.set_title("실제 절단점 오차 (중앙값)", loc="left", fontsize=19, fontweight="bold", color=INK, pad=12)
    ax.set_xlabel("epoch", fontsize=16)
    ax.set_ylim(0, 0.34)
    ax.legend(frameon=False, fontsize=16, loc="lower left")
    ax.yaxis.grid(True, color=GRID)
    f.text(0.05, 0.085, "100 epoch까지 뚜렷하게 나빠지지 않는다 → 12주차의 '19 epoch 이후 과적합'은 재현되지 않음", fontsize=18, color=INK, fontweight="bold")
    f.text(0.05, 0.04, "학습에 안 쓴 사진으로 잰 손실·오차 · 3등분 평균(오차는 fold 중앙값의 평균이라 앞 표와 조금 다름) · 12주차 판단에 쓴 점 mAP는 점이 있는 박스가 22%뿐인 지표", fontsize=15, color=MUTE)
    save(f, "c_loss.png")


# ---------------------------------------------------------------- 깊이
def fig_depth():
    S = json.loads((ROOT / "runs" / "w13_depth" / "summary.json").read_text(encoding="utf-8"))
    KOD = {"dp2-s": "Depth Pro 2 S", "dp2-b": "Depth Pro 2 B", "dp2-l": "Depth Pro 2 L", "dp1": "Depth Pro (1)", "da3m": "Depth Anything 3 Metric-L",
           "dav2-s": "Depth Anything V2 S", "dav2-b": "Depth Anything V2 B", "dav2-l": "Depth Anything V2 L", "moge2-b": "MoGe-2 B", "moge2-l": "MoGe-2 L",
           "uni2-b": "UniDepth V2 B", "uni2-l": "UniDepth V2 L"}
    names = sorted([n for n in S if n in KOD], key=lambda n: S[n]["known"]["cal"]["berry"]["mae_mm"])
    f = new("사진 한 장으로 잰 깊이, 모델별 차이", f"딸기 RGB-D 실측 사진(16~32cm 거리) · 채점 딸기 {S[names[0]]['known']['cal']['berry']['n']}개 · 카메라 초점거리는 알려 줌 · 우리 학습에 안 쓴 데이터")
    y = np.arange(len(names))[::-1]
    for j, (k, t) in enumerate([("raw", "그대로 쓸 때 오차 (mm)"), ("cal", "배율 한 번 맞춘 뒤 오차 (mm)")]):
        ax = f.add_axes([0.21 + j * 0.29, 0.14, 0.23, 0.62])
        v = [S[n]["known"][k]["berry"]["mae_mm"] for n in names]
        cs = [TEAL if n.startswith("dp2") else BLUE for n in names]
        ax.barh(y, v, 0.62, color=cs, zorder=3)
        for yi, vi in zip(y, v):
            ax.text(vi + max(v) * 0.02, yi, f"{vi:.0f}", va="center", fontsize=16, fontweight="bold", color=INK)
        ax.set_yticks(y, [KOD[n] for n in names] if j == 0 else [""] * len(names), fontsize=16, color=INK)
        ax.set_xlim(0, max(v) * 1.15)
        ax.tick_params(length=0)
        ax.set_title(t, loc="left", fontsize=18, fontweight="bold", color=INK, pad=12)
        ax.xaxis.grid(True, color=GRID, zorder=0)
        ax.spines["left"].set_visible(False)
    f.text(0.775, 0.775, "절단점 오차", fontsize=16, fontweight="bold")
    f.text(0.865, 0.775, "한 장 시간", fontsize=16, fontweight="bold")
    f.text(0.935, 0.775, "GPU", fontsize=16, fontweight="bold")
    for yi, n in zip(y, names):
        yy = 0.14 + 0.62 * (yi - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])
        q = S[n]["known"]
        f.text(0.775, yy, f"{q['cal']['pp']['mae_mm']:.0f} mm", fontsize=16, va="center")
        f.text(0.865, yy, f"{q['ms']:.0f} ms", fontsize=16, va="center")
        f.text(0.935, yy, f"{q['peak_mb'] / 1000:.1f} GB", fontsize=16, va="center")
    f.text(0.05, 0.045, "배율은 장면 30%로 하나만 정해 나머지 70%에 적용 · 청록 = Depth Pro 2 · RTX 4060 Ti 8GB · 기준값은 깊이 카메라(D435i)라 몇 mm 오차 포함", fontsize=15, color=MUTE)
    save(f, "depth_models.png")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for a in sys.argv[1:]:
        {"amodal": fig_amodal, "ablation": fig_ablation, "loss": fig_loss, "depth": fig_depth}[a]()
