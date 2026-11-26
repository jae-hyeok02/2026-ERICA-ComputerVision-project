"""깊이 모델 비교 그림 (13주차).

  python eval/w13_fig_depth.py        → results/week13/depth_models.png, depth_maps.png
  python eval/w13_fig_depth.py pro    → results/week13/depth_pro.png (Depth Pro 계열만: 깊이 지도·거리 산점도·수치)
  python eval/w13_fig_depth.py da     → results/week13/depth_anything.png (Depth Anything 계열만, 같은 틀)
"""
import json
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np

import w13_figs as F
from w13_figs import BLUE, GRID, INK, MUTE, ORANGE, ROOT, TEAL

KOD = {"dp2-s": "Depth Pro 2 S", "dp2-b": "Depth Pro 2 B", "dp2-l": "Depth Pro 2 L", "dp2-h": "Depth Pro 2 H+", "dp1": "Depth Pro (1)", "da3m": "Depth Anything 3 Metric-L",
       "da3n": "Depth Anything 3 Nested G-L",
       "dav2-s": "Depth Anything V2 S", "dav2-b": "Depth Anything V2 B", "dav2-l": "Depth Anything V2 L", "moge2-b": "MoGe-2 B", "moge2-l": "MoGe-2 L",
       "uni2-b": "UniDepth V2 B", "uni2-l": "UniDepth V2 L"}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    A = json.loads((ROOT / "results" / "week13" / "depth_analysis.json").read_text(encoding="utf-8"))
    Mo, Ba, c = A["models"], A["baseline"], A["camera"]
    names = sorted(Mo, key=lambda n: Mo[n]["known"]["cal"]["mae"])
    f = F.new(f"사진 한 장 깊이 모델 {len(Mo)}종 — 절단에 쓸 수 있나",
              f"딸기 RGB-D 실측 사진 495장(거리 {100 * Ba['z_pct']['p5']:.0f}~{100 * Ba['z_pct']['p95']:.0f}cm) · 채점 딸기 {Ba['const']['n']}개 · "
              f"줄기 {Ba['offset']['n']}개 · 초점거리는 알려 줌(Depth Anything V2 만 초점거리를 받지 않음)")
    y = np.arange(len(names))[::-1]
    cols = [("① 실제보다 얼마나 멀게 봤나", lambda q: 100 * q["bias"], "+{:.0f}%", None, None),
            ("② 배율 한 번 맞춘 뒤 거리 오차", lambda q: q["cal"]["mae"], "{:.0f}mm", Ba["const"]["mae"], "늘 같은 거리로 답"),
            ("③ 딸기 대비 줄기 깊이 오차", lambda q: q["rel"]["mae"], "{:.0f}mm", Ba["offset"]["mae"], f"늘 {Ba['offset_mm']:.0f}mm 뒤로 답")]
    for j, (t, g, fm, base, bl) in enumerate(cols):
        ax = f.add_axes([0.195 + j * 0.268, 0.17, 0.215, 0.56])
        v = [g(Mo[n]["known"]) for n in names]
        ax.barh(y, v, 0.62, color=[TEAL if n.startswith("dp2") else BLUE for n in names], zorder=3)
        for yi, vi in zip(y, v):
            ax.text(vi + max(v) * 0.02, yi, fm.format(vi), va="center", fontsize=15, color=INK, zorder=6, bbox=dict(facecolor=F.BG, edgecolor="none", pad=1.5))
        if base:
            ax.axvline(base, color=ORANGE, lw=3, zorder=4)
            ax.text(base + max(v) * 0.02, len(names) - 0.3, f"{bl}: {base:.0f}mm", color=INK, fontsize=14, ha="left", fontweight="bold", zorder=6, bbox=dict(facecolor=F.BG, edgecolor="none", pad=2))
        ax.set_yticks(y, [KOD[n] for n in names] if j == 0 else [""] * len(names), fontsize=15, color=INK)
        ax.set_xlim(0, max(v) * 1.2)
        ax.set_ylim(-0.6, len(names) + 0.2)
        ax.tick_params(length=0)
        ax.set_title(t, loc="left", fontsize=17, fontweight="bold", color=INK, pad=14)
        ax.xaxis.grid(True, color=GRID, zorder=0)
        ax.spines["left"].set_visible(False)
    f.text(0.05, 0.085, f"주황 선(단순한 기준)보다 막대가 길면 모델을 쓸 이유가 없다. 깊이 카메라도 줄기는 {c['stems']}개 중 {c['ok']}개"
           f"({100 * c['ok'] / c['stems']:.0f}%)만 제대로 잰다.", fontsize=17, color=INK, fontweight="bold")
    f.text(0.05, 0.045, "청록 = Depth Pro 2 · 배율·기준값은 장면 30%로 정하고 70%로 채점 · ③의 줄기 기준값은 깊이 카메라가 딸기 ±6cm 안에서 잰 줄기만 · "
           "데이터: imanlab strawberry-pp-w-r (CC-BY-NC-SA)", fontsize=14, color=MUTE)
    F.save(f, "depth_models.png")

    import w13_depth_compare as D
    sc = D.scenes()
    k = next(q for q in (40, 80, 120, 160, 200) if (D.OUT / f"map_dp2-l_{q}.npy").exists())
    img = cv2.cvtColor(cv2.imread(sc[k] + "_rgb.png"), cv2.COLOR_BGR2RGB)
    gt = np.load(sc[k] + "_rdepth.npy").astype(np.float32) / 1000
    show = [("색 사진", img), ("깊이 카메라 (기준)", gt)]
    show += [(KOD[n], np.load(D.OUT / f"map_{n}_{k}.npy").astype(np.float32) * Mo[n]["known"]["scale"]) for n in ("dp2-l", "dp1", "da3m", "moge2-l", "uni2-l", "dav2-l")]
    f = F.new("같은 사진을 모델마다 어떻게 봤나", "배율을 맞춘 뒤 같은 색 눈금(15~45cm, 옅을수록 가까움) · 검은 곳은 깊이 카메라가 못 잰 곳 · 장면 1개 예시")
    for q, (t, m) in enumerate(show):
        ax = f.add_axes([0.05 + (q % 4) * 0.228, 0.46 - (q // 4) * 0.39, 0.215, 0.215 * 1920 / 1080 * 480 / 640])
        if m.ndim == 3:
            ax.imshow(m)
        else:
            cm = plt.get_cmap("YlGnBu").copy()
            cm.set_bad("black")
            ax.imshow(np.ma.masked_where((m < 0.1) & t.startswith("깊이 카메라"), m), cmap=cm, vmin=0.15, vmax=0.45)
        ax.axis("off")
        ax.set_title(t, fontsize=17, loc="left", color=INK, fontweight="bold", pad=8)
    F.save(f, "depth_maps.png")


PRO = ["dp2-h", "dp2-l", "dp2-b", "dp2-s", "dp1"]
DA = ["da3n", "da3m", "dav2-l", "dav2-b", "dav2-s"]
SHORT = {"dp2-h": "DP2 H+", "dp2-l": "DP2 L", "dp2-b": "DP2 B", "dp2-s": "DP2 S", "dp1": "Depth Pro 1",
         "da3n": "DA3 Nested G-L", "da3m": "DA3 Metric-L", "dav2-l": "DA V2 L", "dav2-b": "DA V2 B", "dav2-s": "DA V2 S"}
FAM = {
    "pro": dict(models=PRO, out="depth_pro.png",
                title="Depth Pro 계열 — 모두 멀게 보고, 배율을 맞춰도 H+ 거리만 기준보다 낫다",
                who="Depth Pro 2 네 크기와 Depth Pro(1) · 초점거리는 알려 줌"),
    "da": dict(models=DA, out="depth_anything.png",
               title="Depth Anything 계열 — 가장 큰 모델이 오히려 더 빗나간다",
               who="DA3 두 가지와 V2 세 크기 · 초점거리는 V2 만 안 받음"),
}


def pro(fam="pro"):
    """한 계열만 모아 본 그림: 같은 장면의 깊이 지도 · 실제 거리 대비 답한 거리 · 수치 표."""
    import w13_depth_compare as D
    sys.stdout.reconfigure(encoding="utf-8")
    A = json.loads((ROOT / "results" / "week13" / "depth_analysis.json").read_text(encoding="utf-8"))
    Mo, Ba = A["models"], A["baseline"]
    PRO = FAM[fam]["models"]
    best = min(PRO, key=lambda n: Mo[n]["known"]["cal"]["mae"])
    R = {n: json.loads((D.OUT / f"{n}.json").read_text(encoding="utf-8"))["modes"]["known"]["rows"] for n in PRO}
    sc = D.scenes()
    ks = [q for q in (0, 40, 80, 120, 160, 200) if all((D.OUT / f"map_{n}_{q}.npy").exists() for n in PRO)]
    k = max(ks, key=lambda q: len(R[PRO[0]][q]["berries"]))
    f = F.new(FAM[fam]["title"],
              f"딸기 RGB-D 실측 495장 · {FAM[fam]['who']} · 위: 장면 1개(배율 맞춘 뒤, 15~45cm 같은 색 눈금, 옅을수록 가까움)")
    img = cv2.cvtColor(cv2.imread(sc[k] + "_rgb.png"), cv2.COLOR_BGR2RGB)
    gt = np.load(sc[k] + "_rdepth.npy").astype(np.float32) / 1000
    show = [("색 사진", img), ("깊이 카메라 (기준)", gt)] + [(KOD[n] if fam == "pro" else SHORT[n], np.load(D.OUT / f"map_{n}_{k}.npy").astype(np.float32) * Mo[n]["known"]["scale"]) for n in PRO]
    cm = plt.get_cmap("YlGnBu").copy()
    cm.set_bad("black")
    w = (0.90 - 6 * 0.008) / 7
    for q, (t, m) in enumerate(show):
        ax = f.add_axes([0.05 + q * (w + 0.008), 0.60, w, w * 1920 / 1080 * 480 / 640])
        ax.imshow(m) if m.ndim == 3 else ax.imshow(np.ma.masked_where((m < 0.1) & (q == 1), m), cmap=cm, vmin=0.15, vmax=0.45)
        ax.axis("off")
        ax.set_title(t, fontsize=15, loc="left", color=INK, fontweight="bold", pad=6)

    f.text(0.05, 0.525, "실제 거리(깊이 카메라) → 모델이 답한 거리, 배율 맞추기 전", fontsize=18, fontweight="bold", color=INK)
    pw = (0.52 - 4 * 0.018) / 5
    for j, n in enumerate(PRO):
        z = np.array([b["z"] for r in R[n] for b in r["berries"]]) * 100
        p = np.array([b["p"] for r in R[n] for b in r["berries"]]) * 100
        ax = f.add_axes([0.05 + j * (pw + 0.018), 0.155, pw, 0.30])
        ax.plot([0, 150], [0, 150], color=MUTE, lw=1.5, ls=(0, (4, 3)), zorder=2)
        ax.scatter(z, np.clip(p, 0, 148), s=9, color=TEAL if n.startswith("dp2") else BLUE, alpha=0.35, lw=0, zorder=3)
        ax.set_xlim(12, 38)
        ax.set_ylim(0, 150)
        ax.set_xticks([15, 25, 35])
        ax.set_yticks([0, 50, 100, 150] if j == 0 else [])
        ax.tick_params(length=0, labelsize=14)
        ax.yaxis.grid(True, color=GRID, zorder=0)
        ax.set_title(SHORT[n], fontsize=16, loc="left", color=INK, fontweight="bold", pad=6)
        ax.text(0.04, 0.96, f"+{100 * Mo[n]['known']['bias']:.0f}% 멀게", transform=ax.transAxes, va="top", fontsize=16, fontweight="bold", color=INK)
        if j == 0:
            ax.set_ylabel("답한 거리 (cm)", fontsize=14)
        ax.set_xlabel("실제 (cm)", fontsize=14)
    f.text(0.05, 0.062, "점선 = 맞게 답한 경우. 점이 점선 위로 갈수록 멀게 본 것.", fontsize=15, color=MUTE)

    x0, cols = 0.605, [("", 0.0), ("멀게 본 정도", 0.165), ("거리 오차", 0.228), ("줄기 오차", 0.285), ("한 장", 0.345)]
    f.text(x0, 0.525, "배율을 한 번 맞춘 뒤 (mm, 작을수록 좋음)", fontsize=18, fontweight="bold", color=INK)
    y = 0.465
    for t, dx in cols:
        f.text(x0 + dx, y, t, fontsize=15, color=MUTE, ha="left" if dx == 0 else "right")
    rows = [(KOD[n] if fam == "pro" else SHORT[n], f"+{100 * Mo[n]['known']['bias']:.0f}%", f"{Mo[n]['known']['cal']['mae']:.0f}", f"{Mo[n]['known']['rel']['mae']:.0f}",
             f"{Mo[n]['known']['ms']:.0f}ms", n == best) for n in PRO]
    rows.append(("모델 없이 늘 같은 값", "", f"{Ba['const']['mae']:.0f}", f"{Ba['offset']['mae']:.0f}", "0ms", False))
    for i, (nm, b, c, r, ms, hi) in enumerate(rows):
        yy = y - 0.052 * (i + 1) - (0.012 if i == len(rows) - 1 else 0)
        if i == len(rows) - 1:
            f.add_artist(plt.Line2D([x0, x0 + 0.347], [yy + 0.034, yy + 0.034], color=GRID, lw=2, transform=f.transFigure))
        for (t, dx), v in zip(cols, (nm, b, c, r, ms)):
            f.text(x0 + dx, yy, v, fontsize=16, color=ORANGE if i == len(rows) - 1 and dx else INK, fontweight="bold" if hi else "normal", ha="left" if dx == 0 else "right")
    mem = (f"H+ {Mo['dp2-h']['known']['peak_mb'] / 1000:.1f}GB · L {Mo['dp2-l']['known']['peak_mb'] / 1000:.1f}GB · Depth Pro 1 {Mo['dp1']['known']['peak_mb'] / 1000:.1f}GB" if fam == "pro"
           else " · ".join(f"{SHORT[n].replace('DA3 ', '').replace('DA ', '')} {Mo[n]['known']['peak_mb'] / 1000:.1f}GB" for n in PRO[:3]))
    f.text(x0, 0.062, f"주황 = 모델 없이 거리는 늘 {100 * Ba['const_m']:.0f}cm, 줄기는 늘 딸기 {Ba['offset_mm']:.0f}mm 뒤로 답한 기준\nGPU 메모리: {mem}",
           fontsize=14, color=MUTE, va="bottom")
    f.text(0.05, 0.018, ("" if fam == "pro" else "DA = Depth Anything, G-L = Giant-Large · ") + "데이터: imanlab strawberry-pp-w-r (CC-BY-NC-SA) · 배율은 장면 30%로 정하고 70%로 채점 · 줄기는 깊이 카메라가 잰 것만(전체의 56%)", fontsize=13, color=MUTE)
    F.save(f, FAM[fam]["out"])


if __name__ == "__main__":
    pro(sys.argv[1]) if sys.argv[1:2] and sys.argv[1] in FAM else main()
