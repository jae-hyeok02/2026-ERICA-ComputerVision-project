"""13주차 깊이 모델 비교 — 사진 한 장으로 잰 깊이가 실제 깊이(RGB-D 카메라)와 얼마나 맞나.

  python eval/w13_depth_compare.py run <모델> [--limit N]     # 예: dp2-s dp2-b dp2-l dp2-h dp1 da3m da3n dav2-b moge2-b moge2-l uni2-b uni2-l
  python eval/w13_depth_compare.py report                     # runs/w13_depth/*.json → summary.json

데이터: imanlab strawberry-pp-w-r-dataset (Tafuro 외, ICRA 2022, CC-BY-NC-SA). Intel RealSense D435i, 640×480, 깊이는 색 사진에 맞춰져 있음(mm).
        장면(폴더)마다 1장씩 무작위로 뽑음(시드 0). 카메라 값은 같은 데이터의 포인트클라우드에서 역산: fx 616.42 fy 615.86 cx 327.16 cy 235.88
        우리 학습·검증·테스트 사진과 겹치지 않는다.
정답 범위: 0.12~1.0 m 의 유효한 깊이만 (로봇이 손을 뻗는 거리). 깊이 카메라도 ±몇 mm 오차가 있다 → 정답이 아니라 '기준값'.
지표 (결과 보기 전에 정함)
  딸기 깊이 오차 = |예측 - 기준| (딸기 마스크 안쪽 중앙값끼리). 세 가지로 잰다.
    raw   그대로 (카메라 초점거리는 알려 줌)
    cal   장면 30%로 배율 하나를 구해 나머지 70%에 적용 (현장에서 한 번만 보정하는 상황)
    img   사진마다 가까운 화소(0.12~1.0m) 전체의 중앙값으로 배율을 맞춤 (실제로는 깊이 카메라가 있어야 가능)
  절단점 깊이 오차 = 라벨된 절단점(PP) 위치의 깊이 오차. 기준 깊이가 딸기 깊이 ±60 mm 밖이면(줄기가 얇아 뒤 배경이 잡힌 경우) 뺀다.
  같은 사진 속 딸기 두 개의 앞뒤 순서를 맞힌 비율(차이 10 mm 이상인 쌍).
  속도는 한 장씩, 준비운동 5장 뒤 중앙값. 메모리는 GPU 최대 예약량.
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "w13_depth"
DATA = Path(os.environ.get("RGBD_DATA", str(ROOT / "dataset" / "imanlab_rgbd" / "data")))
FX, FY, CX, CY = 616.418, 615.861, 327.156, 235.878
LO, HI = 0.12, 1.0


def load_model(name, dev="cuda"):
    import torch
    k, _, v = name.partition("-")
    if k == "dp2":
        from depth_pro_2 import create_model_and_transforms
        m, tf = create_model_and_transforms(f"depthpro2-{v}", device=dev)

        def f(rgb, fx):
            return m.infer(tf(rgb).to(dev), f_px=fx)["depth"].float().cpu().numpy()
        return f, True
    if k == "dp1":
        from transformers import DepthProForDepthEstimation, DepthProImageProcessor
        p = DepthProImageProcessor.from_pretrained("apple/DepthPro-hf")
        m = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf", dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()

        def f(rgb, fx):
            H, W = rgb.shape[:2]
            with torch.no_grad():
                i = p(images=rgb, return_tensors="pt").to(dev)
                i["pixel_values"] = i["pixel_values"].to(m.dtype)
                o = m(**i)
            foc = fx if fx else float(0.5 * W / np.tan(0.5 * np.deg2rad(float(o.field_of_view.squeeze()))))
            inv = o.predicted_depth.float() * (W / foc)
            inv = torch.nn.functional.interpolate(inv[:, None] if inv.ndim == 3 else inv, (H, W), mode="bilinear")[0, 0]
            return (1.0 / inv.clamp(1e-4, 1e4)).cpu().numpy()
        return f, True
    if k == "da3m":
        from depth_anything_3.api import DepthAnything3
        m = DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE").to(dev).eval()

        def f(rgb, fx):
            H, W = rgb.shape[:2]
            o = m.inference([rgb], process_res=int(v) if v else 504).depth[0]
            foc = fx * o.shape[1] / W                              # README: metric_depth = focal * net_output / 300 (처리한 크기의 초점거리)
            return cv2.resize(np.asarray(o, np.float32) * foc / 300.0, (W, H), interpolation=cv2.INTER_LINEAR)
        return f, False
    if k == "da3n":
        from depth_anything_3.api import DepthAnything3
        m = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE-1.1").to(dev).eval()   # -1.1: 학습 버그를 고쳐 다시 낸 가중치

        def f(rgb, fx):
            H, W = rgb.shape[:2]
            o = m.inference([rgb], process_res=504)
            d = np.asarray(o.depth[0], np.float32)
            if fx:                                                 # 미터 깊이 = 추정 초점거리(fx·fy 평균) × 출력 / 300 → 알려 준 초점거리로 바꿈
                K = np.asarray(o.intrinsics[0], np.float64)
                d = d * (0.5 * (fx * d.shape[1] / W + FY * d.shape[0] / H)) / (0.5 * (K[0, 0] + K[1, 1]))
            return cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR)
        return f, True
    if k == "dav2":
        from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation
        hid = "depth-anything/Depth-Anything-V2-Metric-Indoor-" + {"s": "Small", "b": "Base", "l": "Large"}[v] + "-hf"
        p = AutoImageProcessor.from_pretrained(hid)
        m = DepthAnythingForDepthEstimation.from_pretrained(hid).to(dev).eval()

        def f(rgb, fx):
            H, W = rgb.shape[:2]
            with torch.no_grad():
                d = m(**p(images=rgb, return_tensors="pt").to(dev)).predicted_depth
            return torch.nn.functional.interpolate(d[:, None].float(), (H, W), mode="bilinear")[0, 0].cpu().numpy()
        return f, False
    if k == "moge2":
        from moge.model.v2 import MoGeModel
        m = MoGeModel.from_pretrained(f"Ruicheng/moge-2-vit{v}-normal").to(dev).eval()

        def f(rgb, fx):
            x = torch.tensor(rgb / 255.0, dtype=torch.float32, device=dev).permute(2, 0, 1)
            fov = None if not fx else float(np.rad2deg(2 * np.arctan(rgb.shape[1] / 2 / fx)))
            return m.infer(x, fov_x=fov, apply_mask=False)["depth"].float().cpu().numpy()
        return f, True
    if k == "uni2":
        from unidepth.models import UniDepthV2
        m = UniDepthV2.from_pretrained(f"lpiccinelli/unidepth-v2-vit{v}14").to(dev).eval()
        m.resolution_level = 9

        def f(rgb, fx):
            x = torch.from_numpy(rgb).permute(2, 0, 1)
            K = None if not fx else torch.tensor([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], dtype=torch.float32)
            with torch.no_grad():
                return m.infer(x, K)["depth"].squeeze().float().cpu().numpy()
        return f, True
    raise SystemExit("unknown " + name)


def scenes():
    out = []
    for f in sorted(glob.glob(str(DATA / "*_rdepth.npy"))):
        b = f[: -len("_rdepth.npy")]
        if os.path.exists(b + "_rgb.png") and os.path.exists(b + ".json"):
            out.append(b)
    return out


def gt_items(b):
    d = np.load(b + "_rdepth.npy").astype(np.float32) / 1000.0
    ok = (d > LO) & (d < HI)
    items = []
    for a in json.load(open(b + ".json"))["annotations"]:
        m = np.zeros(d.shape, np.uint8)
        for seg in a.get("segmentation", []):
            p = np.array(seg, np.float32).reshape(-1, 2)
            if len(p) >= 3:
                cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        e = cv2.erode(m, np.ones((5, 5), np.uint8)).astype(bool)
        v = e & ok
        if e.sum() < 200 or v.sum() < 0.5 * e.sum():
            continue
        g = float(np.median(d[v]))
        pp = None
        kx, ky, kv = (a.get("keypoints") or [[0, 0, -1]])[0]
        if kv in (1, 2) and 4 <= kx < 636 and 4 <= ky < 476:
            w = d[int(ky) - 3:int(ky) + 4, int(kx) - 3:int(kx) + 4]
            w = w[(w > LO) & (w < HI)]
            w = w[np.abs(w - g) < 0.06]
            if len(w) >= 8:
                pp = dict(x=int(kx), y=int(ky), z=float(np.median(w)), v=int(kv))
        items.append(dict(mask=v, z=g, pp=pp, cat=a["category_id"], area=int(e.sum())))
    return d, ok, items


def run(name, limit):
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    sc = scenes()[:limit] if limit else scenes()
    f, uses_f = load_model(name)
    modes = [("known", FX)] + ([("est", None)] if uses_f else [])
    res = {"name": name, "n_scenes": len(sc), "modes": {}}
    for mode, fx in modes:
        rows, ts = [], []
        torch.cuda.reset_peak_memory_stats()
        for k, b in enumerate(sc):
            rgb = cv2.cvtColor(cv2.imread(b + "_rgb.png"), cv2.COLOR_BGR2RGB)
            torch.cuda.synchronize()
            t = time.perf_counter()
            p = f(rgb, fx)
            torch.cuda.synchronize()
            if k >= 5:
                ts.append(1000 * (time.perf_counter() - t))
            d, ok, items = gt_items(b)
            p = np.where(np.isfinite(p), p, 1e3)
            s_img = float(np.median(d[ok] / np.maximum(p[ok], 1e-6))) if ok.sum() > 500 else None
            rows.append(dict(scene=os.path.basename(b), s_img=s_img, near_absrel=float(np.mean(np.abs(p[ok] - d[ok]) / d[ok])) if ok.any() else None,
                             berries=[dict(z=i["z"], p=float(np.median(p[i["mask"]])), cat=i["cat"], area=i["area"],
                                           pp=None if i["pp"] is None else dict(z=i["pp"]["z"], p=float(np.median(p[i["pp"]["y"] - 1:i["pp"]["y"] + 2, i["pp"]["x"] - 1:i["pp"]["x"] + 2]))))
                                      for i in items]))
            if k in (0, 40, 80, 120, 160, 200) and mode == "known":
                np.save(OUT / f"map_{name}_{k}.npy", p.astype(np.float16))
        res["modes"][mode] = dict(rows=rows, ms_median=float(np.median(ts)), peak_mb=torch.cuda.max_memory_allocated() / 1e6)
        print(name, mode, round(np.median(ts), 1), "ms", round(torch.cuda.max_memory_allocated() / 1e6), "MB", flush=True)
    (OUT / f"{name}.json").write_text(json.dumps(res), encoding="utf-8")


def metrics(rows, cal_idx):
    def collect(sel, sc=None, per_img=False):
        E, PE, B = [], [], []
        for i in sel:
            r = rows[i]
            s = (r["s_img"] if per_img else 1.0) if sc is None else sc
            if s is None:
                continue
            for b in r["berries"]:
                E.append((b["p"] * s - b["z"], b["z"]))
                if b["pp"]:
                    PE.append((b["pp"]["p"] * s - b["pp"]["z"], b["pp"]["z"]))
        return np.array(E).reshape(-1, 2), np.array(PE).reshape(-1, 2)

    def st(E):
        if len(E) == 0:
            return None
        a = np.abs(E[:, 0])
        return dict(n=len(E), mae_mm=float(1000 * a.mean()), med_mm=float(1000 * np.median(a)), absrel=float((a / E[:, 1]).mean()),
                    bias=float((E[:, 0] / E[:, 1]).mean()), within10mm=float((a <= .01).mean()), within20mm=float((a <= .02).mean()))
    idx = np.arange(len(rows))
    ev = [i for i in idx if i not in cal_idx]
    ratio = [b["z"] / b["p"] for i in cal_idx for b in rows[i]["berries"] if b["p"] > 0]
    sc = float(np.median(ratio))
    out = {"cal_scale": sc}
    for k, (E, PE) in dict(raw=collect(ev), cal=collect(ev, sc), img=collect(ev, per_img=True)).items():
        out[k] = dict(berry=st(E), pp=st(PE))
    ok = tot = 0
    for i in ev:
        bs = rows[i]["berries"]
        for x in range(len(bs)):
            for y in range(x + 1, len(bs)):
                if abs(bs[x]["z"] - bs[y]["z"]) >= 0.01:
                    tot += 1
                    ok += (bs[x]["z"] < bs[y]["z"]) == (bs[x]["p"] < bs[y]["p"])
    out["order"] = dict(n=tot, acc=ok / max(tot, 1))
    return out


def report():
    S = {}
    base = None
    for f in sorted(OUT.glob("*.json")):
        if f.stem in ("summary", "analysis"):
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        n = r["n_scenes"]
        cal = set(np.random.default_rng(0).choice(n, int(0.3 * n), replace=False).tolist())
        S[r["name"]] = {m: dict(ms=v["ms_median"], peak_mb=v["peak_mb"], **metrics(v["rows"], cal)) for m, v in r["modes"].items()}
        if base is None and all("area" in b for q in r["modes"]["known"]["rows"] for b in q["berries"]):
            # 기준선: 신경망 없이 '딸기 크기는 다 비슷하다'만 쓴다 → 거리 = 초점거리 × 크기 / 화면 크기 (크기 하나만 보정 장면에서 정함)
            base = [dict(scene=q["scene"], s_img=None, berries=[dict(b, p=FX * 0.03 / np.sqrt(b["area"]), pp=None if b["pp"] is None else dict(z=b["pp"]["z"], p=FX * 0.03 / np.sqrt(b["area"])))
                                                           for b in q["berries"]]) for q in r["modes"]["known"]["rows"]]
            S["size"] = {"known": dict(ms=0.0, peak_mb=0.0, **metrics(base, cal))}
        for m, v in S[r["name"]].items():
            print(f"{r['name']:8s} {m:5s} {v['ms']:7.1f}ms {v['peak_mb']:6.0f}MB | berry raw {v['raw']['berry']['mae_mm']:6.1f}mm ({100 * v['raw']['berry']['bias']:+.0f}%) cal {v['cal']['berry']['mae_mm']:5.1f} img {v['img']['berry']['mae_mm']:5.1f} | pp cal {v['cal']['pp']['mae_mm']:5.1f} img {v['img']['pp']['mae_mm']:5.1f} | order {v['order']['acc']:.2f} (n={v['order']['n']}) nb={v['raw']['berry']['n']} npp={v['raw']['pp']['n']}")
    if "size" in S:
        print("size baseline", S["size"]["known"]["cal"], S["size"]["known"]["order"])
    (OUT / "summary.json").write_text(json.dumps(S, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("models", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.cmd == "run":
        for m in a.models:
            run(m, a.limit)
    else:
        report()
