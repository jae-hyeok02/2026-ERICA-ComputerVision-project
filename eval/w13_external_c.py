"""13주차 새 사진 평가 — 재실험 모델(3-fold)을 다른 농장·다른 카메라 사진에 그대로 돌려 본다. 학습·임계값 조정 없음.

  python eval/w13_external_c.py      # → results/week13/external_c.json

사진: imanlab strawberry-pp-w-r (영국 Lincoln 고설 재배, RealSense D435i 640×480, CC-BY-NC-SA), 장면마다 1장 (eval/w13_depth_compare.py 와 같은 사진)
정답: 완숙(category 0) 딸기의 picking point(PP, 줄기 위 자를 점)와 top(꽃받침 쪽 끝), 둘 다 visibility 2 인 것만
      PP–top 거리는 딸기 크기의 0.44배(중앙값)로, 우리 K0–K1(0.51배)과 정의가 비슷하지만 같지는 않다 → 절대값보다 방법 간 차이를 본다
박스: 크롭 방법은 정답 박스로 자른다. 전체 사진·타일 모델은 스스로 딸기를 찾아 정답 박스와 IoU 0.5 이상으로 짝짓는다 →
      찾지 못하면 틀린 것으로 센다. 그래서 '찾은 비율'을 함께 적고, 전체 사진·타일과 크롭의 비교는 모든 방법이 찾은 딸기만으로 따로 낸다
오차: 거리 ÷ √(정답 마스크 면적). 딸기마다 3개 fold 모델 오차의 중앙값을 쓰고, 사진 단위 부트스트랩 95% 구간.
"""
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_ablation as W  # noqa: E402
import w13_depth_compare as DC  # noqa: E402

ARMS = ["p24e100", "full_cr", "c384", "c384half", "c384s01", "n576", "c576", "tile512", "tile768"]


def items():
    out = []
    for b in DC.scenes():
        for a in json.load(open(b + ".json"))["annotations"]:
            kp = a.get("keypoints")
            if a.get("category_id") != 0 or not kp or kp[0][2] != 2 or kp[1][2] != 2:
                continue
            m = np.zeros((480, 640), np.uint8)
            for s in a.get("segmentation", []):
                p = np.array(s, np.float32).reshape(-1, 2)
                if len(p) >= 3:
                    cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
            if m.sum() < 300:
                continue
            out.append(dict(scene=b, box=tuple(float(v) for v in a["bbox"]), pp=kp[0][:2], top=kp[1][:2], norm=float(np.sqrt(m.sum()))))
    return out


def predict(model, e, it):
    img = cv2.imread(it["scene"] + "_rgb.png")
    box = it["box"]
    if e["kind"] in ("full", "tile"):
        b, s, kx, kc = (W.dets_full if e["kind"] == "full" else W.dets_tile)(model, img, e["imgsz"])
        best, j = 0.5, None
        for q in range(len(b)):
            v = W.iou(b[q], box)
            if v >= best:
                best, j = v, q
        return None if j is None else (kx[j][0], kx[j][1])
    cr, (x0, y0, s) = W.crop_img(img, box, e["size"], e["mode"])
    sz = e["size"]
    r = model.predict(cr, imgsz=e["imgsz"], conf=0.1, verbose=False)[0]
    if r.boxes is None or not len(r.boxes):
        return None
    tb = [(box[0] - x0) * sz / s, (box[1] - y0) * sz / s, (box[2] - x0) * sz / s, (box[3] - y0) * sz / s]
    bx = r.boxes.xyxy.cpu().numpy()
    j = int(np.argmax([W.iou(q, tb) for q in bx]))
    kx = r.keypoints.xy.cpu().numpy()[j]
    return tuple(np.array([x0 + q[0] * s / sz, y0 + q[1] * s / sz]) for q in kx)


def main():
    from ultralytics import YOLO
    sys.stdout.reconfigure(encoding="utf-8")
    its = items()
    scenes = sorted({i["scene"] for i in its})
    by = {s: [k for k, i in enumerate(its) if i["scene"] == s] for s in scenes}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([by[scenes[j]] for j in rng.integers(len(scenes), size=len(scenes))]) for _ in range(2000)]
    E = {}
    for arm in ARMS:
        runs = [W.RUNS / f"{arm}_f{k}" / "weights" / "last.pt" for k in range(W.K)]
        if not all(p.exists() for p in runs):
            continue
        e0 = np.full((W.K, len(its)), np.inf)
        e1 = np.full((W.K, len(its)), np.inf)
        for k, w in enumerate(runs):
            m = YOLO(str(w))
            for q, it in enumerate(its):
                p = predict(m, W.EXP[arm], it)
                if p is not None:
                    e0[k, q] = np.hypot(*(np.asarray(p[0]) - it["pp"])) / it["norm"]
                    e1[k, q] = np.hypot(*(np.asarray(p[1]) - it["top"])) / it["norm"]
        E[arm] = (np.median(e0, 0), np.median(e1, 0))
        print(arm, "done", flush=True)

    def s(e, idx):
        x = e[idx]
        return dict(median=float(np.median(x)), pck10=float((x <= 0.1).mean()), pck20=float((x <= 0.2).mean()))
    common = np.all([np.isfinite(a) for a, _ in E.values()], 0)
    ci = np.where(common)[0]
    boots_c = [np.concatenate([[k for k in by[scenes[j]] if common[k]] for j in rng.integers(len(scenes), size=len(scenes))]).astype(int) for _ in range(2000)]
    R = {}
    for arm, (a, b) in E.items():
        R[arm] = dict(pp=s(a, np.arange(len(its))), top=s(b, np.arange(len(its))), found=float(np.isfinite(a).mean()),
                      pp_common=s(a, ci), ci_common={k: [float(np.percentile([s(a, x)[k] for x in boots_c], q)) for q in (2.5, 97.5)] for k in ("median", "pck10")},
                      ci={k: [float(np.percentile([s(a, x)[k] for x in boots], q)) for q in (2.5, 97.5)] for k in ("median", "pck10")})
    P = {}
    for x, y in [("c384s01", "c384"), ("c384", "full_cr"), ("c384", "p24e100"), ("c384half", "c384"), ("n576", "c384"), ("c576", "c384")]:
        if x in E and y in E:
            d = [s(E[x][0], q)["median"] - s(E[y][0], q)["median"] for q in boots]
            P[f"{x}-{y}"] = dict(diff=R[x]["pp"]["median"] - R[y]["pp"]["median"], lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
    for x, y in [("c384", "p24e100"), ("c384", "full_cr"), ("c384", "tile512"), ("c384", "tile768"), ("c384s01", "c384")]:
        if x in E and y in E:
            d = [s(E[x][0], q)["median"] - s(E[y][0], q)["median"] for q in boots_c]
            P[f"{x}-{y} (모두 찾은 딸기)"] = dict(diff=R[x]["pp_common"]["median"] - R[y]["pp_common"]["median"], lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
    (W.ROOT / "results" / "week13").mkdir(parents=True, exist_ok=True)
    (W.ROOT / "results" / "week13" / "external_c.json").write_text(json.dumps(dict(n=len(its), n_scenes=len(scenes), n_common=int(common.sum()), runs=R, pairs=P), ensure_ascii=False, indent=1), encoding="utf-8")
    print("n", len(its), "scenes", len(scenes), "모두 찾은 딸기", int(common.sum()))
    for arm, r in R.items():
        print(f"{arm:9s} 찾음 {100 * r['found']:.1f}% | 모두 찾은 딸기 {r['pp_common']['median']:.3f} PCK@.1 {100 * r['pp_common']['pck10']:.1f}% | 전체 PP 오차 {r['pp']['median']:.3f} [{r['ci']['median'][0]:.3f},{r['ci']['median'][1]:.3f}]  PCK@.1 {100 * r['pp']['pck10']:.1f}%  @.2 {100 * r['pp']['pck20']:.1f}%  | top {r['top']['median']:.3f}")
    for k, v in P.items():
        print(k, f"{v['diff']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}]")


if __name__ == "__main__":
    main()
