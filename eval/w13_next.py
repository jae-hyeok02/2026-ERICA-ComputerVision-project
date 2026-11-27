"""13주차 다음 연구 — 크롭 여백 · 손실 폭 σ 민감도, 한 장의 여러 변형으로 보류 줄이기, mm 단위 오차. 테스트셋·검증셋은 쓰지 않는다.

  python eval/w13_next.py train mt     # E1 여백 변형 학습 (3-fold, 끝난 것은 건너뜀)
  python eval/w13_next.py train sig    # E2 σ 변형 학습
  python eval/w13_next.py tta          # E3 한 장의 여러 변형 (학습 없음)
  python eval/w13_next.py mm           # E4 새 농장 RGB-D 에서 mm 오차 (학습 없음)
  python eval/w13_next.py report       # → results/week13/next.json

결과를 보기 전에 정한 규칙 (2026-11-26)
 E1 여백   딸기 위 여백 MT ∈ {0.5, 1.5}배 (지금 1.0). 옆 0.5w · 아래 0.2h · σ 0.1 · 나머지 학습 설정은 c384s01 과 같다.
           MT 0.5 는 절단점이 크롭 밖으로 나가 '안 보임'으로 적히는 경우가 생기므로 그 수를 함께 센다.
 E2 σ      σ ∈ {0.05, 0.2} (지금 0.1), 여백 1.0.
 E2b σ 키포인트별 (2026-11-27 추가, 결과 보기 전에 정함) — 절단점 K0 는 정밀하게, 꽃받침 K1 은 보조라 느슨해도 된다는 가설.
           (K0, K1) ∈ {(0.05, 0.1), (0.07, 0.1), (0.1, 0.15), (0.07, 0.15)}, 여백 1.0, 나머지는 c384s01 과 같다. 채택 규칙은 위와 같고,
           네 개를 비교하므로 하나가 우연히 구간을 넘을 수 있다 — 그때도 '개선 후보'로만 적고 새 표본 확인 전에는 바꾸지 않는다.
 채택 규칙  c384s01(여백 1.0 · σ 0.1)을 그대로 둔다. 변형이 오차 중앙값에서 c384s01 을 이기고 짝지은 95% 구간이 전부 0 아래일 때만
           '개선 후보'로 적는다. 그때도 최종 후보 재학습은 12/8 일정에 맞춰 팀이 정한다. 아니면 '민감도 확인'으로 보고한다.
           같은 3-fold 로 고르고 보고하므로, 이 실험은 새 최적값을 찾는 것이 아니라 지금 값이 버티는지 보는 것이다.
 E3 여러 변형  c384s01 3-fold 모델. 보기 5개 고정: 원본 · 좌우 뒤집기 · 박스 0.95배 · 박스 1.05배 · 박스를 위로 0.04h 이동.
           보임 점수는 찾은 보기들의 평균, 절단점은 x·y 각각 중앙값. 보류율 규칙은 eval/w13_report.stats 와 같다(안 보임 재현율 95%).
           영상의 다른 시점이 아니라 같은 사진의 변형이라 서로 닮았다 — 효과가 없으면 없다고 보고한다.
 E4 mm     새 농장(imanlab) 완숙 283개, 정답 박스 크롭. mm 오차 = 픽셀 오차 × 딸기 깊이(마스크 안 깊이 카메라 중앙값) ÷ fx 616.4.
           그쪽 '자를 점'(PP)은 우리 K0 와 같은 점이 아니다 → 절대값은 참고, 두 모델의 차이를 본다.
구간은 사진 단위 부트스트랩 2,000번 95% (eval/w13_report.py 와 같은 표본).
"""
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_ablation as W  # noqa: E402
import w13_report as Rp  # noqa: E402

OUT = ROOT / "results" / "week13" / "next.json"
TMP = ROOT / "dataset" / "w13_next_tmp"
VAR = {"mt05": dict(mt=0.5, sigma=0.1, data="mt05"), "mt15": dict(mt=1.5, sigma=0.1, data="mt15"),
       "s005": dict(mt=1.0, sigma=0.05, data="mt10"), "s02": dict(mt=1.0, sigma=0.2, data="mt10"),
       "k005": dict(mt=1.0, sigma=(0.05, 0.1), data="mt10"), "k007": dict(mt=1.0, sigma=(0.07, 0.1), data="mt10"),
       "k1015": dict(mt=1.0, sigma=(0.1, 0.15), data="mt10"), "k007k1015": dict(mt=1.0, sigma=(0.07, 0.15), data="mt10")}
GROUP = {"mt": ["mt05", "mt15"], "sig": ["s005", "s02"], "sigk": ["k005", "k007", "k1015", "k007k1015"]}
BASE_E = W.EXP["c384s01"]


def use(cfg):
    W.MT = cfg["mt"]
    W.DATA = TMP / cfg["data"]


def k0_outside(rows, mt):
    """줄기 보이는 딸기 중 정답 박스 크롭(위 여백 mt) 밖에 절단점이 있는 수."""
    old = W.MT
    W.MT = mt
    n = out = 0
    for r in rows:
        if int(r["k0_v"]) != 2:
            continue
        mx, my, s = W.geom(W.box_of(r))
        n += 1
        out += not (mx - s / 2 <= float(r["k0_x"]) < mx + s / 2 and my - s / 2 <= float(r["k0_y"]) < my + s / 2)
    W.MT = old
    return out, n


def run_variant(name, k, rows, fo, norms):
    from ultralytics import YOLO
    import torch
    cfg = VAR[name]
    use(cfg)
    rd = W.RUNS / f"{name}_f{k}"
    if (rd / "done.json").exists():
        return False
    d = W.build_crop(rows, fo, 384, "resize")
    sg = cfg["sigma"]
    if isinstance(sg, tuple):                                  # 키포인트별 σ (K0, K1)
        y = d / f"f{k}_sig{sg[0]}_{sg[1]}.yaml"
        W.yaml_write(y, d, d / f"f{k}_train.txt", d / f"f{k}_val.txt")
        y.write_text(y.read_text(encoding="utf-8") + f"kpt_oks_sigmas: [{sg[0]}, {sg[1]}]\n", encoding="utf-8")
    else:
        y = d / f"f{k}_sig{sg}.yaml"
        W.yaml_write(y, d, d / f"f{k}_train.txt", d / f"f{k}_val.txt", sg)
    idx = [i for i, r in enumerate(rows) if fo[r["image_path"]] == k]
    base = json.loads((W.RUNS / f"p24e100_f{k}" / "done.json").read_text())["preds"]
    det_boxes = {int(i): tuple(v["box"]) for i, v in base.items()}
    if rd.exists():
        shutil.rmtree(rd)
    e = dict(BASE_E)
    t0 = time.time()
    YOLO(str(ROOT / "yolo11s-pose.pt")).train(data=str(y), epochs=e["epochs"], patience=e["epochs"], imgsz=e["imgsz"], batch=e["batch"], pose=e["pose"],
                                              project=str(W.RUNS), name=f"{name}_f{k}", **e["aug"], **W.BASE)
    mins = (time.time() - t0) / 60
    torch.cuda.empty_cache()
    m = YOLO(str(rd / "weights" / "last.pt"))
    t1 = time.time()
    preds = W.predict_fold(m, e, rows, idx, det_boxes)
    q = W.quick(rows, norms, preds, idx)
    (rd / "done.json").write_text(json.dumps(dict(name=name, fold=k, minutes=mins, predict_s=time.time() - t1, n=len(idx), quick=q, curve=[], cfg=cfg,
                                                  preds={str(i): v for i, v in preds.items()})), encoding="utf-8")
    (rd / "weights" / "best.pt").unlink(missing_ok=True)
    print(f"[{time.strftime('%H:%M')}] {name} f{k} {mins:.1f}min {q}", flush=True)
    return True


def train(group):
    rows = W.rows_train()
    fo = W.folds(rows)
    norms = [float(np.sqrt(float(r["mask_area"]))) for r in rows]
    for name in GROUP[group]:
        for k in range(W.K):
            run_variant(name, k, rows, fo, norms)
    for name in GROUP[group]:                                  # 다 쓴 학습 조각은 지운다 (다시 만들 수 있음)
        dd = TMP / VAR[name]["data"]
        users = [n for n, c in VAR.items() if c["data"] == VAR[name]["data"]]
        if dd.exists() and all((W.RUNS / f"{n}_f{k}" / "done.json").exists() for n in users for k in range(W.K)):
            shutil.rmtree(dd)
    print("DONE", group, flush=True)


# ------------------------------------------------------------------ E3
def crop_views(img, box):
    x1, y1, x2, y2 = box
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    sc = lambda f: (cx - f * w / 2, cy - f * h / 2, cx + f * w / 2, cy + f * h / 2)  # noqa: E731
    return [("orig", box, False), ("flip", box, True), ("s095", sc(0.95), False), ("s105", sc(1.05), False), ("up", (x1, y1 - 0.04 * h, x2, y2 - 0.04 * h), False)]


def view_pred(model, img, box, flip):
    sz = BASE_E["size"]
    cr, (x0, y0, s) = W.crop_img(img, box, sz, BASE_E["mode"])
    tb = [(box[0] - x0) * sz / s, (box[1] - y0) * sz / s, (box[2] - x0) * sz / s, (box[3] - y0) * sz / s]
    if flip:
        cr = np.ascontiguousarray(cr[:, ::-1])
        tb = [sz - tb[2], tb[1], sz - tb[0], tb[3]]
    r = model.predict(cr, imgsz=BASE_E["imgsz"], conf=0.1, verbose=False)[0]
    if r.boxes is None or not len(r.boxes):
        return None
    j = int(np.argmax([W.iou(q, tb) for q in r.boxes.xyxy.cpu().numpy()]))
    kx, kc = r.keypoints.xy.cpu().numpy()[j].copy(), r.keypoints.conf.cpu().numpy()[j]
    if flip:
        kx[:, 0] = sz - kx[:, 0]
    return [[float(x0 + q[0] * s / sz), float(y0 + q[1] * s / sz)] for q in kx], [float(c) for c in kc]


def tta():
    from ultralytics import YOLO
    rows = W.rows_train()
    fo = W.folds(rows)
    single, multi = {}, {}
    for k in range(W.K):
        m = YOLO(str(W.RUNS / f"c384s01_f{k}" / "weights" / "last.pt"))
        base = json.loads((W.RUNS / f"p24e100_f{k}" / "done.json").read_text())["preds"]
        det = {int(i): tuple(v["box"]) for i, v in base.items()}
        cache = {}
        for i, r in enumerate(rows):
            if fo[r["image_path"]] != k or i not in det:
                continue
            ip = r["image_path"]
            if ip not in cache:
                cache.clear()
                cache[ip] = cv2.imread(str(ROOT / ip))
            img = cache[ip]
            vs = [(nm, view_pred(m, img, b, fl)) for nm, b, fl in crop_views(img, det[i])]
            got = [p for _, p in vs if p is not None]
            if vs[0][1] is not None:
                single[i] = dict(k0=vs[0][1][0][0], c0=vs[0][1][1][0], k1=vs[0][1][0][1], c1=vs[0][1][1][1])
            if got:
                k0 = np.median([g[0][0] for g in got], axis=0).tolist()
                k1 = np.median([g[0][1] for g in got], axis=0).tolist()
                multi[i] = dict(k0=k0, k1=k1, c0=float(np.mean([g[1][0] for g in got])), c1=float(np.mean([g[1][1] for g in got])), n_views=len(got))
        print("fold", k, "done", flush=True)
    (W.RUNS / "w13_next_tta.json").write_text(json.dumps(dict(single=single, multi=multi)), encoding="utf-8")


# ------------------------------------------------------------------ E4
def mm():
    from ultralytics import YOLO
    import w13_depth_compare as DC
    import w13_external_c as X
    its = X.items()
    z = []
    for it in its:
        d = np.load(it["scene"] + "_rdepth.npy").astype(np.float32) / 1000
        a = None
        for an in json.load(open(it["scene"] + ".json"))["annotations"]:
            if tuple(float(v) for v in an["bbox"]) == it["box"]:
                a = an
                break
        m = np.zeros(d.shape, np.uint8)
        for sgm in a.get("segmentation", []):
            p = np.array(sgm, np.float32).reshape(-1, 2)
            if len(p) >= 3:
                cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        v = d[(m > 0) & (d > DC.LO) & (d < DC.HI)]
        z.append(float(np.median(v)) if len(v) >= 50 else np.nan)
    models = {"k0crop_v1": ROOT / "runs" / "pose" / "k0crop_v1" / "weights" / "best.pt", "candidate": ROOT / "runs" / "w13_final" / "c384s01_full" / "weights" / "last.pt"}
    R = dict(n=len(its), z=z, scenes=[it["scene"].split("\\")[-1].split("/")[-1] for it in its], models={})
    for nm, p in models.items():
        mdl = YOLO(str(p))
        px, nrm = [], []
        for it in its:
            q = X.predict(mdl, BASE_E, it)
            px.append(float(np.hypot(*(np.asarray(q[0]) - it["pp"]))) if q is not None else np.inf)
            nrm.append(it["norm"])
        R["models"][nm] = dict(px=px, norm=nrm)
    (W.RUNS / "w13_next_mm.json").write_text(json.dumps(R), encoding="utf-8")
    print("mm done", flush=True)


# ------------------------------------------------------------------ report
def report():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = W.rows_train()
    V = np.array([int(r["k0_v"]) for r in rows])
    K1 = np.array([int(r["k1_v"]) for r in rows])
    ims = [r["image_path"] for r in rows]
    uniq = sorted(set(ims))
    by = {u: np.array([i for i, x in enumerate(ims) if x == u]) for u in uniq}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([by[uniq[j]] for j in rng.integers(len(uniq), size=len(uniq))]) for _ in range(2000)]
    allx = np.arange(len(rows))
    keys = ["median", "pck10", "auc", "hold95"]

    def pair(da, db):
        Ba, Bb = [Rp.stats(da, V, K1, b) for b in boots], [Rp.stats(db, V, K1, b) for b in boots]
        sa, sb = Rp.stats(da, V, K1, allx), Rp.stats(db, V, K1, allx)
        return {k: dict(diff=sa[k] - sb[k], ci=[float(np.percentile([x[k] - y[k] for x, y in zip(Ba, Bb)], q)) for q in (2.5, 97.5)]) for k in keys}

    R = {}
    base = Rp.load("c384s01", rows)
    R["c384s01"] = {k: Rp.stats(base, V, K1, allx)[k] for k in keys}
    R["k0_outside_crop"] = {f"mt{mt}": dict(zip(("outside", "visible"), k0_outside(rows, mt))) for mt in (0.5, 1.0, 1.5)}
    R["variants"] = {}
    for name, cfg in VAR.items():
        d = Rp.load(name, rows)
        if d is None:
            continue
        R["variants"][name] = dict(cfg=cfg, **{k: Rp.stats(d, V, K1, allx)[k] for k in keys}, vs_c384s01=pair(d, base))
    f = W.RUNS / "w13_next_tta.json"
    if f.exists():
        T = json.loads(f.read_text(encoding="utf-8"))
        S = Rp.load("c384s01", rows)

        def arr(p):
            n = len(rows)
            e0, e1, c0 = np.full(n, np.inf), np.full(n, np.inf), np.zeros(n)
            for i, v in p.items():
                i, r = int(i), rows[int(i)]
                s = float(np.sqrt(float(r["mask_area"])))
                c0[i] = v["c0"]
                if int(r["k0_v"]) > 0:
                    e0[i] = np.hypot(v["k0"][0] - float(r["k0_x"]), v["k0"][1] - float(r["k0_y"])) / s
                if int(r["k1_v"]) > 0:
                    e1[i] = np.hypot(v["k1"][0] - float(r["k1_x"]), v["k1"][1] - float(r["k1_y"])) / s
            det = np.zeros(n, bool)
            det[[int(i) for i in p]] = True
            return dict(e0=e0, e1=e1, c0=c0, det=det)
        one, many = arr(T["single"]), arr(T["multi"])
        same = bool(np.allclose(np.where(np.isfinite(one["e0"]), one["e0"], -1), np.where(np.isfinite(S["e0"]), S["e0"], -1), atol=1e-3))
        R["tta"] = dict(single_reproduces_saved=same, single={k: Rp.stats(one, V, K1, allx)[k] for k in keys},
                        multi={k: Rp.stats(many, V, K1, allx)[k] for k in keys}, multi_vs_single=pair(many, one))
    f = W.RUNS / "w13_next_mm.json"
    if f.exists():
        M = json.loads(f.read_text(encoding="utf-8"))
        z = np.array(M["z"], float)
        sc = np.array(M["scenes"])
        groups = {u: np.where(sc == u)[0] for u in sorted(set(sc))}
        rg = np.random.default_rng(0)
        bt = [np.concatenate([groups[u] for u in rg.choice(list(groups), len(groups))]) for _ in range(2000)]
        out = dict(n=M["n"], n_depth=int(np.isfinite(z).sum()), depth_median_m=float(np.nanmedian(z)), models={})
        mmv = {}
        for nm, v in M["models"].items():
            px = np.array(v["px"], float)
            e_mm = px * z * 1000 / 616.418
            ok = np.isfinite(z)
            mmv[nm] = np.where(ok, e_mm, np.nan)
            g = mmv[nm][ok]
            out["models"][nm] = dict(median_mm=float(np.median(g)), le5mm=float((g <= 5).mean()), le10mm=float((g <= 10).mean()),
                                     median_px=float(np.median(px)), median_norm=float(np.median(px / np.array(v["norm"]))))
        if len(mmv) == 2:
            a, b = mmv["candidate"], mmv["k0crop_v1"]
            d = [float(np.nanmedian(a[q]) - np.nanmedian(b[q])) for q in bt]
            out["diff_median_mm"] = dict(diff=float(np.nanmedian(a) - np.nanmedian(b)), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
        R["mm"] = out
    OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(R, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"train": lambda: train(a[1]), "tta": tta, "mm": mm, "report": report}[a[0]]()
