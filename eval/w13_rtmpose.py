"""13주차 — 크롭 전용 포즈 모델 RTMPose-s 를 같은 크롭으로 비교 (조사 문서 docs/week13_methods_survey.md 의 5순위, '머리 방식').

  C:/dev/rtm311/Scripts/python.exe eval/w13_rtmpose.py smoke    # 1 epoch · 한 겹 · 사진 10장 (배관 확인, 결과 버림)
  C:/dev/rtm311/Scripts/python.exe eval/w13_rtmpose.py train    # 3-fold → runs/w13_abl/rtms_f*/done.json (끝난 겹은 건너뜀)
  .venv/Scripts/python.exe eval/w13_rtmpose.py report          # → results/week13/rtmpose.json (본 환경)

환경: C:/dev/rtm311 (Python 3.11 · torch 2.1.2 cu121 · mmcv 2.1.0 · mmdet 3.3.0 · mmpose 1.3.2). 본 .venv 와 따로 둔다
(윈도용 mmcv 휠이 Python 3.11 · torch 2.1 까지만 있다).

결과를 보기 전에 정한 규칙 (2026-11-27)
 데이터  c384s01 과 같은 크롭. W.build_crop 과 같은 난수 순서로 같은 384×384 크롭을 만든다(학습 = 원래 박스 + 흔든 박스 2개).
         검증은 c384s01 처럼 검출 박스(p24e100)로 자른 크롭. 한 크롭 = 한 표본 = 크롭을 만든 딸기 하나이고, 모델 입력은 크롭 전체라
         YOLO 와 같은 화면을 본다. K0·K1 은 보임(v>0)이고 크롭 안일 때만 학습한다(아니면 가중치 0).
 모델    RTMPose-s (CSPNeXt-s + RTMCC 머리, SimCC). 입력 384×384, SimCC 나눔 2.0, 라벨 σ (7.34, 7.34)(mmpose 384 설정값), BN.
         사전학습 = 공식 rtmpose-s aic-coco 가중치. 키포인트 수(17→2)·입력 크기 때문에 모양이 다른 머리 층은 새로 시작한다.
 학습    AdamW lr 4e-3×64/1024 = 2.5e-4 · weight decay 0 · 300 iter 선형 워밍업 뒤 코사인(끝 0.05배) · 배치 64 · 100 epoch(YOLO 크롭과 같음)
         · EMA(momentum 0.0002, 공식과 같음) · 마지막 EMA 가중치. 증강은 YOLO 크롭과 맞춘다: 좌우 뒤집기 0.5 · 크기 0.8~1.2 · 이동 ±5% · 밝기 ±40%.
 예측    좌우 뒤집기 평균(공식 test_cfg). 점수 = SimCC 최대값(공식 디코더).
 판정    c384s01 과 같은 표본, 사진 단위 부트스트랩 2,000번 95% (eval/w13_report.py). 오차 중앙값 차이 구간이 전부 0 아래면 '개선 후보',
         0 을 포함하면 '차이 없음', 전부 0 위면 'YOLO 가 낫다'. RTMPose 는 '안 보임'을 따로 배우지 않으므로(안 보이는 점은 손실에서 뺀다)
         보류율(hold95)·AUC 는 참고로만 적는다.

결과를 본 뒤 바꾼 것 (2026-11-27 18시, 사후 — 참고값으로만 쓴다)
 미리 정한 설정(rtms)은 오차 중앙값 0.194 로 크게 나빴고, 진단해 보니 가로 좌표를 못 배웠다(학습 크롭에서도 예측 x 와 정답 x 상관 0.02,
 세로 0.91). 증강 함수는 그림·라벨이 맞게 움직이고(점 200개 시험 어긋남 0), 증강 없이 64장 과적합하면 x·y 상관 1.00 이다.
 600 iter 나눠 보기: 미리 정한 설정 x 상관 −0.55, 좌우 뒤집기만 끄면 +0.41, 뒤집기 두고 lr 1e-3 이면 +0.23(흔들림) → 좌우 뒤집기가 원인.
 그래서 '--noflip' 으로 학습 때 좌우 뒤집기와 예측 때 뒤집기 평균만 빼고 나머지는 같게 다시 돌린다 → runs/w13_abl/rtms_nf_f*.
 rtms(미리 정한 설정) 결과는 지우지 않고 함께 보고한다.
"""
import json
import sys
import threading
import time
from pathlib import Path
from queue import Queue

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_ablation as W  # noqa: E402

FLIP = "--noflip" not in sys.argv                     # 사후 설정: --noflip 이면 좌우 뒤집기 증강·예측 평균을 뺀다
NAME = "rtms" if FLIP else "rtms_nf"
SZ = 384
OUT = ROOT / "results" / "week13" / "rtmpose.json"
CKPT = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-s_simcc-aic-coco_pt-aic-coco_420e-256x192-fcb2599b_20230126.pth"
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
CODEC = dict(type="SimCCLabel", input_size=(SZ, SZ), sigma=(7.34, 7.34), simcc_split_ratio=2.0, normalize=False, use_dark=False)


def build_model():
    from mmdet.utils import register_all_modules as reg_det
    from mmpose.registry import MODELS
    from mmpose.utils import register_all_modules
    register_all_modules()
    reg_det(init_default_scope=False)
    cfg = dict(
        type="TopdownPoseEstimator",
        backbone=dict(_scope_="mmdet", type="CSPNeXt", arch="P5", expand_ratio=0.5, deepen_factor=0.33, widen_factor=0.5, out_indices=(4,),
                      channel_attention=True, norm_cfg=dict(type="BN"), act_cfg=dict(type="SiLU")),
        head=dict(type="RTMCCHead", in_channels=512, out_channels=2, input_size=(SZ, SZ), in_featuremap_size=(SZ // 32, SZ // 32),
                  simcc_split_ratio=2.0, final_layer_kernel_size=7,
                  gau_cfg=dict(hidden_dims=256, s=128, expansion_factor=2, dropout_rate=0.0, drop_path=0.0, act_fn="SiLU", use_rel_bias=False, pos_enc=False),
                  loss=dict(type="KLDiscretLoss", use_target_weight=True, beta=10.0, label_softmax=True), decoder=CODEC),
        test_cfg=dict(flip_test=True))
    return MODELS.build(cfg)


# ------------------------------------------------------------------ 데이터 (W.build_crop 과 같은 크롭)
def train_crops(rows):
    """W.build_crop 과 같은 순서·난수로 (행 번호, j, 크롭, x0, y0, s) 를 만든다. 크롭 파일은 쓰지 않는다(디스크)."""
    rng = np.random.default_rng(0)
    out, cache = [], {}
    for i, r in enumerate(rows):
        ip = r["image_path"]
        if ip not in cache:
            cache.clear()
            cache[ip] = cv2.imread(str(ROOT / ip))
        img = cache[ip]
        b = W.box_of(r)
        w, h = b[2] - b[0], b[3] - b[1]
        js = [np.array(b) + rng.uniform(-0.08, 0.08, 4) * np.array([w, h, w, h]) for _ in range(2)]
        for j, bb in enumerate([b] + js):
            cr, (x0, y0, s) = W.crop_img(img, bb, SZ, "resize")
            out.append((i, j, cr, x0, y0, s))
    return out


def kp_of(r, x0, y0, s):
    k, v = np.zeros((2, 2), np.float32), np.zeros(2, np.float32)
    for q, (x, y, vv) in enumerate(((r["k0_x"], r["k0_y"], r["k0_v"]), (r["k1_x"], r["k1_y"], r["k1_v"]))):
        if int(vv) > 0:
            px, py = (float(x) - x0) * SZ / s, (float(y) - y0) * SZ / s
            k[q] = (px, py)
            v[q] = 1.0 if (0 <= px < SZ and 0 <= py < SZ) else 0.0
    return k, v


def augment(img, k, v, rng):
    img, k, v = img.copy(), k.copy(), v.copy()
    if FLIP and rng.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1])
        k[:, 0] = (SZ - 1) - k[:, 0]                                  # 화소 번호 기준(크롭 좌표가 화소 중심 기준이다)
    sc = rng.uniform(0.8, 1.2)
    tx, ty = rng.uniform(-0.05, 0.05, 2) * SZ
    c = SZ / 2
    M = np.array([[sc, 0, (1 - sc) * c + tx], [0, sc, (1 - sc) * c + ty]], np.float32)
    img = cv2.warpAffine(img, M, (SZ, SZ), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    k = k @ M[:, :2].T + M[:, 2]
    v = v * ((k[:, 0] >= 0) & (k[:, 0] < SZ) & (k[:, 1] >= 0) & (k[:, 1] < SZ))
    g = rng.uniform(0.6, 1.4)                                          # YOLO hsv_v 0.4 와 같은 밝기 배율
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[..., 2] = np.clip(hsv[..., 2].astype(np.float32) * g, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), k, v


def to_tensor(imgs):
    import torch
    x = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs]).astype(np.float32)
    x = (x - MEAN) / STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


# ------------------------------------------------------------------ 학습·예측
def train_fold(k, rows, fo, crops, epochs, bs=64, limit_iters=None):
    import torch
    from mmdet.models.layers import ExpMomentumEMA
    from mmengine.runner import load_checkpoint
    from mmpose.codecs import SimCCLabel
    torch.manual_seed(0)
    codec = SimCCLabel(**{a: b for a, b in CODEC.items() if a != "type"})
    model = build_model()
    load_checkpoint(model, CKPT, map_location="cpu", strict=False)
    model = model.cuda()
    ema = ExpMomentumEMA(model, momentum=0.0002, update_buffers=True)
    tr = [c for c in crops if fo[rows[c[0]]["image_path"]] != k]
    meta = []
    for (i, j, cr, x0, y0, s) in tr:
        kk, vv = kp_of(rows[i], x0, y0, s)
        meta.append((cr, kk, vv))
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or n.endswith(".bias") else decay).append(p)
    lr = 4e-3 * bs / 1024
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.0), dict(params=no_decay, weight_decay=0.0)], lr=lr)
    ipe = int(np.ceil(len(meta) / bs))
    total = epochs * ipe if limit_iters is None else min(limit_iters, epochs * ipe)
    warm = min(300, total // 10 + 1)

    def lr_at(it):
        if it < warm:
            return lr * (1e-5 + (1 - 1e-5) * it / warm)
        t = (it - warm) / max(total - warm, 1)
        return lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * t)))

    rng = np.random.default_rng(0)
    q = Queue(maxsize=4)

    def producer():
        it = 0
        prng = np.random.default_rng(1)
        while it < total:
            perm = prng.permutation(len(meta))
            for a in range(0, len(perm), bs):
                if it >= total:
                    break
                ims, gx, gy, gw = [], [], [], []
                for idx in perm[a:a + bs]:
                    im, kk, vv = augment(*meta[idx], prng)
                    enc = codec.encode(kk[None], vv[None])
                    ims.append(im)
                    gx.append(enc["keypoint_x_labels"][0])
                    gy.append(enc["keypoint_y_labels"][0])
                    gw.append(enc["keypoint_weights"][0])
                q.put((to_tensor(ims), np.stack(gx), np.stack(gy), np.stack(gw)))
                it += 1
        q.put(None)
    threading.Thread(target=producer, daemon=True).start()
    model.train()
    t0, it = time.time(), 0
    while True:
        item = q.get()
        if item is None:
            break
        x, gx, gy, gw = item
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        x = x.cuda(non_blocking=True)
        px, py = model.head.forward(model.extract_feat(x))
        loss = model.head.loss_module((px, py), (torch.from_numpy(gx).cuda(), torch.from_numpy(gy).cuda()), torch.from_numpy(gw).cuda())
        opt.zero_grad()
        loss.backward()
        opt.step()
        ema.update_parameters(model)
        it += 1
        if it % ipe == 0 or it == total:
            ep = it // ipe
            if ep % 10 == 0 or it == total:
                print(f"[rtms f{k}] epoch {ep} it {it}/{total} loss {float(loss):.4f} {time.time() - t0:.0f}s", flush=True)
    _ = rng
    return ema.module.eval(), (time.time() - t0) / 60


def infer(model, crops):
    import torch
    from mmpose.codecs.utils import get_simcc_maximum
    out = []
    with torch.no_grad():
        for a in range(0, len(crops), 64):
            x = to_tensor(crops[a:a + 64]).cuda()
            px, py = model.head.forward(model.extract_feat(x))
            if FLIP:
                fx, fy = model.head.forward(model.extract_feat(x.flip(3)))
                px = 0.5 * (px + fx.flip(-1))                  # 뒤집은 x 축 SimCC 를 되돌려 평균 (K0·K1 은 좌우 짝이 없다)
                py = 0.5 * (py + fy)
            locs, vals = get_simcc_maximum(px.cpu().numpy(), py.cpu().numpy())
            for l, v in zip(locs / 2.0, vals):
                out.append((l, v))
    return out


def run_fold(k, rows, fo, norms, crops, epochs=100, name=NAME, limit=None, limit_iters=None, bs=64):
    import torch
    rd = W.RUNS / f"{name}_f{k}"
    if (rd / "done.json").exists():
        return
    rd.mkdir(parents=True, exist_ok=True)
    model, mins = train_fold(k, rows, fo, crops, epochs, bs=bs, limit_iters=limit_iters)
    torch.save(model.state_dict(), rd / "last_ema.pt")
    idx = [i for i, r in enumerate(rows) if fo[r["image_path"]] == k]
    if limit:
        keep = sorted({rows[i]["image_path"] for i in idx})[:limit]
        idx = [i for i in idx if rows[i]["image_path"] in keep]
    base = json.loads((W.RUNS / f"p24e100_f{k}" / "done.json").read_text())["preds"]
    det = {int(i): tuple(v["box"]) for i, v in base.items()}
    ii, cr, geo, cache = [], [], [], {}
    for i in idx:
        if i not in det:
            continue
        ip = rows[i]["image_path"]
        if ip not in cache:
            cache.clear()
            cache[ip] = cv2.imread(str(ROOT / ip))
        c, (x0, y0, s) = W.crop_img(cache[ip], det[i], SZ, "resize")
        ii.append(i)
        cr.append(c)
        geo.append((x0, y0, s))
    t1 = time.time()
    res = infer(model, cr)
    preds = {}
    for i, (x0, y0, s), (l, v) in zip(ii, geo, res):
        o = lambda q: [float(x0 + q[0] * s / SZ), float(y0 + q[1] * s / SZ)]  # noqa: E731
        preds[i] = dict(box=list(det[i]), k0=o(l[0]), c0=float(v[0]), k1=o(l[1]), c1=float(v[1]))
    q = W.quick(rows, norms, preds, idx)
    (rd / "done.json").write_text(json.dumps(dict(name=name, fold=k, minutes=mins, predict_s=time.time() - t1, n=len(idx), quick=q, epochs=epochs,
                                                  preds={str(i): v for i, v in preds.items()})), encoding="utf-8")
    print(f"[{time.strftime('%H:%M')}] {name} f{k} {mins:.1f}min {q}", flush=True)


def report():
    import w13_report as Rp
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
    b = Rp.load("c384s01", rows)
    R = dict(models={}, note="rtms = 미리 정한 설정, rtms_nf = 결과를 본 뒤 좌우 뒤집기만 뺀 설정(사후, 참고값)")
    if b is not None:
        R["models"]["c384s01"] = {k: Rp.stats(b, V, K1, allx)[k] for k in keys}
    for n in ("rtms", "rtms_nf"):
        a = Rp.load(n, rows)
        if a is None or b is None:
            continue
        R["models"][n] = {k: Rp.stats(a, V, K1, allx)[k] for k in keys}
        Ba, Bb = [Rp.stats(a, V, K1, q) for q in boots], [Rp.stats(b, V, K1, q) for q in boots]
        sa, sb = Rp.stats(a, V, K1, allx), Rp.stats(b, V, K1, allx)
        R[f"{n}_minus_c384s01"] = {k: dict(diff=sa[k] - sb[k], ci=[float(np.percentile([x[k] - y[k] for x, y in zip(Ba, Bb)], p)) for p in (2.5, 97.5)])
                                   for k in keys}
        R[f"{n}_minutes"] = [m["minutes"] for m in a["meta"]]
    OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(R, ensure_ascii=False, indent=1))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1]
    if cmd == "report":
        report()
        return
    rows = W.rows_train()
    fo = W.folds(rows)
    norms = [float(np.sqrt(float(r["mask_area"]))) for r in rows]
    t0 = time.time()
    crops = train_crops(rows)
    print("crops", len(crops), f"{time.time() - t0:.0f}s", flush=True)
    if cmd == "smoke":
        run_fold(0, rows, fo, norms, crops, epochs=1, name="rtmsmoke", limit=10, limit_iters=30, bs=16)
        return
    for k in range(W.K):
        run_fold(k, rows, fo, norms, crops)
    print("DONE rtms", flush=True)


if __name__ == "__main__":
    main()
