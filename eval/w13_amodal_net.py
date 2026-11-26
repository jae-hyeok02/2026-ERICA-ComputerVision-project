"""13주차 모듈 D 다음 후보 — 보이는 마스크를 넣으면 전체 모양을 내는 작은 U-Net. 지금 방법(딸기 모양 사전, shape13)과 같은 시험으로 비교한다.

  python eval/w13_amodal_net.py          # → results/week13/d_amodal/net.json (가중치는 runs/w13_amodal_net/, git 제외)
  python eval/w13_amodal_net.py rescore  # 저장된 가중치로 채점만 다시

결과를 보기 전에 정한 규칙 (2026-11-26)
- 데이터: eval/w13_amodal.py 와 같다. 학습 = 학습 사진의 완전한 딸기(1,005개)에 합성 가림(잎 · 직선 · 다른 딸기)을 씌운 것, 시드는 평가와 다르게.
          평가 = 검증 사진 95개 × 18가지 가림(+완전 95개), w13_amodal eval 과 같은 표본(시드 200). 검증셋은 한 번만 채점한다.
- 입력 창: 보이는 마스크의 박스 중심, 한 변 = WIN × 긴 변. WIN ∈ {2.0, 2.5, 3.0} 중 학습 표본에서 전체 모양 화소가 창 밖으로
          나가는 비율이 0.1% 이하인 가장 작은 값 (학습셋으로만 정함). 창을 128×128 로 줄여 넣는다.
- 망: 4단 U-Net(16-32-64-128, 가운데 256), 손실 BCE + Dice, AdamW 1e-3 코사인, 30 epoch, 배치 64, 좌우 뒤집기, 시드 0, 마지막 가중치.
          출력 확률 0.5 이상 ∪ 보이는 마스크 = 되살린 모양 (다른 방법과 같이 보이는 부분은 그대로 둔다).
- 공정성 검사: 학습과 평가가 같은 가림 생성기를 쓰므로 생성기 버릇을 배울 수 있다 → 가림 종류 하나를 빼고 학습한 모델 3개로
          빠진 종류만 채점해 shape13 과 비교한다 (빼고 학습한 종류에서도 이기는지).
- 비교: 같은 표본에서 딸기 단위 부트스트랩 2,000번 95% (IoU 차이).
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_amodal as AM  # noqa: E402

OUT = ROOT / "results" / "week13" / "d_amodal" / "net.json"
RUN = ROOT / "runs" / "w13_amodal_net"
N = 128
KINDS = ("leaf", "edge", "berry")


def window(v, win):
    ys, xs = np.nonzero(v)
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    L = win * max(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    M = np.array([[N / L, 0, -(cx - L / 2) * N / L], [0, N / L, -(cy - L / 2) * N / L]], np.float32)
    return M, (cx - L / 2, cy - L / 2, cx + L / 2, cy + L / 2)


def to_win(m, M):
    return cv2.warpAffine(m.astype(np.float32), M, (N, N), flags=cv2.INTER_AREA)


def outside_frac(full, box):
    H, W = full.shape
    x0, y0, x1, y1 = [int(round(t)) for t in box]
    inside = np.zeros_like(full)
    inside[max(y0, 0):max(min(y1, H), 0), max(x0, 0):max(min(x1, W), 0)] = True
    return float((full & ~inside).sum() / full.sum())


def gen_train(base, seed, per, kinds):
    rng = np.random.default_rng(seed)
    bank = [b["mask"] for b in base]
    S = []
    for bi, b in enumerate(base):
        for kind in kinds:
            n = t = 0
            while n < per and t < 60:
                t += 1
                v = AM.occlude(b["mask"], rng, kind, bank)
                tv = v.sum() / b["mask"].sum()
                if 0.25 <= tv < 0.98 and v.sum() >= 400:
                    S.append((bi, kind, v))
                    n += 1
        S.append((bi, "full", b["mask"]))
    return S


def net():
    import torch
    import torch.nn as nn

    def blk(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                             nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

    class U(nn.Module):
        def __init__(self, c=(16, 32, 64, 128), mid=256):
            super().__init__()
            self.enc = nn.ModuleList()
            a = 1
            for b in c:
                self.enc.append(blk(a, b))
                a = b
            self.mid = blk(a, mid)
            self.up = nn.ModuleList([nn.ConvTranspose2d(mid if i == 0 else c[-i], c[-1 - i], 2, 2) for i in range(len(c))])
            self.dec = nn.ModuleList([blk(2 * c[-1 - i], c[-1 - i]) for i in range(len(c))])
            self.out = nn.Conv2d(c[0], 1, 1)

        def forward(self, x):
            sk = []
            for e in self.enc:
                x = e(x)
                sk.append(x)
                x = torch.nn.functional.max_pool2d(x, 2)
            x = self.mid(x)
            for u, d, s in zip(self.up, self.dec, reversed(sk)):
                x = d(torch.cat([u(x), s], 1))
            return self.out(x)
    return U()


def train(X, Y, tag, epochs=30, bs=64):
    import torch
    torch.manual_seed(0)
    np.random.seed(0)
    dev = "cuda"
    m = net().to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(X) / bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05, anneal_strategy="cos")
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    rng = np.random.default_rng(0)
    t0 = time.time()
    for ep in range(epochs):
        m.train()
        perm = rng.permutation(len(X))
        tot = 0.0
        for i in range(0, len(X), bs):
            j = perm[i:i + bs]
            x, y = Xt[j].to(dev).float().unsqueeze(1) / 255, Yt[j].to(dev).float().unsqueeze(1) / 255
            if rng.random() < 0.5:
                x, y = x.flip(3), y.flip(3)
            o = m(x)
            p = torch.sigmoid(o)
            dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(o, y) + dice.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
            tot += float(loss) * len(j)
        if ep % 10 == 9 or ep == epochs - 1:
            print(f"[{tag}] epoch {ep + 1} loss {tot / len(X):.4f} {time.time() - t0:.0f}s", flush=True)
    RUN.mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), RUN / f"{tag}.pt")
    return m


def predict(m, vis_list, win):
    import torch
    m.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(vis_list), 128):
            chunk = vis_list[i:i + 128]
            Ms = [window(v, win)[0] for v in chunk]
            x = np.stack([to_win(v, M) for v, M in zip(chunk, Ms)])[:, None]
            p = torch.sigmoid(m(torch.from_numpy(x).cuda().float())).cpu().numpy()[:, 0]
            for v, M, q in zip(chunk, Ms, p):
                back = cv2.warpAffine(q, cv2.invertAffineTransform(M), (v.shape[1], v.shape[0]), flags=cv2.INTER_LINEAR)
                outs.append((back >= 0.5) | v)
    return outs


def metric(r, vis, full, tv):
    inter, uni = (r & full).sum(), (r | full).sum()
    hid = full & ~vis
    rh = r & ~vis
    hi = float((rh & hid).sum() / max((rh | hid).sum(), 1)) if hid.sum() > 50 else np.nan
    L = AM.length(full)
    return dict(iou=float(inter / uni), hid=hi, est=float(vis.sum() / max(r.sum(), 1)), tv=tv, dlen=float(abs(AM.length(r) - L) / L), ms=0.0)


def boot_diff(a, b, groups, n=2000):
    rng = np.random.default_rng(0)
    keys = sorted(groups)
    d = []
    for _ in range(n):
        q = np.concatenate([groups[keys[j]] for j in rng.integers(len(keys), size=len(keys))])
        d.append(float(np.nanmean(a[q]) - np.nanmean(b[q])))
    q = np.concatenate([groups[k] for k in keys])           # 차이도 구간과 같은 표본(묶음 안 표본)에서 계산한다
    return dict(diff=float(np.nanmean(a[q]) - np.nanmean(b[q])), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    R = {}
    tb = AM.full_berries("train")
    T = gen_train(tb, 1000, 4, KINDS)
    # 입력 창 크기: 학습 표본만으로 정함
    R["window"] = {}
    for win in (2.0, 2.5, 3.0):
        f = [outside_frac(tb[bi]["mask"], window(v, win)[1]) for bi, k, v in T]
        R["window"][str(win)] = dict(mean_outside=float(np.mean(f)), p99=float(np.percentile(f, 99)))
    WIN = next((w for w in (2.0, 2.5, 3.0) if R["window"][str(w)]["mean_outside"] <= 0.001), 3.0)
    R["win"] = WIN
    print("train samples", len(T), "window", R["window"], "-> WIN", WIN, flush=True)

    def tensors(S):
        X = np.empty((len(S), N, N), np.uint8)
        Y = np.empty((len(S), N, N), np.uint8)
        for q, (bi, k, v) in enumerate(S):
            M = window(v, WIN)[0]
            X[q] = np.round(255 * to_win(v, M))
            Y[q] = np.round(255 * to_win(tb[bi]["mask"], M))
        return X, Y

    X, Y = tensors(T)
    kinds_of = np.array([k for _, k, _ in T])
    def get(Xs, Ys, tag):                                   # rescore: 저장된 가중치가 있으면 다시 학습하지 않고 불러온다
        import torch
        if "rescore" in sys.argv and (RUN / f"{tag}.pt").exists():
            m = net().cuda()
            m.load_state_dict(torch.load(RUN / f"{tag}.pt", map_location="cuda"))
            return m
        return train(Xs, Ys, tag)

    models = {"all": get(X, Y, "all")}
    for k in KINDS:
        keep = kinds_of != k
        models[f"no_{k}"] = get(X[keep], Y[keep], f"no_{k}")

    vb = AM.full_berries("val")
    S = AM.make_samples(vb, 200, per=6)
    par = AM.to_np(json.loads((AM.OUT / "params.json").read_text(encoding="utf-8")))
    with ProcessPoolExecutor(4) as ex:
        rs_shape = AM.run_all(S, vb, ["shape13"], par, ex)["shape13"]
    vis_list = [s["vis"] for s in S]
    pr = predict(models["all"], vis_list, WIN)
    rs_net = [metric(r, s["vis"], vb[s["bi"]]["mask"], s["tv"]) for r, s in zip(pr, S)]
    R["val"] = dict(n_berries=len(vb), shape13=AM.summarize(S, rs_shape), net=AM.summarize(S, rs_net))
    occ = [i for i, s in enumerate(S) if s["kind"] != "full"]
    groups = {}
    for i in occ:
        groups.setdefault(S[i]["bi"], []).append(i)
    groups = {k: np.array(v) for k, v in groups.items()}
    iou_n, iou_s = np.array([r["iou"] for r in rs_net]), np.array([r["iou"] for r in rs_shape])
    R["val"]["iou_net_minus_shape13"] = boot_diff(iou_n, iou_s, groups)
    R["val"]["bins_diff"] = []
    for a, b in AM.BINS:
        g = {k: v[[a <= S[i]["tv"] < b for i in v]] for k, v in groups.items()}
        g = {k: v for k, v in g.items() if len(v)}
        R["val"]["bins_diff"].append(dict(lo=a, hi=b, **boot_diff(iou_n, iou_s, g)))
    R["loko"] = {}
    for k in KINDS:
        ii = [i for i in occ if S[i]["kind"] == k]
        pk = predict(models[f"no_{k}"], [S[i]["vis"] for i in ii], WIN)
        iou_k = np.full(len(S), np.nan)
        for i, r in zip(ii, pk):
            iou_k[i] = metric(r, S[i]["vis"], vb[S[i]["bi"]]["mask"], S[i]["tv"])["iou"]
        g = {}
        for i in ii:
            g.setdefault(S[i]["bi"], []).append(i)
        g = {q: np.array(v) for q, v in g.items()}
        R["loko"][k] = dict(n=len(ii), net_unseen=float(np.nanmean(iou_k[ii])), net_all=float(np.mean(iou_n[ii])), shape13=float(np.mean(iou_s[ii])),
                            unseen_minus_shape13=boot_diff(iou_k, iou_s, g))
    OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: R[k] for k in ("win", "loko")}, ensure_ascii=False, indent=1))
    for m in ("shape13", "net"):
        q = R["val"][m]
        print(m, {k: round(q[k], 3) for k in ("iou", "hid", "dlen", "vis_mae", "iou_full")}, [round(b["iou"], 3) for b in q["bins"]])
    print("diff", R["val"]["iou_net_minus_shape13"])


if __name__ == "__main__":
    main()
