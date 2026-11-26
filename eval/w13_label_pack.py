"""모듈 D 실제 가림 정답 만들기 — 사람이 가려진 딸기의 '전체 윤곽'을 그리면, 지금 방법들을 실제 가림에서 채점한다.

  python eval/w13_label_pack.py make     # → runs/w13_label_pack/ (사진 조각 40장 + index.csv, git 제외 — StrawDI 재배포 금지)
  python eval/w13_label_pack.py score    # labelme 로 그린 runs/w13_label_pack/labels/*.json → results/week13/d_amodal/real.json
                                         # 학습망 가중치(runs/w13_amodal_net/all.pt)가 있으면 학습망('net')도 같이 채점

고르는 규칙 (그리기 전에 정함): 검증 사진 → 학습 사진 순으로, 사진 가장자리에서 60px 이상 떨어지고 면적 3,500px 이상이며
볼록도 0.55~0.86 인(잎·다른 딸기에 가려 움푹 팬) 딸기. 볼록도 4구간에서 10개씩, 사진 이름 순으로 고르게 뽑는다.
그리는 법은 docs/week13_label_pack.md. 같은 10장을 두 사람이 그려 사람끼리 IoU 도 잰다(정답의 흔들림).
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_amodal as AM  # noqa: E402

PACK = ROOT / "runs" / "w13_label_pack"
BINS = [(0.55, 0.65), (0.65, 0.73), (0.73, 0.80), (0.80, 0.86)]


def candidates():
    out = []
    for split in ("val", "train"):
        for ip in AM.images(split):
            lab = cv2.imread(str(AM.CLEAN / split / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED)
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
                    out.append(dict(split=split, image=ip, iid=int(i), sol=float(sol), box=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]))
    return out


def make():
    C = candidates()
    sel = []
    for a, b in BINS:
        g = [c for c in C if a <= c["sol"] < b]
        g.sort(key=lambda c: (c["split"] != "val", c["image"], c["iid"]))
        sel += g[:: max(1, len(g) // 10)][:10]
    (PACK / "images").mkdir(parents=True, exist_ok=True)
    (PACK / "labels").mkdir(exist_ok=True)
    with open(PACK / "index.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["id", "split", "image_path", "instance_id", "solidity", "x0", "y0", "double"])
        for q, c in enumerate(sel):
            img = cv2.imread(str(ROOT / c["image"]))
            lab = cv2.imread(str(AM.CLEAN / c["split"] / "label" / Path(c["image"]).name), cv2.IMREAD_UNCHANGED)
            x1, y1, x2, y2 = c["box"]
            pw, ph = x2 - x1, y2 - y1
            x0, y0 = max(int(x1 - pw), 0), max(int(y1 - ph), 0)
            xe, ye = min(int(x2 + pw), img.shape[1]), min(int(y2 + ph), img.shape[0])
            cr = img[y0:ye, x0:xe].copy()
            m = (lab[y0:ye, x0:xe] == c["iid"]).astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            hint = cr.copy()
            cv2.drawContours(hint, cs, -1, (255, 255, 255), 1)
            sid = f"occ{q:02d}"
            cv2.imwrite(str(PACK / "images" / f"{sid}.png"), cr)
            cv2.imwrite(str(PACK / "images" / f"{sid}_visible.png"), hint)
            w.writerow([sid, c["split"], c["image"], c["iid"], round(c["sol"], 3), x0, y0, int(q % 4 == 0)])
    print("pack", len(sel), "->", PACK)


def net_restore(vis_list):
    """학습망(eval/w13_amodal_net.py 의 'all' 가중치)으로 되살린 모양. 가중치가 없으면 None."""
    import torch
    import w13_amodal_net as AN
    pt = AN.RUN / "all.pt"
    if not pt.exists() or not vis_list:
        return None
    m = AN.net().cuda()
    m.load_state_dict(torch.load(pt, map_location="cuda"))
    win = json.loads(AN.OUT.read_text(encoding="utf-8"))["win"]
    return AN.predict(m, vis_list, win)


def score():
    rows = list(csv.DictReader(open(PACK / "index.csv", encoding="utf-8")))
    par = AM.to_np(json.loads((AM.OUT / "params.json").read_text(encoding="utf-8")))
    res, pairs, kept = [], [], []
    for r in rows:
        lab = cv2.imread(str(AM.CLEAN / r["split"] / "label" / Path(r["image_path"]).name), cv2.IMREAD_UNCHANGED)
        x0, y0 = int(r["x0"]), int(r["y0"])
        fulls = []
        for jf in sorted((PACK / "labels").glob(f"{r['id']}*.json")):
            J = json.loads(jf.read_text(encoding="utf-8"))
            H, W = J["imageHeight"], J["imageWidth"]
            full = np.zeros((H, W), np.uint8)
            for s in J["shapes"]:
                cv2.fillPoly(full, [np.round(np.array(s["points"], np.float32)).astype(np.int32)], 1)
            fulls.append(full.astype(bool))
        if not fulls:
            continue
        vis = lab[y0:y0 + fulls[0].shape[0], x0:x0 + fulls[0].shape[1]] == int(r["instance_id"])
        full = fulls[0] | vis
        tv = float(vis.sum() / full.sum())
        out = dict(id=r["id"], tv=tv)
        for meth in AM.METHODS:
            rr = AM.restore(meth, vis, par)
            out[meth] = float((rr & full).sum() / (rr | full).sum())
        res.append(out)
        kept.append((vis, full))
        if len(fulls) > 1:
            a, b = fulls[0] | vis, fulls[1] | vis
            pairs.append(float((a & b).sum() / (a | b).sum()))
    methods = list(AM.METHODS)
    pn = net_restore([v for v, _ in kept])
    if pn is not None:
        methods.append("net")
        for out, (vis, full), rr in zip(res, kept, pn):
            out["net"] = float((rr & full).sum() / (rr | full).sum())
    R = dict(n=len(res), human_agreement_iou=dict(n=len(pairs), mean=float(np.mean(pairs)) if pairs else None),
             methods={m: float(np.mean([x[m] for x in res])) for m in methods} if res else {}, items=res)
    (AM.OUT / "real.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: R[k] for k in ("n", "human_agreement_iou", "methods")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1]]()
