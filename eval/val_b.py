"""모듈 B 숙도 규칙 — 완숙 경계(옅은 분홍) 조정. 학습셋으로 고르고 검증셋으로 확인한다.

  python eval/val_b.py      # -> results/week12/b_train/

정답(임시): 절단점 라벨링 때 사람이 본 완숙 후보(빨강~주황 >= 0.6)
  - labels/k0_labels.csv status=labeled  → 완숙
  - status=excluded (x, 완숙 아님)        → 완숙 아님
  - 같은 사진의 나머지 딸기(후보 아님)     → '약한 음성' (사람이 보진 않았지만 빨강 < 0.6 이라 대부분 완숙 아님)
마스크는 dataset/StrawDI_Db1_noflower. 테스트셋은 이 스크립트에서 읽지 않는다.

선택 기준(미리 정함): 학습셋 J = 완숙 재현율 − x(완숙 아님)를 완숙이라 한 비율. 같으면 약한 음성 오판이 적은 쪽.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import modules.b_ripeness as B  # noqa: E402
from modules.c_rule import r1_geometry  # noqa: E402

CLEAN = ROOT / "dataset" / "StrawDI_Db1_noflower"
OUT = ROOT / "results" / "week12" / "b_train"
ORANGE_GRID = [15, 18, 20, 22]
PINK_S_GRID = [None, 75, 60, 45, 30]     # None = 옅은 분홍 안 셈


def load_instances(split):
    lab = {}
    with open(ROOT / "labels" / "k0_labels.csv", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            if r["split"] == split:
                lab[(r["image_path"], int(r["instance_id"]))] = r["status"]
    images = sorted({k[0] for k in lab})
    out = []
    for ip in images:
        img = cv2.imread(str(ROOT / ip))
        label = cv2.imread(str(CLEAN / split / "label" / Path(ip).name), cv2.IMREAD_UNCHANGED)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for iid in np.unique(label):
            if iid == 0:
                continue
            m = label == iid
            if m.sum() < B.MIN_AREA:
                continue
            st = lab.get((ip, int(iid)), "neg")
            out.append(dict(image=ip, iid=int(iid), status={"labeled": "ripe", "excluded": "x"}.get(st, st),
                            mask=m, img=img, px=hsv[m]))
    return out


def ratio(px, omax, psmin):
    p = px.astype(np.int16)
    h, s, v = p[:, 0], p[:, 1], p[:, 2]
    red = ((h <= 15) | (h >= 160)) & (s >= 90) & (v >= 50)
    orange = (h > 15) & (h <= omax) & (s >= 90) & (v >= 50)
    pink = np.zeros_like(red) if psmin is None else (((h <= 15) | (h >= 150)) & (s >= psmin) & (s < 90) & (v >= 100))
    return float((red | orange | pink).mean())


def ratio_week11(px):
    """11주차 규칙 (받은 코드 scripts/ripeness_rule.py): 빨강 H<=10·>=160 + 주황 H11~22, S>=80, V>=50, 분모 = 마스크 전체."""
    p = px.astype(np.int16)
    h, s, v = p[:, 0], p[:, 1], p[:, 2]
    return float((((h <= 22) | (h >= 160)) & (s >= 80) & (v >= 50)).mean())


def score(insts, pred):
    c = {k: [0, 0] for k in ("ripe", "x", "neg")}
    for it, p in zip(insts, pred):
        c[it["status"]][0] += int(p)
        c[it["status"]][1] += 1
    rec = c["ripe"][0] / max(c["ripe"][1], 1)
    fx = c["x"][0] / max(c["x"][1], 1)
    return dict(ripe_recall=rec, ripe_hit=c["ripe"], x_as_ripe=c["x"], neg_as_ripe=c["neg"], J=rec - fx)


def set_params(omax, psmin, decision, brown):
    B.ORANGE_H_MAX = omax
    B.PINK_S_MIN = 999 if psmin is None else psmin
    B.DECISION = decision
    B.DARK_MED_V = 180 if brown else -1


def run_rules(insts, omax, psmin, decision, brown, geoms):
    set_params(omax, psmin, decision, brown)
    res = [B.judge(it["img"], it["mask"], geoms[i] if decision == "ratio_or_band" else None)
           for i, it in enumerate(insts)]
    return res


def fmt(s):
    return (f"{s['ripe_hit'][0]}/{s['ripe_hit'][1]} ({s['ripe_recall']*100:.1f}%) | "
            f"{s['x_as_ripe'][0]}/{s['x_as_ripe'][1]} | {s['neg_as_ripe'][0]}/{s['neg_as_ripe'][1]} | {s['J']:.3f}")


def main():
    if "--split" in sys.argv and "test" in sys.argv:
        sys.exit("테스트셋은 규칙 확정 후 한 번만 채점한다. 이 스크립트는 train/val 전용.")
    OUT.mkdir(parents=True, exist_ok=True)
    tr, va = load_instances("train"), load_instances("val")
    print(f"train {len(tr)}  val {len(va)}")

    # 1) 색 정의 그리드 (판정 = 익은 색 비율 >= 0.8)
    grid = []
    for omax in ORANGE_GRID:
        for ps in PINK_S_GRID:
            s = score(tr, [ratio(it["px"], omax, ps) >= B.RIPE_MIN for it in tr])
            grid.append(dict(orange_h_max=omax, pink_s_min=ps, **s))
    grid.sort(key=lambda g: (-round(g["J"], 6), g["neg_as_ripe"][0]))
    best = grid[0]
    omax, ps = best["orange_h_max"], best["pink_s_min"]
    with open(OUT / "color_grid_train.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["orange_h_max", "pink_s_min", "ripe_hit", "ripe_n", "x_as_ripe", "x_n", "neg_as_ripe", "neg_n", "J"])
        for g in grid:
            w.writerow([g["orange_h_max"], g["pink_s_min"] or "none", *g["ripe_hit"], *g["x_as_ripe"],
                        *g["neg_as_ripe"], round(g["J"], 4)])

    # 2) 결정 규칙 비교 (고른 색 정의로)
    geoms = {"train": [r1_geometry(it["mask"], it["img"]) for it in tr],
             "val": [r1_geometry(it["mask"], it["img"]) for it in va]}
    variants = [
        ("기존 정의 (빨강~주황 H<=15만, 꽃 정리·절단점 후보와 같음)", 15, None, "ratio", False),
        ("+ 주황·옅은 분홍", omax, ps, "ratio", False),
        ("+ 주황·옅은 분홍 + 흰 띠 1/5", omax, ps, "ratio_or_band", False),
        ("+ 주황·옅은 분홍 + 어두운 갈색 판단 불가", omax, ps, "ratio", True),
        ("+ 주황·옅은 분홍 + 흰 띠 1/5 + 어두운 갈색 판단 불가", omax, ps, "ratio_or_band", True),
    ]
    table, per_inst = [], []
    w11 = {"name": "11주차 규칙 (빨강 H<=10·>=160 + 주황 H11~22, S>=80), 비교용·선택 후보 아님"}
    for split, insts in (("train", tr), ("val", va)):
        w11[split] = score(insts, [ratio_week11(it["px"]) >= B.RIPE_MIN for it in insts])
        w11[split + "_unknown"] = 0
    print(w11["name"], "\n  train", fmt(w11["train"]), "\n  val  ", fmt(w11["val"]))
    for name, o, p, dec, br in variants:
        row = {"name": name}
        for split, insts in (("train", tr), ("val", va)):
            res = run_rules(insts, o, p, dec, br, geoms[split])
            row[split] = score(insts, [r.stage == "ripe" for r in res])
            row[split + "_unknown"] = sum(r.stage == "unknown" for r in res)
            if True:
                for it, r in zip(insts, res):
                    per_inst.append(dict(variant=name, split=split, image=it["image"], iid=it["iid"],
                                         status=it["status"], stage=r.stage, reason=r.reason,
                                         ripe_ratio=round(r.ripe_ratio, 4), red=round(r.red_ratio, 4),
                                         orange=round(r.orange_ratio, 4), pink=round(r.pink_ratio, 4),
                                         band=round(r.band_ratio, 4) if r.band_ratio == r.band_ratio else ""))
        table.append(row)
        print(name, "\n  train", fmt(row["train"]), "\n  val  ", fmt(row["val"]))

    # 결정 규칙 선택 (학습셋 J, 같으면 약한 음성 오판 적은 쪽)
    cand = table[1:]
    table.insert(0, w11)
    chosen = sorted(cand, key=lambda r: (-round(r["train"]["J"], 6), r["train"]["neg_as_ripe"][0]))[0]
    cfg = dict(orange_h_max=omax, pink_s_min=ps, chosen_variant=chosen["name"],
               note="학습셋으로 선택, 검증셋은 확인만. 테스트셋 미사용")
    (OUT / "b_rule_params.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "b_rule_metrics.json").write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT / "b_per_instance.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(per_inst[0].keys()))
        w.writeheader()
        w.writerows(per_inst)
    print("chosen:", chosen["name"], cfg)


if __name__ == "__main__":
    main()
