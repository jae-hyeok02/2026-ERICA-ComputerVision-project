"""11주차 숙도 정답(test 1,073개)을 우리 라벨(원본 StrawDI_Db1 인스턴스 번호)로 옮긴다.

  python tools/import_week11_ripeness.py      # -> labels/ripeness_test.csv, labels/week11/ripeness_import_check.json

11주차 정답(labels/week11/ripeness_test_labels_final.csv)은 (image=strawdi_<번호>, line=k) 로 되어 있고,
k 는 11주차 v3 라벨 파일(datasets/strawberry_v3/labels/test/*.txt)의 줄 번호다. v3 라벨은 받은 코드
scripts/make_v3_dataset.py 가 원본 라벨 PNG 에서 아래 순서로 만든다 — 같은 순서를 그대로 재현해서 줄 번호 → 원본 인스턴스 번호를 찾는다.
  1. np.unique(label) 순서로 인스턴스를 돈다 (0 = 배경 제외)
  2. 꽃 판정 인스턴스(labels/week11/claude_flower_ids.txt 가 가리키는 flower_candidates_week11.csv 행)는 건너뛴다
  3. 20px 이상 조각이 하나도 없으면(또는 점 3개 미만) 건너뛴다
  4. 남은 것에 0,1,2... 줄 번호
검증 두 가지 (하나라도 어긋나면 저장하지 않고 멈춘다)
  - 면적: 11주차가 기록한 area_px(폴리곤을 다시 칠한 픽셀 수)와 같은 방법으로 다시 칠한 픽셀 수의 차이 ≤ 2%.
    OpenCV 버전 차이(11주차 환경 vs 지금 5.x)로 윤곽 단순화 점이 조금 달라 정확히 같지는 않다 (최대 1% 안팎)
  - 색: 11주차 규칙(빨강 H≤10·≥160 + 주황 H11~22, S≥80, V≥50)으로 다시 칠한 폴리곤 마스크에서 잰 익은 색 비율과
    11주차가 같은 딸기에서 잰 값(labels/week11/module_b_preds_week11.json 의 ratio_new)의 차이 ≤ 0.05

- 정답은 Claude(claude-opus-5-5)가 잘라낸 딸기를 눈으로 본 판정이다. 사람 판정이 아니다 (labels/week11/ripeness_rubric.md)
- ripeness: 1 미숙 / 2 부분숙 / 3 완숙 / x 판단 불가
- 원본 dataset/StrawDI_Db1 은 읽기만 한다
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dataset" / "StrawDI_Db1"
W11 = ROOT / "labels" / "week11"
OUT_CSV = ROOT / "labels" / "ripeness_test.csv"
OUT_CHECK = W11 / "ripeness_import_check.json"
PREDS = W11 / "module_b_preds_week11.json"
TINY, EPS = 20, 0.002
AREA_TOL, RATIO_TOL = 0.02, 0.05
STAGE = {"1": "unripe", "2": "partial", "3": "ripe", "x": "unknown"}


def flower_drop():
    ids = set()
    for line in (W11 / "claude_flower_ids.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("s") and ":" in line:
            ids |= {int(x) for x in line.split(":")[1].split()}
    rows = list(csv.DictReader((W11 / "flower_candidates_week11.csv").open(encoding="utf-8")))
    drop = {}
    for k, r in enumerate(rows):
        if k in ids:
            drop.setdefault((r["split"], r["image"]), set()).add(int(r["instance_id"]))
    return drop


def polygon_all_parts(mask):
    """받은 scripts/make_v3_dataset.py 와 같은 함수."""
    from ultralytics.data.converter import merge_multi_segment
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c for c in cs if cv2.contourArea(c) >= TINY]
    cs = [cv2.approxPolyDP(c, EPS * cv2.arcLength(c, True), True).reshape(-1, 2) for c in cs]
    cs = [c for c in cs if len(c) >= 3]
    if not cs:
        return None
    if len(cs) == 1:
        return cs[0].astype(float)
    cs.sort(key=lambda c: -cv2.contourArea(c.astype(np.int32)))
    return np.concatenate(merge_multi_segment([c.ravel().tolist() for c in cs]), axis=0).astype(float)


def v3_lines(label, dropped):
    """v3 줄 번호 순서대로 (원본 instance_id, 다시 칠한 폴리곤 픽셀 수, 원본 마스크 픽셀 수, 다시 칠한 마스크)."""
    h, w = label.shape
    out = []
    for iid in np.unique(label):
        if iid == 0 or int(iid) in dropped:
            continue
        m = (label == iid).astype(np.uint8)
        poly = polygon_all_parts(m)
        if poly is None:
            continue
        # v3 는 정규화 좌표(소수 6자리)로 저장 → 읽을 때 다시 픽셀로. 같은 왕복을 거쳐야 area_px 가 정확히 같다
        xy = np.round(poly / [w, h], 6).clip(0, 1) * [w, h]
        f = np.zeros((h, w), np.uint8)
        cv2.fillPoly(f, [np.round(xy).astype(np.int32)], 1)
        out.append((int(iid), int(f.sum()), int(m.sum()), f.astype(bool)))
    return out


def week11_ratio(img_bgr, mask):
    """받은 scripts/ripeness_rule.py ripe_ratio(orange=True) 와 같은 계산."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[mask]
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    return float((((h <= 22) | (h >= 160)) & (s >= 80) & (v >= 50)).mean())


def main():
    rows = list(csv.DictReader((W11 / "ripeness_test_labels_final.csv").open(encoding="utf-8")))
    drop = flower_drop()
    w11 = {int(d["idx"]): d["ratio_new"] for d in json.loads(PREDS.read_text(encoding="utf-8"))}
    cache, labels, out, bad, area_rel, ratio_diff = {}, {}, [], [], [], []
    for r in rows:
        name = r["image"].removeprefix("strawdi_") + ".png"
        if name not in cache:
            lab = cv2.imread(str(SRC / "test" / "label" / name), cv2.IMREAD_UNCHANGED)
            lab = lab[..., 0] if lab.ndim == 3 else lab
            labels[name] = (lab, cv2.imread(str(SRC / "test" / "img" / name)))
            cache[name] = v3_lines(lab, drop.get(("test", name), set()))
        lines = cache[name]
        k = int(r["line"])
        if k >= len(lines):
            bad.append(dict(idx=r["idx"], image=name, line=k, why="line_out_of_range"))
            continue
        iid, fill_area, mask_area, fill_mask = lines[k]
        rel = abs(fill_area - int(r["area_px"])) / int(r["area_px"])
        area_rel.append(rel)
        if rel > AREA_TOL:
            bad.append(dict(idx=r["idx"], image=name, line=k, why=f"area {fill_area} vs {r['area_px']}"))
        if int(r["idx"]) in w11:
            lab, img = labels[name]
            dr = abs(week11_ratio(img, fill_mask) - w11[int(r["idx"])])
            ratio_diff.append(dr)
            if dr > RATIO_TOL:
                bad.append(dict(idx=r["idx"], image=name, line=k, why=f"ratio diff {dr:.3f}"))
        out.append(dict(split="test", image_path=f"dataset/StrawDI_Db1/test/img/{name}", instance_id=iid,
                        ripeness=r["ripeness"], stage=STAGE[r["ripeness"]], mask_area_px=mask_area,
                        week11_idx=int(r["idx"]), week11_line=k, week11_area_px=int(r["area_px"]),
                        labeler=r["labeler"]))
    if bad:
        print(json.dumps(bad[:20], ensure_ascii=False, indent=1))
        sys.exit(f"매핑 불일치 {len(bad)}개 — 저장하지 않음")
    keys = [(o["image_path"], o["instance_id"]) for o in out]
    assert len(set(keys)) == len(keys), "같은 인스턴스에 정답 두 개"

    out.sort(key=lambda o: (int(Path(o["image_path"]).stem), o["instance_id"]))
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    n_inst = n_flower = n_tiny = 0
    for name in sorted(cache):
        lab = cv2.imread(str(SRC / "test" / "label" / name), cv2.IMREAD_UNCHANGED)
        lab = lab[..., 0] if lab.ndim == 3 else lab
        u = [i for i in np.unique(lab) if i != 0]
        n_inst += len(u)
        n_flower += len(drop.get(("test", name), set()))
    n_imgs = len(list((SRC / "test" / "label").glob("*.png")))
    dist = {s: sum(o["stage"] == s for o in out) for s in STAGE.values()}
    check = dict(labels=len(out), area_rel_diff_max=round(max(area_rel), 4),
                 area_exact=int(sum(a == 0 for a in area_rel)),
                 week11_ratio_checked=len(ratio_diff), week11_ratio_diff_max=round(max(ratio_diff), 4),
                 week11_ratio_diff_mean=round(float(np.mean(ratio_diff)), 4), images_with_labels=len(cache), test_images=n_imgs,
                 original_instances_in_those_images=n_inst, week11_flower_removed=n_flower,
                 not_labeled=n_inst - len(out), distribution=dist,
                 note=("area_rel_diff = |다시 칠한 픽셀 - 11주차 area_px| / area_px. week11_ratio_diff = 11주차 규칙 익은 색 비율 "
                       "(다시 칠한 폴리곤 마스크 vs 11주차 v3 폴리곤 마스크). 정답은 Claude 판정(사람 아님)"))
    OUT_CHECK.write_text(json.dumps(check, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(check, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
