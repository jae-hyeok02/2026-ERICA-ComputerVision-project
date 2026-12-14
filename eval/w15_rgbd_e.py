"""15주차 깊이 카메라 사진으로 모듈 E 평가 — 절단점 오차를 cm 로, 가림 딸기 수확 성공률.

  python eval/w15_rgbd_e.py run       # 장면마다 E 판단 → runs/w15_rgbd_e/rows.jsonl (이어 하기 가능)
  python eval/w15_rgbd_e.py score     # → results/week15/rgbd_e.json, 그림 runs/w15_rgbd_e/occ_sheet.jpg

사진: imanlab strawberry-pp-w-r (Tafuro 외 ICRA 2022, 영국 Lincoln 고설, RealSense D435i 640×480, 깊이 mm, CC-BY-NC-SA).
      장면마다 1장 (tools/get_imanlab_rgbd.py, 시드 0 — 13주차 w13_depth_compare / w13_external_c 와 같은 사진).
      우리 학습·검증·테스트와 겹치지 않음. 학습·기준값 조정 없음 — modules/e_harvest.py 기본값 그대로 (가시율 65%, K0 0.92).
정답: 완숙(category 0) 딸기, 꼭지점 [PP 절단점, top 꽃받침, bottom, left, right] 와 보임 표시 2 보임 / 1·0·−1 안 보임 계열.
      PP 는 우리 K0(꽃받침 바로 위 과경)와 정의가 같지 않다 (PP–top 거리: 이 데이터 딸기 크기의 0.44배, 우리 K0–K1 0.51배, 13주차)
      → 절대 오차에 정의 차이가 섞여 있다.
짝짓기: E 의 A 마스크 ↔ 정답 다각형 IoU ≥ 0.5, 신뢰도 높은 순 1:1 (eval/eval_e.py 와 같음). 정답 면적 300px 미만 제외.
지표 (결과 보기 전에 정함)
  - 절단점 오차 (cm): '수확' 결정 ∧ 정답 완숙 ∧ PP 보임(2) 인 딸기에서 예측 K0 와 정답 PP 사이
      평면 cm = 화소 차이를 딸기 깊이(정답 마스크 안쪽 유효 깊이 중앙값)에서 cm 로 바꿈 (dx·Z/fx, dy·Z/fy) — 주 지표
      3D cm  = 두 점을 각자 깊이로 3D 로 올린 거리. 점 주변 7×7 유효 깊이가 딸기 깊이 ±6cm 안에 8개 이상일 때만
               (얇은 줄기는 깊이 카메라가 뒤 배경을 재는 경우가 많아 빠지는 딸기가 생김 — 수를 함께 적음)
      평균·중앙값·1/2/3cm 이내 비율. 딸기 크기 대비 오차(거리 ÷ √정답 마스크 면적)도 같이.
  - 수확 성공 = '수확' 결정 ∧ 정답 완숙 ∧ PP 보임(2) ∧ 크기 대비 오차 ≤ 0.2 (eval_e.py 와 같은 정의)
      성공률(수확 결정 중) = 성공 ÷ '수확' 결정(정답 완숙에 짝지어진 것) / 성공률(딸기 중) = 성공 ÷ 그 묶음 정답 완숙 딸기
  - 가림 묶음 (정답 기준): 딸기 테두리 점(bottom·left·right) 중 하나라도 보임(2)이 아님 = '몸통 가림'
                          PP 가 보임(2)이 아님 = '줄기 가림' / 둘 중 하나라도 = '가림 있음' / 둘 다 아님 = '가림 없음'
                          (줄기 가림 딸기는 정답 PP 가 없어 오차를 잴 수 없다 → 이 딸기를 '수확'하면 성공에 넣지 않는다 = eval_e 의 '위험')
  - 결정 분포: 정답 완숙마다 놓침 / 수확 / 나중에(가시율) / 보류(줄기) / 보류(숙도) / 기다림 / 무시
  - 95% 구간: 장면 단위 2000번 다시 뽑기 (시드 0)
"""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_depth_compare as DC  # noqa: E402
from tune_gate import iou_matrix, match  # noqa: E402

FX, FY, CX, CY = DC.FX, DC.FY, DC.CX, DC.CY
RUN = ROOT / "runs" / "w15_rgbd_e"
ROWS = RUN / "rows.jsonl"
OUT = ROOT / "results" / "week15" / "rgbd_e.json"
SUCC = 0.2


def gt(b):
    d = np.load(b + "_rdepth.npy").astype(np.float32) / 1000.0
    ok = (d > DC.LO) & (d < DC.HI)
    out = []
    for a in json.load(open(b + ".json"))["annotations"]:
        kp = a.get("keypoints")
        m = np.zeros(d.shape, np.uint8)
        for s in a.get("segmentation", []):
            p = np.array(s, np.float32).reshape(-1, 2)
            if len(p) >= 3:
                cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        m = m.astype(bool)
        if m.sum() < 300:
            continue
        e = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ok
        z = float(np.median(d[e])) if e.sum() >= 30 else None
        out.append(dict(cat=a.get("category_id"), mask=m, area=int(m.sum()), z=z, kp=kp))
    return d, ok, out


def depth_at(d, ok, x, y, zb):
    x, y = int(round(x)), int(round(y))
    w = d[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4]
    w = w[(w > DC.LO) & (w < DC.HI)]
    w = w[np.abs(w - zb) < 0.06]
    return float(np.median(w)) if len(w) >= 8 else None


def run():
    from modules import e_harvest as E
    RUN.mkdir(parents=True, exist_ok=True)
    done = set()
    if ROWS.exists():
        done = {json.loads(l)["scene"] for l in ROWS.open(encoding="utf-8")}
    pipe = E.HarvestPipeline()
    sc = DC.scenes()
    with ROWS.open("a", encoding="utf-8") as f:
        for i, b in enumerate(sc):
            name = Path(b).name
            if name in done:
                continue
            img = cv2.imread(b + "_rgb.png")
            dec, masks = pipe.decide(img)
            d, ok, G = gt(b)
            iou = iou_matrix(masks, [g["mask"] for g in G])
            mt = match([x.conf for x in dec], iou) if len(dec) else []
            berries = []
            for j, g in enumerate(G):
                if g["cat"] != 0 or not g["kp"]:
                    continue
                k = [q for q in range(len(dec)) if mt[q] == j]
                r = dict(gt=j, area=g["area"], z=g["z"], kp=g["kp"], found=bool(k))
                if k:
                    x = dec[k[0]]
                    r.update(decision=x.decision, reason=x.reason, stage=x.stage, vis=x.visibility, k0_conf=x.k0_conf,
                             k0=None if x.k0 is None else [float(v) for v in x.k0])
                    pp = g["kp"][0]
                    if x.k0 is not None and pp[2] == 2 and g["z"]:
                        dx, dy = x.k0[0] - pp[0], x.k0[1] - pp[1]
                        r["err_px"] = float(np.hypot(dx, dy))
                        r["err_norm"] = r["err_px"] / np.sqrt(g["area"])
                        r["err_cm_plane"] = 100 * float(np.hypot(dx * g["z"] / FX, dy * g["z"] / FY))
                        za, zb = depth_at(d, ok, x.k0[0], x.k0[1], g["z"]), depth_at(d, ok, pp[0], pp[1], g["z"])
                        if za and zb:
                            P = np.array([(x.k0[0] - CX) * za / FX, (x.k0[1] - CY) * za / FY, za])
                            Q = np.array([(pp[0] - CX) * zb / FX, (pp[1] - CY) * zb / FY, zb])
                            r["err_cm_3d"] = 100 * float(np.linalg.norm(P - Q))
                berries.append(r)
            f.write(json.dumps(dict(scene=name, n_det=len(dec), berries=berries), ensure_ascii=False) + "\n")
            f.flush()
            print(i, name, len(berries), flush=True)


def group(r):
    kp = r["kp"]
    body = any(k[2] != 2 for k in kp[2:5])
    stem = kp[0][2] != 2
    return body, stem


def summarize(scenes, sel):
    """scenes: 장면별 딸기 목록. sel(r) 로 고른 정답 완숙 딸기에 대한 지표."""
    B = [r for s in scenes for r in s if sel(r)]
    c = Counter("missed" if not r["found"] else (r["decision"] + ("_" + r["reason"] if r["decision"] == "hold" else "")) for r in B)
    hv = [r for r in B if r.get("decision") == "harvest"]
    ev = [r for r in hv if "err_cm_plane" in r]
    succ = [r for r in ev if r["err_norm"] <= SUCC]
    out = dict(n=len(B), decisions=dict(c), n_harvest=len(hv), n_harvest_pp_visible=len(ev), n_success=len(succ),
               success_of_harvest=len(succ) / max(len(hv), 1), success_of_berries=len(succ) / max(len(B), 1))
    if ev:
        p = np.array([r["err_cm_plane"] for r in ev])
        nm = np.array([r["err_norm"] for r in ev])
        out["cm_plane"] = dict(mean=float(p.mean()), median=float(np.median(p)), le1=float((p <= 1).mean()),
                               le2=float((p <= 2).mean()), le3=float((p <= 3).mean()), n=len(p))
        out["norm"] = dict(mean=float(nm.mean()), median=float(np.median(nm)), pck10=float((nm <= 0.1).mean()), n=len(nm))
        t = np.array([r["err_cm_3d"] for r in ev if "err_cm_3d" in r])
        if len(t):
            out["cm_3d"] = dict(mean=float(t.mean()), median=float(np.median(t)), le1=float((t <= 1).mean()),
                                le2=float((t <= 2).mean()), le3=float((t <= 3).mean()), n=len(t))
        out["depth_m_median"] = float(np.median([r["z"] for r in ev]))
    return out


def boot(scenes, sel, key, n=2000):
    rng = np.random.default_rng(0)
    v = []
    for _ in range(n):
        s = [scenes[i] for i in rng.integers(0, len(scenes), len(scenes))]
        v.append(key(summarize(s, sel)))
    v = [x for x in v if x is not None]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def score():
    S = [json.loads(l) for l in ROWS.open(encoding="utf-8")]
    sc = [s["berries"] for s in S]
    sels = {
        "all": lambda r: True,
        "no_occlusion": lambda r: not any(group(r)),
        "any_occluded": lambda r: any(group(r)),
        "body_occluded": lambda r: group(r)[0],
        "stem_occluded": lambda r: group(r)[1],
        "body_occluded_stem_visible": lambda r: group(r)[0] and not group(r)[1],
    }
    R = dict(n_scenes=len(S), groups={})
    for k, f in sels.items():
        m = summarize(sc, f)
        m["ci"] = dict(success_of_harvest=boot(sc, f, lambda x: x["success_of_harvest"] if x["n_harvest"] else None),
                       success_of_berries=boot(sc, f, lambda x: x["success_of_berries"] if x["n"] else None))
        if "cm_plane" in m:
            m["ci"]["cm_plane_mean"] = boot(sc, f, lambda x: x.get("cm_plane", {}).get("mean"))
        R["groups"][k] = m
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(R, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"run": run, "score": score}[sys.argv[1]]()
