"""모듈 E 수확/보류 판단 — A 분할 → A→B 거르기 → D 가시율 → B 숙도 → (완숙만) C 절단점 → 딸기마다 결정.

결정 (새 기준값을 만들지 않고, 앞 모듈에서 이미 정한 값만 쓴다)
  ignore  무시     : 거르기에서 버림 (신뢰도 < 0.37, 너무 작음, 모양 이상) — 딸기가 아니라고 봄
  later   나중에   : 가시율 < 65% (14주차 추가) — 많이 가려 있어 지금은 자르지 않고, 다른 딸기를 딴 뒤 다시 본다
  wait    기다림   : 숙도 미숙·부분숙 — 아직 따지 않음
  hold    보류     : 숙도 판단 불가(어두운 갈색·너무 작음) 또는 완숙인데 과경이 안 보임(크롭 pose K0 신뢰도 < 0.92)
                    → 로봇이 다른 각도에서 다시 본다 (영상이면 modules/view_fusion.py 로 여러 프레임 합침)
  harvest 수확     : 완숙이고 과경이 보임 → K0(절단점) 좌표를 넘긴다

기준값 출처
  - 거르기 신뢰도 0.37: results/week12/gate/conf_threshold.json (검증셋, eval/tune_gate.py)
  - 숙도 30/80%·색 정의: modules/b_ripeness.py (학습셋, eval/val_b.py)
  - 과경 안 보임 0.92, 크롭 pose 가중치: results/week12/c_train/final_model.json (검증셋, eval/val_c_stage2.py)
  - 크롭 박스: 모듈 C 최종 구성은 k0_v2(전체 사진 pose)로 딸기 박스를 찾지만, 여기서는 이미 모듈 A가 딸기를 찾았으므로
    **A 마스크의 박스**로 크롭한다 (검출기 하나로 끝냄). 크롭 pose는 정답 박스 ±8% 흔든 크롭으로 학습해 박스 출처에 덜 민감하다.
    검증셋에서 k0_v2 박스와 비교한 결과: results/week12/e_harvest/summary.md
  - 가시율(모듈 D, 14주차): 가시율 = A 마스크 면적 ÷ U-Net 으로 되살린 전체 면적 (runs/w13_amodal_net/all.pt, git 제외 —
    eval/w14_amodal_repro.py 로 다시 만든다, 합성 가림 IoU 0.935). 기준 65% = 학습 사진 완숙 후보 500개에서 F1 최대 구간 64~67% 의 가운데 (2026-12-12 사용자 결정, results/week14/summary.md 4-3).
    처음엔 Gené-Mola 외 2023 의 60% 를 그대로 썼다 — 65% 는 우리 데이터로 고른 값이라 성능을 낙관적으로 볼 수 있다 (고르지 않은 fold 에서는 60% 와 결과 같음).
    근거: docs/week14_visibility_precedents.md, results/week14/summary.md 4-2 (학습 사진 완숙 후보 500개: 위험 2개만 걸러 성공 손실 없음)
    12주차 '가시율 추정 오차가 커서 안 씀'은 타원 피팅(오차 0.12) 기준이었다. U-Net 은 합성 가림 오차 0.035
  - 순서(14주차): 수확할 딸기가 여럿이면 가시율이 높은 것부터 (harvest_order). HarvestPoint-ACT 2026 '가림 적은 것부터'와 같은 생각
  - vis_min=None 이면 가시율 단계를 끄고 12·13주차 구성 그대로 (eval/eval_e.py · eval/w13_cut_demo_video.py 는 기록 재현을 위해 끔)

사용
  python modules/e_harvest.py --source dataset/StrawDI_Db1/val/img/108.png --out results/week14/e_demo_108.jpg
  python modules/e_harvest.py --source ... --no-visibility        # 12·13주차 구성
"""
import argparse
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from modules import b_ripeness as B  # noqa: E402
from modules import gate as G  # noqa: E402
from make_k0_crops import crop_square, to_crop, to_orig, CROP_SIZE  # noqa: E402

A_WEIGHTS = ROOT / "runs" / "segment" / "strawdi_y11s_restore" / "weights" / "best.pt"
FINAL_C = ROOT / "results" / "week12" / "c_train" / "final_model.json"
A_IMGSZ = 1024
A_CONF_FLOOR = 0.05      # 예측은 낮게 받고, 실제 신뢰도 기준은 거르기(gate)가 적용
D_WEIGHTS = ROOT / "runs" / "w13_amodal_net" / "all.pt"
D_WIN = 2.0              # U-Net 입력 창 = 보이는 부분 박스 긴 변 × 2.0 (학습 표본으로 정한 값, results/week14/d_net_repro.json)
VIS_MIN = 0.65           # 가시율 기준 (우리 데이터 F1 최대 64~67%, 이전 0.6 = Gené-Mola 외 2023)


def load_c_config():
    cfg = json.loads(FINAL_C.read_text(encoding="utf-8"))
    return ROOT / cfg["crop_pose_weights"], float(cfg["k0_conf_threshold"])


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def mask_box(mask):
    ys, xs = np.nonzero(mask)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def crop_pose_predict(model, img, box):
    """eval/val_c_stage2.py 와 같은 방법: 박스 위쪽 정사각형 크롭 → 크롭 pose → 크롭 안 박스 중 목표 박스와 IoU 최대인 것의 점.
    반환 dict(k0, k0_conf, k1, k1_conf, crop_iou). 크롭에서 아무것도 못 찾으면 k0=None, k0_conf=0."""
    crop, geo = crop_square(img, box)
    res = model.predict(crop, imgsz=CROP_SIZE, conf=0.1, verbose=False)[0]
    tb = [*to_crop(box[:2], geo), *to_crop(box[2:], geo)]
    if res.boxes is None or not len(res.boxes):
        return dict(k0=None, k0_conf=0.0, k1=None, k1_conf=0.0, crop_iou=0.0)
    bx = res.boxes.xyxy.cpu().numpy()
    j = int(np.argmax([box_iou(b, tb) for b in bx]))
    kxy = res.keypoints.xy.cpu().numpy()[j]
    kc = res.keypoints.conf.cpu().numpy()[j]
    return dict(k0=np.array(to_orig(kxy[0], geo)), k0_conf=float(kc[0]), k1=np.array(to_orig(kxy[1], geo)),
                k1_conf=float(kc[1]), crop_iou=float(box_iou(bx[j], tb)))


@dataclass
class Decision:
    det: int                 # 모듈 A 예측 번호
    box: tuple
    conf: float
    gate: str                # pass / reject (hold 는 기본 꺼짐)
    gate_reason: str
    stage: str               # unripe / partial / ripe / unknown / "" (거르기에서 버림 · 가시율로 나중에)
    ripe_ratio: float
    decision: str            # ignore / later / wait / hold / harvest
    reason: str
    k0: tuple = None
    k0_conf: float = float("nan")
    k1: tuple = None
    visibility: float = float("nan")   # 가시율 (가시율 단계를 끄면 nan)
    order: int = -1                    # 수확 순서 (0 = 먼저, 수확 결정만)

    def as_dict(self):
        d = asdict(self)
        d.pop("box")
        d["box"] = [round(v, 1) for v in self.box]
        d["k0"] = None if self.k0 is None else [round(float(v), 1) for v in self.k0]
        d["k1"] = None if self.k1 is None else [round(float(v), 1) for v in self.k1]
        return d


def load_unet(weights=D_WEIGHTS):
    import torch
    sys.path.insert(0, str(ROOT / "eval"))
    import w13_amodal_net as AN
    if not Path(weights).exists():
        raise FileNotFoundError(f"모듈 D U-Net 가중치가 없다: {weights} — `python eval/w14_amodal_repro.py` 로 만들거나 vis_min=None(--no-visibility)으로 끈다")
    m = AN.net().cuda()
    m.load_state_dict(torch.load(weights, map_location="cuda"))
    m.eval()
    return m, AN


def visibility(unet, AN, masks):
    """보이는 마스크 목록 → 가시율 목록 (보이는 면적 ÷ U-Net 으로 되살린 전체 면적)."""
    if not masks:
        return []
    full = AN.predict(unet, masks, D_WIN)
    return [float(v.sum() / max(f.sum(), 1)) for v, f in zip(masks, full)]


def harvest_order(decisions):
    """수확 결정만 가시율 높은 순으로 order 0, 1, 2 … 를 매긴다 (가시율이 없으면 K0 신뢰도 순)."""
    hv = [d for d in decisions if d.decision == "harvest"]
    hv.sort(key=lambda d: (-(d.visibility if d.visibility == d.visibility else -1.0), -d.k0_conf))
    for i, d in enumerate(hv):
        d.order = i
    return hv


class HarvestPipeline:
    def __init__(self, a_weights=A_WEIGHTS, crop_pose_weights=None, conf_min=None, k0_thr=None, imgsz=A_IMGSZ, vis_min=VIS_MIN):
        from ultralytics import YOLO
        cp_w, thr = load_c_config()
        self.a = YOLO(str(a_weights))
        self.cp = YOLO(str(crop_pose_weights or cp_w))
        self.conf_min = G.load_conf_threshold() if conf_min is None else conf_min
        self.k0_thr = thr if k0_thr is None else k0_thr
        self.imgsz = imgsz
        self.vis_min = vis_min
        self.unet, self.AN = load_unet() if vis_min is not None else (None, None)

    def predict_a(self, img):
        res = self.a.predict(img, imgsz=self.imgsz, conf=A_CONF_FLOOR, retina_masks=True, verbose=False)[0]
        if res.masks is None:
            return [], []
        return [m.astype(bool) for m in res.masks.data.cpu().numpy()], res.boxes.conf.cpu().numpy().tolist()

    def decide(self, img, masks=None, confs=None):
        """img: BGR. masks/confs 를 주면 모듈 A 예측을 건너뛴다. 반환: (Decision 목록, 마스크 목록)."""
        if masks is None:
            masks, confs = self.predict_a(img)
        gates = [G.check(m, c, conf_min=self.conf_min) for m, c in zip(masks, confs)]
        vis = [float("nan")] * len(masks)
        if self.vis_min is not None:                    # 거르기를 통과한 딸기만 가시율 계산 (한 번에 묶어서)
            idx = [k for k, g in enumerate(gates) if g.decision == "pass" and masks[k].any()]
            for k, v in zip(idx, visibility(self.unet, self.AN, [masks[k] for k in idx])):
                vis[k] = v
        out = []
        for k, (m, c) in enumerate(zip(masks, confs)):
            g = gates[k]
            box = mask_box(m) if m.any() else (0.0, 0.0, 0.0, 0.0)
            base = dict(det=k, box=box, conf=float(c), gate=g.decision, gate_reason=g.reason, visibility=vis[k])
            if g.decision != "pass":
                out.append(Decision(**base, stage="", ripe_ratio=float("nan"),
                                    decision="ignore" if g.decision == "reject" else "hold", reason=g.reason))
                continue
            if self.vis_min is not None and vis[k] < self.vis_min:
                out.append(Decision(**base, stage="", ripe_ratio=float("nan"), decision="later", reason="low_visibility"))
                continue
            r = B.judge(img, m)
            base.update(stage=r.stage, ripe_ratio=r.ripe_ratio)
            if r.stage == "unknown":
                out.append(Decision(**base, decision="hold", reason="ripeness_" + r.reason))
            elif r.stage != "ripe":
                out.append(Decision(**base, decision="wait", reason=r.stage))
            else:
                p = crop_pose_predict(self.cp, img, box)
                k0 = None if p["k0"] is None else tuple(p["k0"])
                k1 = None if p["k1"] is None else tuple(p["k1"])
                if p["k0"] is None or p["k0_conf"] < self.k0_thr:
                    out.append(Decision(**base, decision="hold", reason="stem_hidden", k0=k0, k0_conf=p["k0_conf"], k1=k1))
                else:
                    out.append(Decision(**base, decision="harvest", reason="", k0=k0, k0_conf=p["k0_conf"], k1=k1))
        harvest_order(out)
        return out, masks


COLORS = {"harvest": (61, 38, 215), "hold": (0, 165, 255), "wait": (50, 125, 46), "ignore": (150, 150, 150), "later": (180, 105, 255)}
LABEL = {"harvest": "HARVEST", "hold": "HOLD", "wait": "WAIT", "ignore": "", "later": "LATER"}


def draw(img, decisions, masks):
    vis = img.copy()
    over = img.copy()
    for d, m in zip(decisions, masks):
        if d.decision == "ignore":
            continue
        over[m] = COLORS[d.decision]
    vis = cv2.addWeighted(over, 0.35, vis, 0.65, 0)
    for d, m in zip(decisions, masks):
        if d.decision == "ignore":
            continue
        x1, y1, x2, y2 = (int(v) for v in d.box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), COLORS[d.decision], 2)
        txt = LABEL[d.decision] + ("" if d.decision != "hold" else f" {d.reason.replace('ripeness_', '')}")
        if d.decision == "harvest" and d.order >= 0:
            txt += f" #{d.order + 1}"
        if d.decision == "later":
            txt += f" vis {d.visibility * 100:.0f}%"
        cv2.putText(vis, txt, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, txt, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        if d.decision == "harvest" and d.k0 is not None:
            p = tuple(int(round(v)) for v in d.k0)
            cv2.drawMarker(vis, p, (255, 255, 255), cv2.MARKER_TILTED_CROSS, 16, 4)
            cv2.drawMarker(vis, p, COLORS["harvest"], cv2.MARKER_TILTED_CROSS, 16, 2)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="사진 파일")
    ap.add_argument("--out", help="결과 그림 경로 (.jpg)")
    ap.add_argument("--no-visibility", action="store_true", help="가시율 단계를 끔 (12·13주차 구성)")
    a = ap.parse_args()
    img = cv2.imread(a.source)
    pipe = HarvestPipeline(vis_min=None if a.no_visibility else VIS_MIN)
    decs, masks = pipe.decide(img)
    sys.stdout.reconfigure(encoding="utf-8")
    for d in decs:
        if d.decision != "ignore":
            print(json.dumps(d.as_dict(), ensure_ascii=False, default=float))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.out, draw(img, decs, masks))
        print("->", a.out)


if __name__ == "__main__":
    main()
