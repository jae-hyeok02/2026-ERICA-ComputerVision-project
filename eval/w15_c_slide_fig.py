"""15주차 최종 발표 모듈 C 첫 장(14페이지) 오른쪽 사진: 실제 모듈 C 2단계 결과.

테스트 사진 2661번 — 앞쪽 완숙 1개는 줄기가 보이고(절단점 오차 0.04), 뒤쪽 3개는 줄기가 안 보여 보류.
사람 라벨과 모델 판정이 모두 같은 사진 (results/week12/c_test/per_instance.csv 에서 고름).
이미 채점이 끝난 테스트 결과를 그림으로 보여 줄 뿐, 모델·임계값은 바꾸지 않는다.

모델 = results/week12/c_train/final_model.json 그대로: k0_v2(전체 사진 1024, conf 0.25)로 딸기 찾기
→ 박스 위쪽 정사각형 크롭 384 → k0crop_v1 로 K0(절단점). K0 신뢰도 < 0.92 → '보류 · 줄기 안 보임', 아니면 '수확 n · 절단점'(시연 영상과 같은 이름표).
디자인 = 시연 영상과 같음 (eval/fig_style.py). 딸기 윤곽은 모듈 A 마스크(박스 IoU 가 가장 큰 것)로 그린다 — 그림용일 뿐 C 결과에는 영향 없음.
출력: results/week15/c_result_<번호>.png (1600×1000, 슬라이드 사진 자리 비율 1.6:1)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from modules import e_harvest as E  # noqa: E402
from modules import gate as G  # noqa: E402
import fig_style as S  # noqa: E402

NAME = sys.argv[1] if len(sys.argv) > 1 else "2661"
IMG = ROOT / f"dataset/StrawDI_Db1/test/img/{NAME}.png"
OUT = ROOT / f"results/week15/c_result_{NAME}.png"
DET = ROOT / "runs/pose/k0_v2/weights/best.pt"
W, H = 1600, 1000


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def main():
    final = json.loads((ROOT / "results/week12/c_train/final_model.json").read_text(encoding="utf-8"))
    thr = float(final["k0_conf_threshold"])
    cp = YOLO(str(ROOT / final["crop_pose_weights"]))
    img = cv2.imread(str(IMG))
    h0, w0 = img.shape[:2]

    ra = YOLO(str(E.A_WEIGHTS)).predict(img, imgsz=1024, conf=0.05, retina_masks=True, verbose=False)[0]
    amasks = [(m, b) for m, b, c in zip(ra.masks.data.cpu().numpy() > 0.5, ra.boxes.xyxy.cpu().numpy(),
                                        ra.boxes.conf.cpu().numpy()) if G.check(m, c).decision == "pass"]
    res = YOLO(str(DET)).predict(img, imgsz=1024, conf=0.25, verbose=False)[0]
    dets = []
    for b in res.boxes.xyxy.cpu().numpy():
        p = E.crop_pose_predict(cp, img, tuple(float(v) for v in b))
        j = max(range(len(amasks)), key=lambda k: iou(amasks[k][1], b), default=None)
        m = amasks[j][0] if j is not None and iou(amasks[j][1], b) >= 0.5 else None
        dets.append((b, p, m))
        print(f"box {b.round(0)}  K0 신뢰도 {p['k0_conf']:.3f}  → {'보임' if p['k0_conf'] >= thr else '안 보임 · 보류'}"
              f"  A 마스크 {'있음' if m is not None else '없음'}")

    # 1.6:1 자르기: 가로는 사진 전체, 세로는 찾은 딸기 박스 위아래 가운데 (넘치면 위아래를 똑같이 조금 자름)
    ch = int(round(w0 / (W / H)))
    top, bottom = min(b[1] for b, _, _ in dets), max(b[3] for b, _, _ in dets)
    y0 = int(np.clip((top + bottom) / 2 - ch / 2, 0, h0 - ch))
    s = W / w0
    base = cv2.cvtColor(cv2.resize(img[y0:y0 + ch], (W, H), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    T = lambda pt: (float(pt[0]) * s, (float(pt[1]) - y0) * s)  # noqa: E731

    items = []
    n_cut = 0
    for b, p, m in sorted(dets, key=lambda d: -d[1]["k0_conf"]):   # 수확 번호: 영상은 가시율 높은 순, 여기서는 D 없이 절단점 신뢰도 순

        mm = None if m is None else cv2.resize(m[y0:y0 + ch].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        box = (*T(b[:2]), *T(b[2:]))
        if p["k0_conf"] >= thr:
            n_cut += 1
            items.append(dict(col="cut", text=f"수확 {n_cut} · 절단점", mask=mm, box=box, k0=T(p["k0"])))
        else:
            items.append(dict(col="hold", text="보류 · 줄기 안 보임", mask=mm, box=box, k0=None))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(S.render(base, items)).save(OUT)
    print("saved", OUT, f"crop y {y0}~{y0 + ch} of {h0}")


if __name__ == "__main__":
    main()
