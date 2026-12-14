"""15주차 최종 발표 10페이지(모듈 B 첫 장) 오른쪽 사진: 실제 모듈 A 마스크 + 모듈 B 판정.

테스트 사진 1681번 (완숙·부분숙·미숙이 한 장에 있고, 숙도 정답(AI 판정)과 B 판정이 모두 같은 사진).
이미 채점이 끝난 테스트 결과를 그림으로 보여 줄 뿐, 규칙·기준값은 바꾸지 않는다.

디자인 = 시연 영상과 같음 (eval/fig_style.py): 완숙 빨강, 부분숙·미숙 초록 (영상의 수확/기다림 색).
이름표 = B 의 실제 출력(단계 + 익은 색 비율).
출력: results/week15/b_result_1681.png (1600×1000, 슬라이드 사진 자리 비율 1.6:1)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from modules import b_ripeness as B  # noqa: E402
from modules import gate as G  # noqa: E402
from modules.e_harvest import A_WEIGHTS  # noqa: E402
import fig_style as S  # noqa: E402

IMG = ROOT / "dataset/StrawDI_Db1/test/img/1681.png"
OUT = ROOT / "results/week15/b_result_1681.png"
W, H = 1600, 1000
ZOOM = 0.78           # 사진 가로의 몇 배를 잘라 쓸지 (사진 자리가 작아 딸기를 크게)

STAGE = {"ripe": ("cut", "완숙"), "partial": ("wait", "부분숙"), "unripe": ("wait", "미숙"), "unknown": ("hold", "판단 불가")}


def main():
    img = cv2.imread(str(IMG))
    h0, w0 = img.shape[:2]
    res = YOLO(str(A_WEIGHTS)).predict(img, imgsz=1024, conf=0.05, retina_masks=True, verbose=False)[0]
    dets = []
    for m, c in zip(res.masks.data.cpu().numpy() > 0.5, res.boxes.conf.cpu().numpy()):
        if G.check(m, c).decision != "pass":
            continue
        r = B.judge(img, m)
        dets.append((m, r))
        print(f"conf {c:.2f}  {r.stage:8s} 익은 색 {r.ripe_ratio:.3f}  {r.reason}")

    # 딸기가 다 들어가는 1.6:1 자르기 (사진 가로의 ZOOM 배, 딸기 묶음 가운데. 이름표 자리만큼 아래로 내림)
    ys = np.concatenate([np.nonzero(m)[0] for m, _ in dets])
    xs = np.concatenate([np.nonzero(m)[1] for m, _ in dets])
    cw = int(round(w0 * ZOOM))
    ch = int(round(cw / (W / H)))
    x0 = int(np.clip((xs.min() + xs.max()) / 2 - cw / 2, 0, w0 - cw))
    y0 = int(np.clip((ys.min() + ys.max()) / 2 + 0.06 * ch - ch / 2, 0, h0 - ch))

    base = cv2.cvtColor(cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    items = []
    for m, r in dets:
        col, name = STAGE[r.stage]
        mm = cv2.resize(m[y0:y0 + ch, x0:x0 + cw].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        yy, xx = np.nonzero(mm)
        text = name if r.stage == "unknown" else f"{name} · 익은 색 {r.ripe_ratio * 100:.0f}%"
        items.append(dict(col=col, text=text, mask=mm, box=(xx.min(), yy.min(), xx.max(), yy.max()), k0=None))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(S.render(base, items)).save(OUT)
    print("saved", OUT, f"crop x {x0}~{x0 + cw} y {y0}~{y0 + ch} of {w0}x{h0}")


if __name__ == "__main__":
    main()
