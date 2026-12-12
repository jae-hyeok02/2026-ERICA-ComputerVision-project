"""시연 영상 슬로우모션판 — 이미 만든 결과 영상(판단·이름표가 그려진 mp4)의 프레임을 그대로 쓰고 재생 속도만 늦춘다. 다시 추론하지 않는다.

  python eval/w14_slow_video.py --src runs/w14_demo/w14_demo.mp4 --out runs/w14_demo/w14_demo_slow --speed 0.5
  → <out>.mp4 (원본 크기, H.264, fps × speed) · <out>_960.gif (960×540, 초당 10장 재생)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--gif-width", type=int, default=960)
    ap.add_argument("--gif-fps", type=int, default=10)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.src)
    fps, W, H = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    out = Path(a.out)
    vw = cv2.VideoWriter(str(out.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"avc1"), fps * a.speed, (W, H))
    assert vw.isOpened(), "H.264 VideoWriter 를 열 수 없다 (같은 이름 파일이 열려 있으면 닫는다)"
    for f in frames:
        vw.write(f)
    vw.release()
    # GIF: 원본 시간으로 1/gif_fps × speed 초마다 한 장 → gif_fps 로 재생하면 speed 배속
    step = fps * a.speed / a.gif_fps
    idx = np.round(np.arange(0, len(frames), step)).astype(int)
    idx = idx[idx < len(frames)]
    gh = int(round(H * a.gif_width / W))
    gif = [Image.fromarray(cv2.cvtColor(cv2.resize(frames[i], (a.gif_width, gh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
           .convert("P", palette=Image.ADAPTIVE, colors=256) for i in idx]
    gif[0].save(out.parent / f"{out.name}_{a.gif_width}.gif", save_all=True, append_images=gif[1:], duration=int(1000 / a.gif_fps), loop=0, optimize=True)
    print(f"frames {len(frames)} → mp4 {len(frames) / (fps * a.speed):.1f}s, gif {len(gif)} frames {len(gif) / a.gif_fps:.1f}s")


if __name__ == "__main__":
    main()
