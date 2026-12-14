"""쇼츠 시연 영상(세로 1080×1920)을 발표용 16:9(1920×1080)로 바꾼다 — 다시 추론하지 않고 결과 영상을 변환만 한다.

  python eval/w15_shorts_169.py   # runs/w15_shorts/demo/shorts_demo_slow.mp4 → shorts_demo_slow_169.mp4 · _169_960.gif

- 가운데: 세로 영상을 높이 1080 에 맞춰 그대로 (608×1080, 잘라 내는 부분 없음)
- 양옆 빈 곳: 같은 영상을 화면 가득 키워 흐리게·어둡게 깐 배경 (글씨·띠는 넣지 않음 — 2026-12-06 사용자 지시)
- 이름표 글씨는 세로 영상 기준 크기라 16:9 화면에서는 원래의 약 0.56배로 보인다
"""
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "runs" / "w15_shorts" / "demo"
SRC = DEMO / "shorts_demo_slow.mp4"
OUT = DEMO / "shorts_demo_slow_169.mp4"
GIF = DEMO / "shorts_demo_slow_169_960.gif"
COPY = ROOT / "다운로드 필요 파일" / "쇼츠_시연영상"
FF = imageio_ffmpeg.get_ffmpeg_exe()

FILTER = ("[0:v]split[a][b];"
          "[a]scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,boxblur=40:2,eq=brightness=-0.18:saturation=0.8[bg];"
          "[b]scale=-2:1080:flags=lanczos[fg];"
          "[bg][fg]overlay=(W-w)/2:0,format=yuv420p[v]")


def ff(*args):
    subprocess.run([FF, "-y", "-loglevel", "error", *args], check=True)


def main():
    ff("-i", str(SRC), "-filter_complex", FILTER, "-map", "[v]", "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-r", "30", str(OUT))
    ff("-i", str(OUT), "-vf", "fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
       str(GIF))
    COPY.mkdir(parents=True, exist_ok=True)
    for p in (OUT, GIF):
        shutil.copy2(p, COPY / p.name)
        print(p, f"{p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
