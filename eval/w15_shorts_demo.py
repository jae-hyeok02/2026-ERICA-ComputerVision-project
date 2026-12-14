"""쇼츠 시연 영상 — 고른 쇼츠를 FFmpeg 로 잘라(컷 편집) → 수확 판단을 그린 영상(eval/w14_demo_video.py) → FFmpeg 로 느리게(기본 0.5배) → 이어 붙이기.

  python eval/w15_shorts_demo.py            # 입력 dataset/w15_shorts/hq/<id>.mp4 (1080×1920) → runs/w15_shorts/demo/

- 영상 고르기: eval/w15_shorts_screen.py (0.5초 간격 '수확' 판단 수) + 장면을 직접 보고 고름 → 잘 되는 장면을 고른 것이라 성능 근거가 아니다
- 출처: YouTube 채널 @semi_farm(새미골농원) 쇼츠. 학습에 쓰지 않은 영상. 영상 안 날짜 글씨는 원본에 있던 것
- 영상 안에는 딸기별 이름표만 (안내 띠·제목 없음 — 사용자 지시 2026-12-06)
"""
import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dataset" / "w15_shorts" / "hq"
OUT = ROOT / "runs" / "w15_shorts" / "demo"
FF = imageio_ffmpeg.get_ffmpeg_exe()
PY = sys.executable
SPEED = 0.5
CLIPS = [                      # (영상 id, 시작 초, 끝 초) — screen.json 의 best_window 를 보고 장면을 확인하고, 장면 전환(FFmpeg scene 0.25)에 맞춰 정함
    ("XPvknYcO94k", 2.5, 8.5),   # 손으로 받친 완숙 2개 + 잎 뒤에 가린 딸기('나중에')
    ("ne2d849nF-c", 10.1, 13.6), # 큰 완숙 1개 + 덜 익은 딸기 (10.03 장면 시작, 뒤쪽은 카메라가 흔들려 뺌)
    ("tWXAvyUxIgY", 17.4, 23.4), # 완숙 2개 + 덜 익은 딸기 여럿, 손에 든 딸기는 보류 (17.3 장면 시작)
]
# 뺀 영상: 9ovV1gLVcZg — 장갑 낀 손가락 위에 절단점이 찍히는 장면이 있음 (2026-12-12 확인)


def ff(*args):
    subprocess.run([FF, "-y", "-loglevel", "error", *args], check=True)


def main():
    (OUT / "cut").mkdir(parents=True, exist_ok=True)
    summary = []
    slows = []
    for vid, s, e in CLIPS:
        cut = OUT / "cut" / f"{vid}.mp4"
        ff("-ss", str(s), "-to", str(e), "-i", str(SRC / f"{vid}.mp4"), "-an", "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p", str(cut))
        demo = OUT / vid
        js = demo.with_suffix(".json")
        js.unlink(missing_ok=True)
        # 결과를 다 쓴 뒤 프로세스가 끝날 때 가끔 비정상 종료 코드(0xC0000005)가 나서, 종료 코드 대신 결과 파일로 확인한다
        subprocess.run([PY, str(ROOT / "eval" / "w14_demo_video.py"), "--source", str(cut), "--segments", f"0-{e - s}", "--out", str(demo),
                        "--title", vid, "--width", "0", "--gif-width", "540"])
        assert js.exists(), f"{vid}: 시연 영상 생성 실패"
        slow = OUT / f"{vid}_slow.mp4"
        ff("-i", str(demo.with_suffix(".mp4")), "-filter:v", f"setpts={1 / SPEED}*PTS", "-r", "30", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(slow))
        slows.append(slow)
        j = json.loads(demo.with_suffix(".json").read_text(encoding="utf-8"))
        summary.append(dict(id=vid, url=f"https://www.youtube.com/shorts/{vid}", cut=[s, e], tracks=j["tracks"], tracks_with_cut=j["tracks_with_cut"],
                            tracks_with_later=j["tracks_with_later"], model_ms_median=round(j["model_ms_median"], 1)))
    # 이어 붙이기 (모두 1080×1920 · 30fps)
    inp = sum((["-i", str(p)] for p in slows), [])
    flt = "".join(f"[{k}:v]" for k in range(len(slows))) + f"concat=n={len(slows)}:v=1:a=0[v]"
    allv = OUT / "shorts_demo_slow.mp4"
    ff(*inp, "-filter_complex", flt, "-map", "[v]", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(allv))
    ff("-i", str(allv), "-vf", "fps=10,scale=360:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
       str(OUT / "shorts_demo_slow_360.gif"))
    (OUT / "summary.json").write_text(json.dumps(dict(speed=SPEED, clips=summary), ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
