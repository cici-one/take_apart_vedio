# -*- coding: utf-8 -*-
"""
按“新题开始”自动分割老师讲题视频（语音触发 + 可选版面触发）
 语音：用 faster-whisper（Whisper 的 CTranslate2 版）检测“题目/第…题/下一题”等关键词
 版面：用 OCR 检测画面里出现的新题号（例如 “1.” “2.” “3.”），作为兜底
"""
import os
import re
import sys
import json
import time
import shutil
import subprocess
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import cv2

#  环境镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(Path.home()/".cache"/"huggingface"/"hub"))

# 语音识别 
from faster_whisper import WhisperModel

#  OCR兜底 
try:
    from paddleocr import PaddleOCR
    HAS_PADDLE = True
except Exception:
    HAS_PADDLE = False


# 配置 #
MODEL_SIZE = "Systran/faster-whisper-large-v3"

COMPUTE_TYPE = "float32" 
CPU_THREADS  = os.cpu_count() or 4

# 提示语
TASK_LANG = "zh"
PROMPT    = "这是化学试卷讲解。可能会出现：题目、第一题、第二题、下一题、答案、解析等说法。"

# 触发关键词
KEYWORDS  = [
    r"第\s*[一二三四五六七八九十百\d]+\s*题",
    r"下一题",
    r"看一下第\s*[一二三四五六七八九十百\d]+\s*题",
    r"我们看第\s*[一二三四五六七八九十百\d]+\s*题",
    r"下面(看|到)第\s*[一二三四五六七八九十百\d]+\s*题",
    r"解析第\s*[一二三四五六七八九十百\d]+\s*题",
    r"这(一)?题"
]
KEY_PAT = re.compile("|".join(KEYWORDS), re.I)

# OCR 兜底
ENABLE_OCR = True and HAS_PADDLE               
OCR_INTERVAL_SEC = 1.5                           
QUESTION_NUMBER_RE = re.compile(r"^\s*([1-9]\d?)\s*[\.、]\s*")  # 识别行首的 1. 2. 3.

# 分段最短时长
MIN_SEG_SECONDS = 15.0

# 输出目录
WORK_DIR = Path("_work_asr").absolute()
CLIPS_DIR = Path("clips").absolute()
WORK_DIR.mkdir(exist_ok=True, parents=True)
CLIPS_DIR.mkdir(exist_ok=True, parents=True)


#  工具函数 #
def run_ffmpeg(cmd: List[str]) -> None:
    print("> " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def extract_mono_wav(input_video: str, wav_path: Path, sr=16000) -> None:
    cmd = [
        "ffmpeg", "-y",
        "-i", input_video,
        "-ar", str(sr), "-ac", "1",
        str(wav_path)
    ]
    run_ffmpeg(cmd)


def hhmmss(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds - h*3600 - m*60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


@dataclass
class Cue:
    start: float
    end:   float
    text:  str


def transcribe(wav_path: Path) -> List[Cue]:
    """
    用 faster-whisper 逐句转写，返回 [Cue(start,end,text), ...]
    """
    print(f"加载 faster-whisper 模型: {MODEL_SIZE}")
    model = WhisperModel(
        MODEL_SIZE,
        device="cpu",
        compute_type=COMPUTE_TYPE,
        cpu_threads=CPU_THREADS
    )

    segs: List[Cue] = []
    segments, _ = model.transcribe(
        str(wav_path),
        task="transcribe",
        language=TASK_LANG,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=300),
        initial_prompt=PROMPT,
        condition_on_previous_text=False,
        beam_size=5
    )
    for seg in segments:
        segs.append(Cue(float(seg.start), float(seg.end), seg.text.strip()))
    print(f"识别完成，共 {len(segs)} 条语句")
    return segs


def find_audio_cues(segs: List[Cue], min_gap=1.2) -> List[float]:
    """
    根据关键词 + 句间静音，综合判断“新题开始”的时间点
    """
    hits: List[float] = []

    # 1) 关键词命中
    for s in segs:
        if KEY_PAT.search(s.text):
            hits.append(s.start)

    # 2) 长静音（句与句之间时间间隔较长），也可能是换题
    for i in range(1, len(segs)):
        gap = segs[i].start - segs[i-1].end
        if gap >= min_gap:
            # 取间隔中心稍往后一点
            hits.append(min(segs[i].start, segs[i-1].end + gap*0.6))

    # 去重 + 排序 + 相邻点合并
    hits = sorted(hits)
    merged: List[float] = []
    for t in hits:
        if not merged or abs(t - merged[-1]) > 3.0:
            merged.append(t)
    return merged


def ensure_monotonic(cues: List[float], total: float) -> List[Tuple[float, float]]:
    """
    把 cue 点转换成 [start, end) 片段，并剔除太短的
    """
    if not cues:
        return [(0.0, total)]

    times = [0.0] + [t for t in cues if 0.5 < t < total-0.5]
    times = sorted(set(times))
    spans: List[Tuple[float, float]] = []
    for i in range(len(times)):
        st = times[i]
        en = times[i+1] if i+1 < len(times) else total
        if en - st >= 1.0:
            spans.append((st, en))

    # 合并过短段
    merged: List[Tuple[float, float]] = []
    for st, en in spans:
        if not merged:
            merged.append((st, en))
        else:
            pst, pen = merged[-1]
            if (en - st) < MIN_SEG_SECONDS:
                merged[-1] = (pst, en)
            else:
                merged.append((st, en))
    return merged


def cut_video(input_video: str, spans: List[Tuple[float, float]]) -> None:
    """
    调用 ffmpeg 分割（复制编码），输出到 clips
    """
    print("开始切割，共 {} 段".format(len(spans)))
    for idx, (st, en) in enumerate(spans, start=1):
        out_name = f"Q{idx:02d}_{int(st)}-{int(en)}.mp4"
        out_path = CLIPS_DIR / out_name
        cmd = [
            "ffmpeg", "-y",
            "-i", input_video,
            "-ss", f"{st:.3f}",
            "-to", f"{en:.3f}",
            "-c", "copy",
            str(out_path)
        ]
        run_ffmpeg(cmd)
    print("完成！切好的视频在：", CLIPS_DIR)


# OCR 兜底  #
def ocr_find_numbers(video_path: str, fps_sample: float = None) -> List[Tuple[float, str]]:
    """
    以固定间隔做 OCR，返回 [(time_sec, '12'), ...] 的题号时间戳
    只有在 ENABLE_OCR=True 且安装了 paddleocr 才会生效
    """
    results: List[Tuple[float, str]] = []
    if not (ENABLE_OCR and HAS_PADDLE):
        return results

    print("启用 OCR 兜底（仅用于辅助触发）...")
    ocr = PaddleOCR(use_angle_cls=True, lang='ch', show_log=False)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    every = int(max(1, round((OCR_INTERVAL_SEC * fps))))
    idx = -1

    while True:
        idx += 1
        ok = cap.grab()
        if not ok:
            break
        if idx % every != 0:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue

        # 画面顶部1/5做 OCR（题号通常在顶端左侧）
        h, w = frame.shape[:2]
        roi = frame[0:int(h*0.22), 0:w]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # 增强
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)

        ocr_res = ocr.ocr(th, cls=True)
        t = idx / fps
        for line in ocr_res[0] if ocr_res else []:
            txt = line[1][0]
            m = QUESTION_NUMBER_RE.match(txt)
            if m:
                q = m.group(1)  # 题号
                results.append((t, q))

    cap.release()

    # 去重/去抖：同一题号近距离重复只留一个
    results.sort(key=lambda x: x[0])
    dedup: List[Tuple[float, str]] = []
    for t, q in results:
        if not dedup or (q != dedup[-1][1] or (t - dedup[-1][0]) > 3.0):
            dedup.append((t, q))
    return dedup


# 主流程 #
def main():
    if len(sys.argv) < 2:
        print("用法：python split_by_questions+.py <输入视频>")
        sys.exit(1)

    input_video = sys.argv[1]
    if not os.path.exists(input_video):
        print("找不到文件：", input_video)
        sys.exit(1)

    # 提取声音
    wav_path = WORK_DIR / (Path(input_video).stem + ".wav")
    extract_mono_wav(input_video, wav_path, sr=16000)

    # 语音识别
    segs = transcribe(wav_path)

    # 从语音里找“换题”触发点
    audio_cues = find_audio_cues(segs, min_gap=1.2)
    print("语音触发点（前 20 个）：", [round(t, 2) for t in audio_cues[:20]])

    total_duration = get_video_duration(input_video)

    # OCR 兜底：把检测到的新题号时间并进 cues
    if ENABLE_OCR and HAS_PADDLE:
        ocr_cues = [t for t, _ in ocr_find_numbers(input_video)]
        print("OCR 触发点（前 20 个）：", [round(t, 2) for t in ocr_cues[:20]])
        all_cues = sorted(set(audio_cues + ocr_cues))
    else:
        all_cues = audio_cues

    # 切段
    spans = ensure_monotonic(all_cues, total_duration)

    # 安全兜底：如果切段过少（比如 <3），直接按 90 秒/段粗切，避免只有几段
    if len(spans) < 3:
        print("触发点偏少，启用时长兜底分段（每段 ~90 秒）")
        spans = chunk_by_duration(total_duration, 90.0)

    # 切
    cut_video(input_video, spans)


def get_video_duration(video_path: str) -> float:
    """
    用 ffprobe 获取总时长
    """
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
        return float(out.strip())
    except Exception:
        # 兜底 opencv
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        cap.release()
        return float(total)


def chunk_by_duration(total: float, step: float) -> List[Tuple[float, float]]:
    spans = []
    st = 0.0
    while st < total:
        en = min(total, st + step)
        spans.append((st, en))
        st = en
    return spans


if __name__ == "__main__":
    main()
