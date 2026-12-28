#!/usr/bin/env python3
"""单文件音频检查：RMS、数字削波、通道及无声通道候选。

用法：
  python3 audio_check.py song.wav
  python3 audio_check.py capture_0000.flac --t1-r
  python3 audio_check.py playback.pcm --pcm-rate 16000 --pcm-channels 1

依赖：Python 3、NumPy、FFmpeg（含 ffprobe）。
每次运行都会在音频同目录生成“音频名_音频检测.txt”，列出全部问题区间。
只评价文件数据，不判断机器人物理音响。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

try:
    import numpy as np
except ImportError:
    print("缺少 NumPy，可执行：sudo apt install -y python3-numpy", file=sys.stderr)
    raise SystemExit(1)


@dataclass
class RunTracker:
    """跨数据块记录 True 的连续区间。"""

    min_len: int
    merge_gap: int = 0
    pending_len: int = 0
    pending_start: int = 0
    max_len: int = 0
    run_count: int = 0
    qualified_samples: int = 0
    events: list[tuple[int, int]] = field(default_factory=list)
    raw_events: list[tuple[int, int]] = field(default_factory=list)

    def _record(self, start: int, end: int) -> None:
        length = end - start
        self.max_len = max(self.max_len, length)
        if length < self.min_len:
            return
        self.run_count += 1
        self.qualified_samples += length
        self.raw_events.append((start, end))
        if self.merge_gap and self.events and start - self.events[-1][1] <= self.merge_gap:
            self.events[-1] = (self.events[-1][0], end)
        else:
            self.events.append((start, end))

    def process(self, mask: np.ndarray, offset: int) -> None:
        n = len(mask)
        if n == 0:
            return
        pos = 0
        if self.pending_len:
            while pos < n and bool(mask[pos]):
                pos += 1
            if pos == n:
                self.pending_len += n
                self.max_len = max(self.max_len, self.pending_len)
                return
            self._record(self.pending_start, offset + pos)
            self.pending_len = 0

        segment = mask[pos:]
        changes = np.diff(np.concatenate(([0], segment.astype(np.int8), [0])))
        starts = np.flatnonzero(changes == 1) + pos
        ends = np.flatnonzero(changes == -1) + pos
        for start, end in zip(starts, ends):
            if end == n:
                self.pending_len = end - start
                self.pending_start = offset + start
                self.max_len = max(self.max_len, self.pending_len)
            else:
                self._record(offset + start, offset + end)

    def finish(self, total_frames: int) -> None:
        if self.pending_len:
            self._record(self.pending_start, total_frames)
            self.pending_len = 0


def dbfs(value):
    result = 20 * np.log10(np.maximum(np.asarray(value), 1e-12))
    return float(result) if result.ndim == 0 else result


def fmt_db(value: float) -> str:
    return f"{value:.2f}"


def fmt_seconds(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def fmt_intervals(events: list[tuple[int, int]], rate: int, limit: int = 5) -> str:
    if not events:
        return "无"
    text = "; ".join(f"{fmt_seconds(start / rate)}～{fmt_seconds(end / rate)}s" for start, end in events[:limit])
    if len(events) > limit:
        text += " …"
    return text


def merge_low_windows(low_db: np.ndarray, threshold: float, window_s: float) -> list[tuple[float, float]]:
    mask = low_db < threshold
    if not len(mask):
        return []
    changes = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return [(float(start * window_s), float(end * window_s)) for start, end in zip(starts, ends)]


def probe_file(path: Path) -> tuple[int, int]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=sample_rate,channels", "-of", "json", str(path)],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe 无法读取文件：{result.stderr.strip()}")
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise RuntimeError("没有找到音频流")
    stream = streams[0]
    return int(stream["sample_rate"]), int(stream["channels"])


def channel_names(count: int, t1_r: bool) -> list[str]:
    if t1_r:
        if count != 8:
            raise ValueError(f"--t1-r 要求 8 通道，当前文件是 {count} 通道")
        return [f"麦克风{i}" for i in range(6)] + ["参考回采0", "参考回采1"]
    if count == 1:
        return ["单声道"]
    if count == 2:
        return ["左声道", "右声道"]
    return [f"通道{i}" for i in range(count)]


def open_pcm(path: Path, rate: int, channels: int, raw_pcm: bool, start_s: float, duration_s: float | None):
    if raw_pcm:
        stream = path.open("rb")
        stream.seek(int(round(start_s * rate)) * channels * 2)
        return stream, None
    command = ["ffmpeg", "-v", "error"]
    if start_s > 0:
        command += ["-ss", str(start_s)]
    command += ["-i", str(path), "-map", "0:a:0"]
    if duration_s is not None:
        command += ["-t", str(duration_s)]
    command += ["-acodec", "pcm_s16le", "-f", "s16le", "pipe:1"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return process.stdout, process


def analyze(path: Path, rate: int, channels: int, window_s: float, raw_pcm: bool,
            start_s: float = 0, duration_s: float | None = None):
    names_count = channels
    sums = np.zeros(names_count, dtype=np.float64)
    peaks = np.zeros(names_count, dtype=np.int32)
    clip_samples = np.zeros(names_count, dtype=np.int64)
    window_rms: list[np.ndarray] = []
    zero_trackers = [RunTracker(max(1, int(round(ARGS.zero_seconds * rate)))) for _ in range(channels)]
    clip_trackers = [RunTracker(3, merge_gap=max(1, int(round(0.1 * rate)))) for _ in range(channels)]
    total_frames = 0
    frames_per_block = max(1, int(round(rate * window_s)))
    bytes_per_block = frames_per_block * channels * 2
    stream, process = open_pcm(path, rate, channels, raw_pcm, start_s, duration_s)
    remaining_frames = int(round(duration_s * rate)) if raw_pcm and duration_s is not None else None

    try:
        while True:
            read_bytes = bytes_per_block
            if remaining_frames is not None:
                if remaining_frames <= 0:
                    break
                read_bytes = min(read_bytes, remaining_frames * channels * 2)
            data = stream.read(read_bytes)
            if not data:
                break
            usable = len(data) - (len(data) % (channels * 2))
            if usable == 0:
                break
            x = np.frombuffer(data[:usable], dtype="<i2").reshape(-1, channels)
            n = len(x)
            f = x.astype(np.float64) / 32768.0
            sums += np.sum(f * f, axis=0)
            peaks = np.maximum(peaks, np.max(np.abs(x.astype(np.int32)), axis=0))
            full = np.abs(x.astype(np.int32)) >= 32767
            clip_samples += np.sum(full, axis=0)
            window_rms.append(np.sqrt(np.mean(f * f, axis=0)))
            zeros = x == 0
            for ch in range(channels):
                zero_trackers[ch].process(zeros[:, ch], total_frames)
                clip_trackers[ch].process(full[:, ch], total_frames)
            total_frames += n
            if remaining_frames is not None:
                remaining_frames -= n
    finally:
        stream.close()
    if process is not None:
        error = process.stderr.read().decode("utf-8", errors="replace").strip()
        code = process.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg 解码失败：{error}")
    if total_frames == 0:
        raise RuntimeError("文件中没有可分析的音频采样")
    for ch in range(channels):
        zero_trackers[ch].finish(total_frames)
        clip_trackers[ch].finish(total_frames)

    rms_windows = np.asarray(window_rms)
    return {
        "rate": rate,
        "channels": channels,
        "frames": total_frames,
        "duration": total_frames / rate,
        "global_rms_db": dbfs(np.sqrt(sums / total_frames)),
        "window_rms_db": dbfs(rms_windows),
        "peaks": peaks,
        "clip_samples": clip_samples,
        "zero_trackers": zero_trackers,
        "clip_trackers": clip_trackers,
    }


# ---------- 文件夹逐首模式：对齐、事件、切片与汇总（不影响默认单文件分析） ----------

CHANNEL_CSV_FIELDS = [
    "文件", "通道", "分析起点（录音秒）", "分析时长（秒）", "整体RMS平均电平（dBFS）",
    "窗口最小RMS电平（dBFS）", "窗口最大RMS电平（dBFS）", "峰值电平（dBFS）",
    "低音量区间数", "数字静音段数", "最长数字静音（秒）", "满幅采样点数",
    "数字削波原始段数", "数字削波合并区域数",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_bom_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except (ValueError, OSError):
        return str(path.resolve())


def decode_full_audio(path: Path, channels: int = 8) -> np.ndarray:
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
        "-acodec", "pcm_s16le", "-f", "s16le", "pipe:1",
    ])
    usable = len(data) - len(data) % (channels * 2)
    if usable == 0:
        raise RuntimeError("录音没有可解码采样")
    return np.frombuffer(data[:usable], dtype="<i2").reshape(-1, channels).copy()


def rms_envelope(x: np.ndarray, frame: int = 160) -> np.ndarray:
    count = len(x) // frame
    if count == 0:
        return np.asarray([])
    y = x[:count * frame].reshape(count, frame)
    return np.sqrt(np.mean(y * y, axis=1) + 1e-20)


def sliding_denominator(search: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    sum_sq = np.concatenate(([0.0], np.cumsum(search * search)))
    sums = np.concatenate(([0.0], np.cumsum(search)))
    ss = sum_sq[width:] - sum_sq[:-width]
    s = sums[width:] - sums[:-width]
    variance = np.maximum(ss - s * s / width, 1e-20)
    return variance, s


def fft_valid_correlation(search: np.ndarray, template_zero_mean: np.ndarray) -> np.ndarray:
    """与 fftconvolve(search, template[::-1], 'valid') 等价，仅依赖 NumPy。"""
    valid_len = len(search) - len(template_zero_mean) + 1
    if valid_len <= 0:
        return np.asarray([])
    size = 1 << ((len(search) + len(template_zero_mean) - 2).bit_length())
    spectrum = np.fft.rfft(search, size) * np.fft.rfft(template_zero_mean[::-1], size)
    full = np.fft.irfft(spectrum, size)
    start = len(template_zero_mean) - 1
    return full[start:start + valid_len]


def normalized_valid_correlation(search: np.ndarray, template: np.ndarray) -> np.ndarray:
    if len(template) == 0 or len(search) < len(template):
        return np.asarray([])
    centered = template - np.mean(template)
    norm = np.linalg.norm(centered)
    if norm < 1e-12:
        return np.asarray([])
    corr = fft_valid_correlation(search, centered)
    variance, _ = sliding_denominator(search, len(template))
    return corr / (np.sqrt(variance) * norm + 1e-20)


def coarse_envelope_alignment(pcm: np.ndarray, reference: np.ndarray, rate: int) -> tuple[float, float]:
    frame = max(1, int(round(rate * 0.01)))
    p = rms_envelope(pcm, frame)
    r = rms_envelope(reference, frame)
    if len(p) < 10 or len(r) < len(p):
        raise RuntimeError("录音长度不足以进行包络对齐")
    centered = p - np.mean(p)
    norm = np.linalg.norm(centered)
    if norm < 1e-12:
        raise RuntimeError("PCM 包络无有效变化")
    # 包络只有约 100 点/秒，直接 valid 相关足够快且无需额外依赖。
    corr = np.correlate(r, centered, mode="valid")
    variance, _ = sliding_denominator(r, len(p))
    ncc = corr / (np.sqrt(variance) * norm + 1e-20)
    index = int(np.argmax(ncc))
    return index * frame / rate, float(ncc[index])


def refine_global_waveform(pcm: np.ndarray, reference: np.ndarray, rate: int,
                           center_s: float, jitter_s: float = 0.1) -> tuple[float, float]:
    start = max(0, int(round((center_s - jitter_s) * rate)))
    end = min(len(reference), int(round((center_s + jitter_s) * rate)) + len(pcm))
    search = reference[start:end]
    ncc = normalized_valid_correlation(search, pcm)
    if not len(ncc):
        raise RuntimeError("波形精对齐搜索范围不足")
    index = int(np.argmax(ncc))
    return (start + index) / rate, float(ncc[index])


def refine_local_waveform(pcm: np.ndarray, reference: np.ndarray, rate: int,
                          center_s: float, anchor_s: float, duration_s: float,
                          jitter_s: float = 0.06) -> tuple[float, float]:
    first = int(round(anchor_s * rate))
    width = min(int(round(duration_s * rate)), len(pcm) - first)
    template = pcm[first:first + width]
    search_start = max(0, int(round((center_s + anchor_s - jitter_s) * rate)))
    search_end = min(len(reference), int(round((center_s + anchor_s + duration_s + jitter_s) * rate)))
    ncc = normalized_valid_correlation(reference[search_start:search_end], template)
    if not len(ncc):
        raise RuntimeError("局部波形对齐搜索范围不足")
    index = int(np.argmax(ncc))
    return (search_start + index) / rate - anchor_s, float(ncc[index])


def align_recording(pcm_i16: np.ndarray, recording_i16: np.ndarray, rate: int,
                    nominal_start: float, max_drift_s: float) -> dict:
    result = {
        "对齐状态": "对齐失败", "完整性状态": "未知", "实际素材起点（录音秒）": None,
        "相对名义起点延迟（秒）": None, "末段偏移（录音秒）": None,
        "时钟漂移（秒）": None, "时钟漂移（ppm）": None, "对齐置信度": 0.0,
        "锚点": [], "原因": [],
    }
    if recording_i16.ndim != 2 or recording_i16.shape[1] != 8:
        result["原因"].append("录音不是8通道")
        return result
    pcm_duration = len(pcm_i16) / rate
    record_duration = len(recording_i16) / rate
    result["PCM时长（秒）"] = pcm_duration
    result["录音时长（秒）"] = record_duration
    if pcm_duration <= 0 or record_duration + 1e-6 < pcm_duration:
        result["完整性状态"] = "采集不完整"
        result["原因"].append("录音总时长小于PCM时长")
        return result
    pcm = pcm_i16.astype(np.float64) / 32768.0
    ref0 = recording_i16[:, 6].astype(np.float64) / 32768.0
    ref1 = recording_i16[:, 7].astype(np.float64) / 32768.0
    if np.max(np.abs(ref0)) < 1e-5:
        result["原因"].append("参考回采0无效")
        return result
    try:
        coarse_s, envelope_conf = coarse_envelope_alignment(pcm, ref0, rate)
        actual_start, global_conf = refine_global_waveform(pcm, ref0, rate, coarse_s)
        ref1_start, ref1_conf = refine_global_waveform(pcm, ref1, rate, coarse_s)
        segment = min(10.0, pcm_duration / 3)
        if segment <= 0.05:
            raise RuntimeError("PCM太短，无法执行三锚点对齐")
        anchors = [0.0, (pcm_duration - segment) / 2, pcm_duration - segment]
        points = []
        for name, anchor in zip(["开头", "中间", "末尾"], anchors):
            offset, confidence = refine_local_waveform(pcm, ref0, rate, actual_start, anchor, segment)
            points.append({"位置": name, "歌曲锚点（秒）": anchor, "偏移（录音秒）": offset,
                           "波形相关系数": confidence})
        offsets = np.array([p["偏移（录音秒）"] for p in points])
        anchor_array = np.array(anchors)
        slope, intercept = np.polyfit(anchor_array, offsets, 1)
        end_estimate = intercept + slope * pcm_duration
        residuals = np.abs(offsets - (intercept + slope * anchor_array))
        drift_s = slope * pcm_duration
        confidence = max(0.0, min(1.0, envelope_conf, global_conf / 0.4,
                                  ref1_conf / 0.4, min(p["波形相关系数"] for p in points) / 0.4))
        result.update({
            "实际素材起点（录音秒）": actual_start,
            "相对名义起点延迟（秒）": actual_start - nominal_start,
            "末段偏移（录音秒）": end_estimate,
            "时钟漂移（秒）": drift_s,
            "时钟漂移（ppm）": slope * 1e6,
            "对齐置信度": confidence,
            "包络相关系数": envelope_conf,
            "全局波形相关系数": global_conf,
            "参考回采1起点（录音秒）": ref1_start,
            "参考回采1波形相关系数": ref1_conf,
            "锚点": points,
        })
        reasons = []
        if envelope_conf < 0.45:
            reasons.append(f"包络相关性不足:{envelope_conf:.3f}")
        if global_conf < 0.12:
            reasons.append(f"全局波形相关性不足:{global_conf:.3f}")
        if min(p["波形相关系数"] for p in points) < 0.15:
            reasons.append("局部波形相关性不足")
        if ref1_conf < 0.12 or abs(ref1_start - actual_start) > 0.03:
            reasons.append("参考回采1交叉检查不一致")
        if np.max(residuals) > 0.03:
            reasons.append(f"三锚点非线性残差过大:{np.max(residuals):.4f}s")
        if abs(drift_s) > max_drift_s:
            reasons.append(f"时钟漂移超过限制:{drift_s:.4f}s")
        coverage_end = max(actual_start, end_estimate) + pcm_duration
        result["预计素材结束（录音秒）"] = coverage_end
        if actual_start < -0.001 or coverage_end > record_duration + 0.02:
            result["完整性状态"] = "采集不完整"
            reasons.append("录音末尾未覆盖完整PCM")
        else:
            result["完整性状态"] = "完整"
        result["原因"] = reasons
        if not reasons:
            result["对齐状态"] = "对齐成功"
        return result
    except Exception as exc:
        result["原因"].append(str(exc))
        return result


def build_channel_rows(result: dict, names: list[str], rate: int, file_name: str,
                       analysis_start: float) -> list[dict]:
    rows = []
    for ch, name in enumerate(names):
        windows = result["window_rms_db"][:, ch]
        zero = result["zero_trackers"][ch]
        clip = result["clip_trackers"][ch]
        low = merge_low_windows(windows, ARGS.silence_db, ARGS.window)
        rows.append({
            "文件": file_name,
            "通道": name,
            "分析起点（录音秒）": round(analysis_start, 6),
            "分析时长（秒）": round(result["duration"], 6),
            "整体RMS平均电平（dBFS）": round(float(result["global_rms_db"][ch]), 6),
            "窗口最小RMS电平（dBFS）": round(float(windows.min()), 6),
            "窗口最大RMS电平（dBFS）": round(float(windows.max()), 6),
            "峰值电平（dBFS）": round(dbfs(float(result["peaks"][ch] / 32768.0)), 6),
            "低音量区间数": len(low),
            "数字静音段数": zero.run_count,
            "最长数字静音（秒）": round(zero.max_len / rate, 6),
            "满幅采样点数": int(result["clip_samples"][ch]),
            "数字削波原始段数": clip.run_count,
            "数字削波合并区域数": len(clip.events),
        })
    return rows


def reference_has_playback(result: dict, start_s: float, end_s: float, channel: int) -> bool:
    reference_channel = 7 if channel == 6 else 6
    windows = result["window_rms_db"][:, reference_channel]
    first = max(0, int(start_s / ARGS.window))
    last = min(len(windows), int(np.ceil(end_s / ARGS.window)))
    if last <= first:
        return False
    active = windows[first:last] > ARGS.silence_db
    return bool(np.mean(active) >= 0.5)


def build_events(result: dict, names: list[str], rate: int, actual_start: float,
                 keep_zero_s: float, keep_clip_ms: float) -> list[dict]:
    raw = []
    severe_clip_frames = max(3, int(round(rate * keep_clip_ms / 1000)))
    for ch, name in enumerate(names):
        windows = result["window_rms_db"][:, ch]
        for start, end in merge_low_windows(windows, ARGS.silence_db, ARGS.window):
            raw.append({"异常类型": "低音量", "通道索引": [ch], "涉及通道": [name],
                        "歌曲开始（秒）": start, "歌曲结束（秒）": min(end, result["duration"]),
                        "是否严重": False, "严重原因": []})
        zero = result["zero_trackers"][ch]
        for start, end in zero.events:
            s, e = float(start) / rate, float(end) / rate
            severe = bool(e - s >= keep_zero_s and reference_has_playback(result, s, e, ch))
            raw.append({"异常类型": "数字静音", "通道索引": [ch], "涉及通道": [name],
                        "歌曲开始（秒）": s, "歌曲结束（秒）": e, "是否严重": severe,
                        "严重原因": [f"连续数字零≥{keep_zero_s:g}s且参考回采有播放信号"] if severe else []})
        clip = result["clip_trackers"][ch]
        for start, end in clip.events:
            severe_runs = [(s, e) for s, e in clip.raw_events
                           if e - s >= severe_clip_frames and s < end and e > start]
            severe = bool(severe_runs)
            raw.append({"异常类型": "数字削波", "通道索引": [ch], "涉及通道": [name],
                        "歌曲开始（秒）": float(start) / rate, "歌曲结束（秒）": float(end) / rate,
                        "是否严重": severe,
                        "严重原因": [f"连续满幅≥{keep_clip_ms:g}ms"] if severe else []})
        if float(result["global_rms_db"][ch]) < ARGS.silence_db:
            raw.append({"异常类型": "整首无声", "通道索引": [ch], "涉及通道": [name],
                        "歌曲开始（秒）": 0.0, "歌曲结束（秒）": result["duration"],
                        "是否严重": True, "严重原因": ["整首RMS低于低音量阈值"]})
    # 先在同通道内吸收子事件，再跨通道合并，避免同一段静音重复计数。
    absorbed = set()

    def overlaps(left: dict, right: dict) -> bool:
        return (set(left["通道索引"]) & set(right["通道索引"]) and
                left["歌曲开始（秒）"] < right["歌曲结束（秒）"] + 1e-9 and
                right["歌曲开始（秒）"] < left["歌曲结束（秒）"] + 1e-9)

    def absorb(parent: dict, child: dict, reason: str) -> None:
        parent.setdefault("包含异常类型", [parent["异常类型"]])
        parent["包含异常类型"] = sorted(set(parent["包含异常类型"] + child.get("包含异常类型", [child["异常类型"]])))
        parent.setdefault("吸收说明", [])
        parent["吸收说明"].append(
            f"{reason}：{child['异常类型']}，通道={','.join(child['涉及通道'])}，"
            f"歌曲{child['歌曲开始（秒）']:.6f}～{child['歌曲结束（秒）']:.6f}s")
        parent["吸收说明"] = sorted(set(parent["吸收说明"] + child.get("吸收说明", [])))
        absorbed.add(id(child))

    for zero_event in [e for e in raw if e["异常类型"] == "数字静音"]:
        for low_event in [e for e in raw if e["异常类型"] == "低音量" and id(e) not in absorbed]:
            if overlaps(zero_event, low_event):
                absorb(zero_event, low_event, "数字静音吸收同通道重叠低音量")
    for silent_event in [e for e in raw if e["异常类型"] == "整首无声"]:
        for child in [e for e in raw if e["异常类型"] in ["低音量", "数字静音"] and id(e) not in absorbed]:
            if overlaps(silent_event, child):
                absorb(silent_event, child, "整首无声吸收通道内部子事件")
    raw = [e for e in raw if id(e) not in absorbed]
    for event in raw:
        event.setdefault("包含异常类型", [event["异常类型"]])
        event.setdefault("吸收说明", [])
    raw.sort(key=lambda e: (e["异常类型"], e["歌曲开始（秒）"], e["歌曲结束（秒）"], e["通道索引"]))
    merged = []
    for event in raw:
        if merged:
            last = merged[-1]
            if (last["异常类型"] == event["异常类型"] and
                    event["歌曲开始（秒）"] <= last["歌曲结束（秒）"] + 0.001):
                last["歌曲结束（秒）"] = max(last["歌曲结束（秒）"], event["歌曲结束（秒）"])
                last["通道索引"] = sorted(set(last["通道索引"] + event["通道索引"]))
                last["涉及通道"] = [names[i] for i in last["通道索引"]]
                last["是否严重"] = last["是否严重"] or event["是否严重"]
                last["严重原因"] = sorted(set(last["严重原因"] + event["严重原因"]))
                last["包含异常类型"] = sorted(set(last.get("包含异常类型", [last["异常类型"]]) +
                                                   event.get("包含异常类型", [event["异常类型"]])))
                last["吸收说明"] = sorted(set(last.get("吸收说明", []) + event.get("吸收说明", [])))
                continue
        merged.append({k: (v.copy() if isinstance(v, list) else v) for k, v in event.items()})
    for index, event in enumerate(merged, 1):
        event["事件ID"] = f"E{index:03d}"
        event["录音开始（秒）"] = event["歌曲开始（秒）"] + actual_start
        event["录音结束（秒）"] = event["歌曲结束（秒）"] + actual_start
        event["片段路径"] = ""
        event["切片校验"] = "未切片"
        event["人工复听结论"] = "未复听"
    return merged


def safe_name(text: str) -> str:
    text = re.sub(r'[\\/:*?"<>|\s]+', "_", text)
    return re.sub(r"_+", "_", text).strip("._") or "未命名"


def build_clip_groups(events: list[dict], context_s: float, record_duration: float) -> list[dict]:
    groups = []
    for event in sorted(events, key=lambda e: e["录音开始（秒）"]):
        start = max(0.0, event["录音开始（秒）"] - context_s)
        end = min(record_duration, event["录音结束（秒）"] + context_s)
        if groups and start <= groups[-1]["录音切片结束（秒）"] + 1e-9:
            group = groups[-1]
            group["录音切片结束（秒）"] = max(group["录音切片结束（秒）"], end)
            group["事件ID列表"].append(event["事件ID"])
            group["事件列表"].append(event)
        else:
            groups.append({"录音切片开始（秒）": start, "录音切片结束（秒）": end,
                           "事件ID列表": [event["事件ID"]], "事件列表": [event]})
    return groups


def cut_and_verify_clip(recording: Path, original_i16: np.ndarray, rate: int,
                        start_s: float, end_s: float, output: Path) -> dict:
    start_frame = max(0, int(round(start_s * rate)))
    end_frame = min(len(original_i16), int(round(end_s * rate)))
    if end_frame <= start_frame:
        raise RuntimeError("切片区间为空")
    actual_start = start_frame / rate
    actual_duration = (end_frame - start_frame) / rate
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-i", str(recording),
        "-ss", f"{actual_start:.9f}", "-t", f"{actual_duration:.9f}",
        "-map", "0:a:0", "-c:a", "flac", "-compression_level", "5", str(output),
    ], check=True)
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate,channels", "-of", "json", str(output),
    ], capture_output=True, text=True, check=True)
    stream = json.loads(probe.stdout)["streams"][0]
    if int(stream["channels"]) != 8 or int(stream["sample_rate"]) != rate:
        raise RuntimeError("切片采样率或通道数校验失败")
    decoded = decode_full_audio(output, 8)
    expected = original_i16[start_frame:end_frame]
    if decoded.shape != expected.shape or not np.array_equal(decoded, expected):
        raise RuntimeError("切片采样与原始录音对应区间不一致")
    return {"切片实际开始（录音秒）": actual_start, "切片实际结束（录音秒）": end_frame / rate,
            "切片实际时长（秒）": actual_duration, "切片校验": "8通道无损采样一致",
            "切片字节数": output.stat().st_size}


def render_song_record(job: dict, channel_rows: list[dict], events: list[dict]) -> str:
    lines = ["歌曲检测记录", ""]
    for key in ["流程状态", "播放状态", "采集状态", "检测状态", "检测结论", "歌曲名", "源文件路径",
                "源文件SHA256", "PCM路径", "PCM SHA256", "PCM时长（秒）", "转换状态", "采集格式", "录音文件",
                "录音时长（秒）", "对齐状态", "完整性状态", "实际素材起点（录音秒）",
                "相对名义起点延迟（秒）", "末段偏移（录音秒）", "时钟漂移（秒）", "时钟漂移（ppm）",
                "对齐置信度", "包络相关系数", "全局波形相关系数", "参考回采1起点（录音秒）",
                "参考回采1波形相关系数", "独立异常数", "异常片段数", "整段是否保留", "清理结果"]:
        if key in job:
            lines.append(f"{key}：{job[key]}")
    lines.append("时间换算：录音时间 = 歌曲时间 + 本轮实际素材起点；报告异常同时保存两种时间。")
    lines.append("")
    lines.append("三锚点对齐：")
    for point in job.get("锚点", []):
        lines.append(f"  {point['位置']}：歌曲锚点={point['歌曲锚点（秒）']:.6f}s，"
                     f"偏移={point['偏移（录音秒）']:.6f}s，相关系数={point['波形相关系数']:.6f}")
    if job.get("对齐原因"):
        lines.append("对齐/完整性原因：" + "；".join(job["对齐原因"]))
    lines.extend(["", "全部通道指标："])
    for row in channel_rows:
        lines.append(f"  {row['通道']}：RMS={row['整体RMS平均电平（dBFS）']}dBFS，"
                     f"峰值={row['峰值电平（dBFS）']}dBFS，低音量={row['低音量区间数']}，"
                     f"数字静音={row['数字静音段数']}，最长零={row['最长数字静音（秒）']}s，"
                     f"削波区域={row['数字削波合并区域数']}，满幅点={row['满幅采样点数']}")
    lines.extend(["", "全部独立异常："])
    if not events:
        lines.append("  无")
    for event in events:
        lines.append(f"  {event['事件ID']}｜{event['异常类型']}｜"
                     f"歌曲{event['歌曲开始（秒）']:.6f}～{event['歌曲结束（秒）']:.6f}s｜"
                     f"录音{event['录音开始（秒）']:.6f}～{event['录音结束（秒）']:.6f}s｜"
                     f"通道={','.join(event['涉及通道'])}｜严重={event['是否严重']}｜"
                     f"片段={event.get('片段路径','')}｜校验={event.get('切片校验','')}")
        if event["严重原因"]:
            lines.append("    严重原因：" + "；".join(event["严重原因"]))
        if event.get("包含异常类型") != [event["异常类型"]]:
            lines.append("    包含异常类型：" + "、".join(event.get("包含异常类型", [])))
        for detail in event.get("吸收说明", []):
            lines.append("    " + detail)
    if job.get("切片记录"):
        lines.extend(["", "切片记录："])
        for clip in job["切片记录"]:
            lines.append("  " + json.dumps(clip, ensure_ascii=False, default=str))
    return "\n".join(lines) + "\n"


def song_job(args) -> int:
    global ARGS
    ARGS = args
    song_dir = Path(args.song_dir).resolve()
    output_root = Path(args.output_root).resolve()
    song_dir.mkdir(parents=True, exist_ok=True)
    (song_dir / "异常片段").mkdir(exist_ok=True)
    recording = song_dir / "原始录音.flac"
    record_path = song_dir / "检测记录.txt"
    channel_csv = song_dir / "通道指标.csv"
    job_path = song_dir / ".audio_job.json"
    pcm_path = Path(args.pcm).resolve()
    source_path = Path(args.source).resolve()
    names = channel_names(8, True)
    job = {
        "轮次": args.round_number, "歌曲序号": args.song_index, "歌曲名": args.song_name,
        "歌曲目录": relative_path(song_dir, output_root),
        "流程状态": "流程完成" if args.flow_status == "流程完成" else "流程失败",
        "播放状态": args.playback_status, "采集状态": args.capture_status, "检测状态": "未执行",
        "检测结论": "无法判定", "源文件路径": str(source_path), "PCM路径": str(pcm_path),
        "转换状态": args.conversion_status, "采集格式": "16kHz / S16_LE / 8通道 / FLAC",
        "录音文件": relative_path(recording, output_root),
        "实际素材起点（录音秒）": None, "独立异常数": 0, "异常片段数": 0,
        "整段是否保留": True, "是否严重": False, "清理结果": "尚未清理", "切片记录": [],
    }
    events = []
    channel_rows = []
    keep_reasons = []
    if job["流程状态"] != "流程完成":
        keep_reasons.append("播放或采集流程失败")
    if args.playback_status != "成功":
        keep_reasons.append("播放失败")
    if args.capture_status != "成功":
        keep_reasons.append("采集失败")
    try:
        if not pcm_path.is_file():
            raise RuntimeError("预处理PCM不存在")
        job["PCM SHA256"] = sha256_file(pcm_path)
        job["源文件SHA256"] = sha256_file(source_path) if source_path.is_file() else "源文件不存在"
        if args.pcm_sha256 and job["PCM SHA256"] != args.pcm_sha256:
            raise RuntimeError("PCM哈希与准备阶段不一致")
        if args.source_sha256 and job["源文件SHA256"] != args.source_sha256:
            raise RuntimeError("源文件哈希与准备阶段不一致")
        pcm_i16 = np.fromfile(pcm_path, dtype="<i2")
        if not len(pcm_i16):
            raise RuntimeError("PCM为空")
        rate = 16000
        pcm_duration = len(pcm_i16) / rate
        job["PCM时长（秒）"] = pcm_duration
        if not recording.is_file():
            raise RuntimeError("原始录音不存在")
        probe_rate, probe_channels = probe_file(recording)
        if probe_rate != rate or probe_channels != 8:
            raise RuntimeError(f"录音格式错误：{probe_rate}Hz/{probe_channels}通道")
        recording_i16 = decode_full_audio(recording, 8)
        job["录音时长（秒）"] = len(recording_i16) / rate
        if args.fixed_start is not None:
            actual_start = float(args.fixed_start)
            alignment = {"对齐状态": "固定范围（离线回归）", "完整性状态": "完整",
                         "实际素材起点（录音秒）": actual_start, "相对名义起点延迟（秒）": actual_start - args.nominal_start,
                         "末段偏移（录音秒）": actual_start, "时钟漂移（秒）": 0.0,
                         "时钟漂移（ppm）": 0.0, "对齐置信度": 1.0, "锚点": [], "原因": []}
            if actual_start < 0 or actual_start + pcm_duration > len(recording_i16) / rate + 0.02:
                alignment["完整性状态"] = "采集不完整"
                alignment["原因"].append("固定分析范围超出录音")
        else:
            alignment = align_recording(pcm_i16, recording_i16, rate, args.nominal_start, args.max_drift_seconds)
        job.update(alignment)
        job["对齐原因"] = alignment.get("原因", [])
        if alignment["对齐状态"] not in ["对齐成功", "固定范围（离线回归）"] or alignment["完整性状态"] != "完整":
            keep_reasons.append("对齐失败或采集不完整")
            job["检测状态"] = "未检测"
        else:
            actual_start = float(alignment["实际素材起点（录音秒）"])
            result = analyze(recording, rate, 8, args.window, False, actual_start, pcm_duration)
            if abs(result["duration"] - pcm_duration) > 0.02:
                raise RuntimeError("有效分析时长不足完整PCM")
            job["检测状态"] = "检测完成"
            channel_rows = build_channel_rows(result, names, rate, relative_path(recording, output_root), actual_start)
            job["跨轮指标"] = {
                "峰值电平（dBFS）": max(row["峰值电平（dBFS）"] for row in channel_rows),
                "麦克风平均RMS（dBFS）": float(np.mean([row["整体RMS平均电平（dBFS）"] for row in channel_rows[:6]])),
                "满幅采样点数": sum(row["满幅采样点数"] for row in channel_rows),
                "最长数字静音（秒）": max(row["最长数字静音（秒）"] for row in channel_rows),
            }
            events = build_events(result, names, rate, actual_start, args.keep_zero_seconds, args.keep_clip_ms)
            job["独立异常数"] = len(events)
            job["是否严重"] = any(e["是否严重"] for e in events)
            if job["是否严重"]:
                keep_reasons.append("存在严重异常")
            groups = build_clip_groups(events, args.clip_context_seconds, len(recording_i16) / rate)
            clip_failures = []
            for group_index, group in enumerate(groups, 1):
                first_event = group["事件列表"][0]
                types = "+".join(sorted({e["异常类型"] for e in group["事件列表"]}))
                channels = "+".join(f"ch{i}" for e in group["事件列表"] for i in e["通道索引"])
                channels = "+".join(sorted(set(channels.split("+"))))
                filename = safe_name(f"第{args.round_number:03d}轮_{args.song_index:02d}_"
                                     f"歌曲{first_event['歌曲开始（秒）']:.3f}s_{types}_{channels}.flac")
                output = song_dir / "异常片段" / filename
                try:
                    clip_info = cut_and_verify_clip(recording, recording_i16, rate,
                                                    group["录音切片开始（秒）"], group["录音切片结束（秒）"], output)
                    clip_info["片段路径"] = relative_path(output, output_root)
                    clip_info["事件ID列表"] = group["事件ID列表"]
                    job["切片记录"].append(clip_info)
                    for event in group["事件列表"]:
                        event["片段路径"] = clip_info["片段路径"]
                        event["切片校验"] = clip_info["切片校验"]
                        event["切片实际开始（录音秒）"] = clip_info["切片实际开始（录音秒）"]
                        event["切片实际结束（录音秒）"] = clip_info["切片实际结束（录音秒）"]
                except Exception as exc:
                    clip_failures.append(f"{filename}:{exc}")
            job["异常片段数"] = len(job["切片记录"])
            if clip_failures:
                job["切片失败"] = clip_failures
                job["是否严重"] = True
                keep_reasons.append("切片校验失败")
            if events and len(job["切片记录"]) != len(groups):
                keep_reasons.append("异常片段不完整")
        if job["检测结论"] == "无法判定" and job["检测状态"] == "检测完成":
            if job["是否严重"]:
                job["检测结论"] = "严重异常"
            elif events:
                job["检测结论"] = "存在候选"
            else:
                job["检测结论"] = "未发现候选"
    except Exception as exc:
        job["检测状态"] = "检测失败"
        job["检测结论"] = "无法判定"
        job["是否严重"] = True
        job["错误信息"] = str(exc)
        keep_reasons.append("检测失败")
    if keep_reasons:
        job["整段保留原因"] = sorted(set(keep_reasons))
        job["是否严重"] = True
        if job["检测结论"] == "未发现候选":
            job["检测结论"] = "无法判定"
    else:
        job["整段保留原因"] = []
    if (job["流程状态"] != "流程完成" or
            job.get("对齐状态") not in ["对齐成功", "固定范围（离线回归）"] or
            job.get("完整性状态") != "完整" or job["检测状态"] != "检测完成"):
        job["检测结论"] = "无法判定"
    elif job["是否严重"]:
        job["检测结论"] = "严重异常"
    elif events:
        job["检测结论"] = "存在候选"
    else:
        job["检测结论"] = "未发现候选"

    if not channel_rows:
        channel_rows = [{field: "" for field in CHANNEL_CSV_FIELDS} | {"文件": job["录音文件"], "通道": name}
                        for name in names]
    write_bom_csv(channel_csv, CHANNEL_CSV_FIELDS, channel_rows)
    job["清理结果"] = "等待报告和切片校验"
    record_path.write_text(render_song_record(job, channel_rows, events), encoding="utf-8-sig")
    job["事件"] = events
    job["通道指标文件"] = relative_path(channel_csv, output_root)
    job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")

    can_delete = (args.delete_full and recording.is_file() and not keep_reasons and
                  job["检测状态"] == "检测完成" and channel_csv.is_file() and record_path.is_file() and
                  job_path.is_file() and all(e.get("切片校验") == "8通道无损采样一致" for e in events))
    if can_delete:
        resolved_root = output_root.resolve()
        resolved_recording = recording.resolve()
        if resolved_recording.parent != song_dir.resolve() or resolved_root not in resolved_recording.parents:
            job["清理结果"] = "删除保护阻止：录音不在本次歌曲目录内"
        else:
            size = recording.stat().st_size
            recording.unlink()
            job["整段是否保留"] = False
            job["清理结果"] = f"已删除整段FLAC，释放{size}字节；保留报告和已校验异常片段"
    if recording.exists():
        job["整段是否保留"] = True
        if job["清理结果"] == "等待报告和切片校验":
            job["清理结果"] = "保留整段FLAC：" + ("；".join(job["整段保留原因"]) or "配置为保留")
    else:
        job["整段是否保留"] = False
        if job["清理结果"] == "等待报告和切片校验":
            job["清理结果"] = "无有效整段录音可保留"
    record_path.write_text(render_song_record(job, channel_rows, events), encoding="utf-8-sig")
    job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"歌曲目录": job["歌曲目录"], "流程状态": job["流程状态"],
                      "对齐状态": job.get("对齐状态", "对齐失败"), "检测结论": job["检测结论"],
                      "独立异常数": job["独立异常数"], "整段是否保留": job["整段是否保留"]}, ensure_ascii=False))
    # 普通候选和严重异常都是有效检测结论；只有无法判定才返回非0。
    return 2 if job["检测结论"] == "无法判定" else 0


OVERVIEW_FIELDS = [
    "轮次", "歌曲序号", "歌曲", "录音文件", "PCM哈希", "流程状态", "对齐状态", "完整性状态",
    "实际素材起点（录音秒）", "相对名义起点延迟（秒）", "对齐漂移（秒）", "检测结论",
    "独立异常数", "是否严重", "异常片段数", "整段是否保留", "歌曲目录",
]
EVENT_FIELDS = [
    "轮次", "歌曲序号", "歌曲", "事件ID", "异常类型", "包含异常类型", "吸收说明", "歌曲开始（秒）", "歌曲结束（秒）",
    "录音开始（秒）", "录音结束（秒）", "涉及通道", "是否严重", "严重原因",
    "切片实际开始（录音秒）", "切片实际结束（录音秒）", "片段路径", "切片校验", "人工复听结论",
]


def load_song_jobs(root: Path) -> list[dict]:
    jobs = []
    for path in root.glob("第*轮/*/.audio_job.json"):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
            job["_结果路径"] = str(path)
            jobs.append(job)
        except Exception:
            continue
    return sorted(jobs, key=lambda j: (j.get("轮次", 0), j.get("歌曲序号", 0)))


def event_match(left: dict, right: dict, tolerance: float) -> bool:
    if left["异常类型"] != right["异常类型"]:
        return False
    if set(left["涉及通道"]) != set(right["涉及通道"]):
        return False
    left_center = (left["歌曲开始（秒）"] + left["歌曲结束（秒）"]) / 2
    right_center = (right["歌曲开始（秒）"] + right["歌曲结束（秒）"]) / 2
    return abs(left_center - right_center) <= tolerance


def monotonic_labels(jobs: list[dict]) -> str:
    ordered = sorted(jobs, key=lambda j: j.get("轮次", 0))
    labels = []
    for key, label in [("满幅采样点数", "满幅采样点"), ("最长数字静音（秒）", "最长数字静音")]:
        values = [j.get("跨轮指标", {}).get(key) for j in ordered]
        values = [v for v in values if v is not None]
        if len(values) < 3:
            continue
        if all(a < b for a, b in zip(values, values[1:])):
            labels.append(label + "逐轮增加")
        elif all(a > b for a, b in zip(values, values[1:])):
            labels.append(label + "逐轮减少")
    return "；".join(labels) if labels else "无显著单调趋势"


def summarize_root(args) -> int:
    root = Path(args.summarize_root).resolve()
    jobs = load_song_jobs(root)
    review_path = root / "异常事件明细.csv"
    saved_reviews = {}
    if review_path.is_file():
        with review_path.open(encoding="utf-8-sig", newline="") as f:
            for old in csv.DictReader(f):
                key = (old.get("轮次"), old.get("歌曲序号"), old.get("事件ID"), old.get("异常类型"))
                if old.get("人工复听结论"):
                    saved_reviews[key] = old["人工复听结论"]
    overview_rows = []
    event_rows = []
    for job in jobs:
        overview_rows.append({
            "轮次": job.get("轮次"), "歌曲序号": job.get("歌曲序号"), "歌曲": job.get("歌曲名"),
            "录音文件": job.get("录音文件", ""), "PCM哈希": job.get("PCM SHA256", ""), "流程状态": job.get("流程状态"),
            "对齐状态": job.get("对齐状态", "对齐失败"), "完整性状态": job.get("完整性状态", "未知"),
            "实际素材起点（录音秒）": job.get("实际素材起点（录音秒）"),
            "相对名义起点延迟（秒）": job.get("相对名义起点延迟（秒）"),
            "对齐漂移（秒）": job.get("时钟漂移（秒）"), "检测结论": job.get("检测结论"),
            "独立异常数": job.get("独立异常数", 0), "是否严重": job.get("是否严重", False),
            "异常片段数": job.get("异常片段数", 0), "整段是否保留": job.get("整段是否保留", True),
            "歌曲目录": job.get("歌曲目录"),
        })
        for event in job.get("事件", []):
            review_key = (str(job.get("轮次")), str(job.get("歌曲序号")), str(event.get("事件ID")), str(event.get("异常类型")))
            event_rows.append({
                "轮次": job.get("轮次"), "歌曲序号": job.get("歌曲序号"), "歌曲": job.get("歌曲名"),
                "事件ID": event.get("事件ID"), "异常类型": event.get("异常类型"),
                "包含异常类型": "；".join(event.get("包含异常类型", [event.get("异常类型", "")])),
                "吸收说明": "；".join(event.get("吸收说明", [])),
                "歌曲开始（秒）": event.get("歌曲开始（秒）"), "歌曲结束（秒）": event.get("歌曲结束（秒）"),
                "录音开始（秒）": event.get("录音开始（秒）"), "录音结束（秒）": event.get("录音结束（秒）"),
                "涉及通道": "；".join(event.get("涉及通道", [])), "是否严重": event.get("是否严重"),
                "严重原因": "；".join(event.get("严重原因", [])),
                "切片实际开始（录音秒）": event.get("切片实际开始（录音秒）"),
                "切片实际结束（录音秒）": event.get("切片实际结束（录音秒）"),
                "片段路径": event.get("片段路径"), "切片校验": event.get("切片校验"),
                "人工复听结论": saved_reviews.get(review_key, event.get("人工复听结论", "未复听")),
            })
    write_bom_csv(root / "本次测试总览.csv", OVERVIEW_FIELDS, overview_rows)
    write_bom_csv(root / "异常事件明细.csv", EVENT_FIELDS, event_rows)

    groups = {}
    for job in jobs:
        groups.setdefault((job.get("歌曲序号"), job.get("歌曲名")), []).append(job)
    round_numbers = sorted({j.get("轮次", 0) for j in jobs})
    if args.expected_rounds:
        round_numbers = list(range(1, args.expected_rounds + 1))
    per_round_metrics = ["流程状态", "对齐状态", "独立异常数", "异常类型", "对齐后异常位置",
                         "峰值电平（dBFS）", "麦克风平均RMS（dBFS）", "满幅采样点数",
                         "最长数字静音（秒）", "实际播放偏移（秒）"]
    cross_fields = ["歌曲序号", "歌曲", "跨轮标记", "指标趋势"]
    for round_no in round_numbers:
        cross_fields += [f"第{round_no:03d}轮{metric}" for metric in per_round_metrics]
    cross_rows = []
    for (song_index, song_name), group in sorted(groups.items(), key=lambda item: (item[0][0] or 0, item[0][1] or "")):
        by_round = {j.get("轮次"): j for j in group}
        counts = [j.get("独立异常数", 0) for j in group if j.get("检测状态") == "检测完成"]
        tags = []
        if len(set(counts)) > 1:
            tags.append("结果波动")
        matched_ids = set()
        for i, left in enumerate(group):
            for right in group[i + 1:]:
                for le in left.get("事件", []):
                    for re_ in right.get("事件", []):
                        if event_match(le, re_, args.match_tolerance):
                            matched_ids.add((left.get("轮次"), le.get("事件ID")))
                            matched_ids.add((right.get("轮次"), re_.get("事件ID")))
        if matched_ids:
            tags.append("同位置重复")
        all_events = [(j.get("轮次"), e) for j in group for e in j.get("事件", [])]
        if any((round_no, e.get("事件ID")) not in matched_ids for round_no, e in all_events) and len({r for r, _ in all_events}) == 1:
            tags.append("仅单轮出现")
        elif any((round_no, e.get("事件ID")) not in matched_ids for round_no, e in all_events):
            tags.append("仅单轮出现")
        if not tags and counts:
            tags.append("跨轮结果一致")
        row = {"歌曲序号": song_index, "歌曲": song_name,
               "跨轮标记": "；".join(dict.fromkeys(tags)), "指标趋势": monotonic_labels(group)}
        for round_no in round_numbers:
            job = by_round.get(round_no, {})
            events = job.get("事件", [])
            metrics = job.get("跨轮指标", {})
            values = {
                "流程状态": job.get("流程状态", "缺失"),
                "对齐状态": job.get("对齐状态", "缺失"),
                "独立异常数": job.get("独立异常数", ""),
                "异常类型": "；".join(sorted({e.get("异常类型", "") for e in events})),
                "对齐后异常位置": "；".join(f"{e.get('异常类型')}@{e.get('歌曲开始（秒）'):.3f}-{e.get('歌曲结束（秒）'):.3f}[{','.join(e.get('涉及通道', []))}]" for e in events),
                "峰值电平（dBFS）": metrics.get("峰值电平（dBFS）"),
                "麦克风平均RMS（dBFS）": metrics.get("麦克风平均RMS（dBFS）"),
                "满幅采样点数": metrics.get("满幅采样点数"),
                "最长数字静音（秒）": metrics.get("最长数字静音（秒）"),
                "实际播放偏移（秒）": job.get("相对名义起点延迟（秒）"),
            }
            for metric in per_round_metrics:
                row[f"第{round_no:03d}轮{metric}"] = values[metric]
        cross_rows.append(row)
    write_bom_csv(root / "跨轮对比.csv", cross_fields, cross_rows)

    expected = args.expected_total or len(jobs)
    completed = sum(j.get("流程状态") == "流程完成" for j in jobs)
    flow_failed = sum(j.get("流程状态") != "流程完成" for j in jobs)
    align_failed = sum(j.get("对齐状态") not in ["对齐成功", "固定范围（离线回归）"] for j in jobs)
    normal = sum(j.get("检测结论") == "未发现候选" for j in jobs)
    ordinary = sum(j.get("检测结论") == "存在候选" for j in jobs)
    severe = sum(j.get("检测结论") == "严重异常" for j in jobs)
    undetermined = sum(j.get("检测结论") == "无法判定" for j in jobs)
    kept = sum(bool(j.get("整段是否保留")) for j in jobs)
    deleted = sum(str(j.get("清理结果", "")).startswith("已删除整段FLAC") for j in jobs)
    total_size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    task_complete = bool(jobs) and len(jobs) == expected and all(
        j.get("流程状态") == "流程完成" and
        j.get("对齐状态") in ["对齐成功", "固定范围（离线回归）"] and
        j.get("完整性状态") == "完整" and j.get("检测状态") == "检测完成" and
        j.get("检测结论") in ["未发现候选", "存在候选", "严重异常"] for j in jobs)
    lines = [
        "本次测试_音频检测总报告", "",
        f"任务状态：{'已完成' if task_complete else '未完成'}",
        f"计划数：{expected}",
        f"完成数：{completed}",
        f"流程失败数：{flow_failed}",
        f"对齐失败数：{align_failed}",
        f"正常歌曲数：{normal}",
        f"普通异常数：{ordinary}",
        f"严重异常数：{severe}",
        f"无法判定数：{undetermined}",
        f"完整录音保留数量：{kept}",
        f"完整录音删除数量：{deleted}",
        f"结果根目录总占用：{total_size}字节",
        f"实际生成歌曲记录：{len(jobs)}；未生成：{max(0, expected-len(jobs))}",
        "", "异常、对齐失败和流程失败明细（正常歌曲不展开）：",
    ]
    for job in jobs:
        needs_detail = (job.get("流程状态") != "流程完成" or
                        job.get("对齐状态") not in ["对齐成功", "固定范围（离线回归）"] or
                        job.get("检测结论") != "未发现候选")
        if not needs_detail:
            continue
        lines.append("")
        lines.append(f"第{job.get('轮次'):03d}轮｜歌曲{job.get('歌曲序号'):02d}｜{job.get('歌曲名')}")
        lines.append(f"流程状态：{job.get('流程状态')}；对齐状态：{job.get('对齐状态')}；"
                     f"检测结论：{job.get('检测结论')}；独立异常数：{job.get('独立异常数')}；"
                     f"整段保留：{job.get('整段是否保留')}")
        lines.append(f"录音文件：{job.get('录音文件', '')}")
        lines.append(f"歌曲目录：{job.get('歌曲目录')}")
        for event in job.get("事件", []):
            lines.append(f"  {event.get('异常类型')}｜歌曲{event.get('歌曲开始（秒）'):.3f}～{event.get('歌曲结束（秒）'):.3f}s｜"
                         f"录音{event.get('录音开始（秒）'):.3f}～{event.get('录音结束（秒）'):.3f}s｜"
                         f"{','.join(event.get('涉及通道', []))}｜严重={event.get('是否严重')}｜片段={event.get('片段路径')}")
    (root / "本次测试_音频检测总报告.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    print(f"汇总完成：任务状态={'已完成' if task_complete else '未完成'}；歌曲记录{len(jobs)}，异常事件{len(event_rows)}，跨轮歌曲{len(cross_rows)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="检查音频文件的 RMS、数字削波和无声通道候选；不判断机器人物理音响。",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("audio", nargs="?", help="WAV/FLAC/MP3 等音频；PCM 需指定格式")
    parser.add_argument("--t1-r", action="store_true", help="按 T1 Raw 8ch 命名麦克风0～5/参考回采0～1")
    parser.add_argument("--window", type=float, default=1.0, help="RMS 窗口秒数，默认 1.0")
    parser.add_argument("--silence-db", type=float, default=-50.0, help="低音量候选阈值，默认 -50 dBFS")
    parser.add_argument("--zero-seconds", type=float, default=0.5, help="连续数字零报警长度，默认 0.5 秒")
    parser.add_argument("--pcm-rate", type=int, help=" raw PCM 采样率；--t1-r 时默认 16000")
    parser.add_argument("--pcm-channels", type=int, help="raw PCM 通道数；--t1-r 时默认 8")
    parser.add_argument("--csv", help="可选：把每通道汇总写入 CSV")
    parser.add_argument("--start", type=float, default=0.0, help="从音频第几秒开始分析，默认 0")
    parser.add_argument("--duration", type=float, help="只分析指定秒数；报告时间戳从分析起点重新计 0")
    # 文件夹逐首模式接口；默认单文件分析无需这些参数。
    parser.add_argument("--song-job", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--summarize-root", help=argparse.SUPPRESS)
    parser.add_argument("--song-dir")
    parser.add_argument("--output-root")
    parser.add_argument("--pcm")
    parser.add_argument("--source")
    parser.add_argument("--source-sha256", default="")
    parser.add_argument("--pcm-sha256", default="")
    parser.add_argument("--round-number", type=int, default=1)
    parser.add_argument("--song-index", type=int, default=1)
    parser.add_argument("--song-name", default="")
    parser.add_argument("--flow-status", default="流程完成", choices=["流程完成", "流程失败"])
    parser.add_argument("--playback-status", default="成功")
    parser.add_argument("--capture-status", default="成功")
    parser.add_argument("--conversion-status", default="成功")
    parser.add_argument("--nominal-start", type=float, default=1.0)
    parser.add_argument("--fixed-start", type=float, help="仅显式离线回归使用固定起点；不作为对齐失败回退")
    parser.add_argument("--max-drift-seconds", type=float, default=0.25)
    parser.add_argument("--keep-zero-seconds", type=float, default=2.0)
    parser.add_argument("--keep-clip-ms", type=float, default=10.0)
    parser.add_argument("--clip-context-seconds", type=float, default=2.0)
    parser.add_argument("--match-tolerance", type=float, default=0.1)
    parser.add_argument("--delete-full", action="store_true")
    parser.add_argument("--expected-total", type=int, default=0)
    parser.add_argument("--expected-rounds", type=int, default=0)
    global ARGS
    ARGS = parser.parse_args()
    if ARGS.summarize_root:
        return summarize_root(ARGS)
    if ARGS.song_job:
        required = [ARGS.song_dir, ARGS.output_root, ARGS.pcm, ARGS.source]
        if not all(required):
            parser.error("--song-job 需要 --song-dir、--output-root、--pcm、--source")
        return song_job(ARGS)
    if not ARGS.audio:
        parser.error("请提供音频文件")

    path = Path(ARGS.audio)
    if not path.is_file():
        parser.error(f"文件不存在：{path}")
    if ARGS.window <= 0 or ARGS.zero_seconds <= 0:
        parser.error("--window 和 --zero-seconds 必须大于 0")
    if ARGS.start < 0 or (ARGS.duration is not None and ARGS.duration <= 0):
        parser.error("--start 必须 ≥ 0，--duration 必须大于 0")
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        parser.error("需要 ffmpeg 和 ffprobe，请先安装 FFmpeg")

    raw_pcm = path.suffix.lower() == ".pcm"
    if raw_pcm:
        rate = ARGS.pcm_rate or (16000 if ARGS.t1_r else None)
        channels = ARGS.pcm_channels or (8 if ARGS.t1_r else None)
        if not rate or not channels:
            parser.error("raw PCM 没有文件头，请提供 --pcm-rate 和 --pcm-channels")
    else:
        try:
            rate, channels = probe_file(path)
        except Exception as exc:
            parser.error(str(exc))

    try:
        names = channel_names(channels, ARGS.t1_r)
        result = analyze(path, rate, channels, ARGS.window, raw_pcm, ARGS.start, ARGS.duration)
    except Exception as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 1

    print(f"文件：{path}")
    print(f"格式：{rate} Hz，{channels} 通道，{result['duration']:.3f} 秒")
    print(f"RMS 窗口：{ARGS.window}s；低音量候选：< {ARGS.silence_db} dBFS；数字零候选：≥ {ARGS.zero_seconds}s")
    if ARGS.start or ARGS.duration is not None:
        duration_text = f"{ARGS.duration:g}s" if ARGS.duration is not None else "直到文件结束"
        print(f"分析范围：录音第 {ARGS.start:g}s 起，分析 {duration_text}；报告时间戳从分析起点计 0")
    if ARGS.t1_r:
        print("通道定义：用户指定 T1 Raw 8ch（麦克风0～5/参考回采0～1）")
    print("=" * 78)

    csv_rows = []
    report_channels = []
    total_zero_events = 0
    total_clip_events = 0
    total_low_events = 0
    for ch, name in enumerate(names):
        global_db = float(result["global_rms_db"][ch])
        windows_db = result["window_rms_db"][:, ch]
        peak_db = dbfs(float(result["peaks"][ch] / 32768.0))
        zero = result["zero_trackers"][ch]
        clip = result["clip_trackers"][ch]
        low = merge_low_windows(windows_db, ARGS.silence_db, ARGS.window)
        total_zero_events += zero.run_count
        total_clip_events += len(clip.events)
        total_low_events += len(low)

        issues = []
        if global_db < ARGS.silence_db:
            issues.append("整路低音量/无声候选")
        if zero.run_count:
            issues.append(f"数字静音 {zero.run_count} 段（可能听不到声音，请复听）")
        if low:
            issues.append(f"低音量窗口 {len(low)} 段")
        if clip.run_count:
            issues.append(f"数字削波区域 {len(clip.events)} 段（可能是爆音，请复听）")

        print(f"[{name}] {'；'.join(issues) if issues else '未发现以上候选异常'}")
        print(f"  RMS：全局 {fmt_db(global_db)} dBFS；{ARGS.window:g}s 窗口 {fmt_db(float(windows_db.min()))}～{fmt_db(float(windows_db.max()))} dBFS")
        print(f"  峰值：{fmt_db(peak_db)} dBFS；满幅采样：{int(result['clip_samples'][ch])}")
        print(f"  最长连续数字零：{zero.max_len / rate:.3f}s；区间：{fmt_intervals(zero.events, rate)}")
        low_frames = [(int(start * rate), int(end * rate)) for start, end in low]
        print(f"  低音量区间：{fmt_intervals(low_frames, rate)}")
        print(f"  数字削波区域（相邻小段间隔≤0.1秒合并）：{fmt_intervals(clip.events, rate)}")
        print("-" * 78)

        report_events = [(start, end, "低音量") for start, end in low_frames]
        report_events += [(start, end, "数字静音（连续≥0.5秒采样值为0，可能听不到声音；请复听并检查素材、播放或采集链路）") for start, end in zero.events]
        report_events += [(start, end, "数字削波，可能是爆音，请人工复听") for start, end in clip.events]
        report_channels.append((name, sorted(report_events)))

        csv_rows.append({
            "file": str(path), "channel": name,
            "analysis_start_s": ARGS.start,
            "analysis_duration_s": round(result["duration"], 6),
            "global_rms_dbfs": round(global_db, 4),
            "window_min_rms_dbfs": round(float(windows_db.min()), 4),
            "window_max_rms_dbfs": round(float(windows_db.max()), 4),
            "peak_dbfs": round(peak_db, 4),
            "low_volume_interval_count": len(low),
            "digital_zero_run_count": zero.run_count,
            "longest_digital_zero_s": round(zero.max_len / rate, 6),
            "full_scale_sample_count": int(result["clip_samples"][ch]),
            "digital_clipping_run_count": clip.run_count,
            "digital_clipping_region_count": len(clip.events),
        })

    print(f"汇总：低音量区间 {total_low_events} 段；数字静音 {total_zero_events} 段；数字削波区域 {total_clip_events} 段")

    report_lines = [
        f"音频文件：{path.name}",
        f"格式：{rate} Hz，{channels} 通道，{result['duration']:.3f} 秒",
        "检查项目：RMS/低音量、数字静音、数字削波",
    ]
    if ARGS.start or ARGS.duration is not None:
        duration_text = f"{ARGS.duration:g}s" if ARGS.duration is not None else "直到文件结束"
        report_lines.append(f"分析范围：录音第 {ARGS.start:g}s 起，分析 {duration_text}；时间戳从分析起点计 0")
    report_lines.append("")
    if total_low_events == 0 and total_zero_events == 0 and total_clip_events == 0:
        report_lines.append("本次三项检查未发现问题。")
    else:
        for name, events in report_channels:
            report_lines.append(f"[{name}]")
            if not events:
                report_lines.append("本次三项检查未发现问题。")
            for start, end, message in events:
                report_lines.append(f"{fmt_seconds(start / rate)}～{fmt_seconds(end / rate)}s：{message}")
            report_lines.append("")

    if channels == 2 and not ARGS.t1_r and (total_low_events or total_zero_events or total_clip_events):
        report_lines += [
            "人工复听左右声道：在音频所在目录执行下面两条命令，分别生成两个单声道文件。",
            f'ffmpeg -i "{path.name}" -af "pan=mono|c0=c0" "{path.stem}_left.wav"',
            f'ffmpeg -i "{path.name}" -af "pan=mono|c0=c1" "{path.stem}_right.wav"',
        ]

    report_path = path.with_name(f"{path.stem}_音频检测.txt")
    try:
        report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8-sig")
        print(f"TXT报告：{report_path}")
    except OSError as exc:
        print(f"[警告] TXT报告写入失败：{exc}", file=sys.stderr)

    if ARGS.csv:
        key_map = {
            "文件": "file", "通道": "channel", "分析起点（录音秒）": "analysis_start_s",
            "分析时长（秒）": "analysis_duration_s", "整体RMS平均电平（dBFS）": "global_rms_dbfs",
            "窗口最小RMS电平（dBFS）": "window_min_rms_dbfs", "窗口最大RMS电平（dBFS）": "window_max_rms_dbfs",
            "峰值电平（dBFS）": "peak_dbfs", "低音量区间数": "low_volume_interval_count",
            "数字静音段数": "digital_zero_run_count", "最长数字静音（秒）": "longest_digital_zero_s",
            "满幅采样点数": "full_scale_sample_count", "数字削波原始段数": "digital_clipping_run_count",
            "数字削波合并区域数": "digital_clipping_region_count",
        }
        write_bom_csv(Path(ARGS.csv), CHANNEL_CSV_FIELDS,
                      [{cn: row[en] for cn, en in key_map.items()} for row in csv_rows])
        print(f"CSV：{ARGS.csv}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已取消", file=sys.stderr)
        raise SystemExit(130)
