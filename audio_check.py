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
import json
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

    def _record(self, start: int, end: int) -> None:
        length = end - start
        self.max_len = max(self.max_len, length)
        if length < self.min_len:
            return
        self.run_count += 1
        self.qualified_samples += length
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="检查音频文件的 RMS、数字削波和无声通道候选；不判断机器人物理音响。",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("audio", help="WAV/FLAC/MP3 等音频；PCM 需指定格式")
    parser.add_argument("--t1-r", action="store_true", help="按 T1 Raw 8ch 命名麦克风0～5/参考回采0～1")
    parser.add_argument("--window", type=float, default=1.0, help="RMS 窗口秒数，默认 1.0")
    parser.add_argument("--silence-db", type=float, default=-50.0, help="低音量候选阈值，默认 -50 dBFS")
    parser.add_argument("--zero-seconds", type=float, default=0.5, help="连续数字零报警长度，默认 0.5 秒")
    parser.add_argument("--pcm-rate", type=int, help=" raw PCM 采样率；--t1-r 时默认 16000")
    parser.add_argument("--pcm-channels", type=int, help="raw PCM 通道数；--t1-r 时默认 8")
    parser.add_argument("--csv", help="可选：把每通道汇总写入 CSV")
    parser.add_argument("--start", type=float, default=0.0, help="从音频第几秒开始分析，默认 0")
    parser.add_argument("--duration", type=float, help="只分析指定秒数；报告时间戳从分析起点重新计 0")
    global ARGS
    ARGS = parser.parse_args()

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
        with open(ARGS.csv, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"CSV：{ARGS.csv}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已取消", file=sys.stderr)
        raise SystemExit(130)
