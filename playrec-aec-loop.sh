#!/usr/bin/env bash
# playrec-aec-loop.sh — T1 音频板连续自播自录，循环播放 + 连续分段采集
# 数据格式固定为 R：16 kHz / S16_LE / 8ch（ch0~5 mic，ch6~7 ref）。
# 依赖：nc、ffmpeg、timeout。播放素材只转换一次，录音直接分段编码，不保存重复 raw PCM/WAV。

set -Eeuo pipefail

# 第一个参数为目录时：逐首播放、逐首录音、逐轮检测；单文件连续模式见下方原逻辑。
folder_mode_legacy_unused() {
    local MUSIC_DIR="$1"
    shift
    local BOARD_IP="192.168.0.105" OUTDIR="" VOLUME="1.0" ROUNDS=1
    local MIN_FREE_MB=1024 CHECKER PRE_ROLL=1.0 POST_ROLL=1.0
    local SCRIPT_DIR MANIFEST SUMMARY RUN_LOG PLAY_LOG CAP_LOG PREP_DIR
    local -a EXCLUDES=() SONGS=() DURATIONS=()
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    CHECKER="$SCRIPT_DIR/audio_check.py"

    folder_usage() {
        cat <<'EOF'
文件夹逐首模式：
  bash playrec-aec-loop.sh 音乐文件夹 [参数]

参数：
  -n 轮数              完整播放轮数，默认 1
  -i IP                音频板 IP，默认 192.168.0.105
  -o 目录              输出目录，默认 ./playrec_folder_时间戳
  -v 倍数              播放音量，默认 1.0；大于 1 可能削波
  --exclude 文件名      排除指定文件，可重复传入
  --checker 路径        audio_check.py 路径，默认与本脚本同目录
  --min-free-mb MB      最小剩余磁盘，默认 1024
  -h                   显示帮助

示例：
  bash playrec-aec-loop.sh /userdata/music -n 2 --exclude okra.flac -o /userdata/result
EOF
    }

    while [ $# -gt 0 ]; do
        case "$1" in
            -n|--rounds) ROUNDS="$2"; shift 2 ;;
            -i|--ip) BOARD_IP="$2"; shift 2 ;;
            -o|--outdir) OUTDIR="$2"; shift 2 ;;
            -v|--volume) VOLUME="$2"; shift 2 ;;
            --exclude) EXCLUDES+=("$2"); shift 2 ;;
            --checker) CHECKER="$2"; shift 2 ;;
            --min-free-mb) MIN_FREE_MB="$2"; shift 2 ;;
            -h|--help) folder_usage; return 0 ;;
            *) echo "[ERROR] 文件夹模式不识别参数：$1" >&2; folder_usage; return 1 ;;
        esac
    done

    [[ "$ROUNDS" =~ ^[1-9][0-9]*$ ]] || { echo "[ERROR] -n 必须是正整数" >&2; return 1; }
    [[ "$MIN_FREE_MB" =~ ^[0-9]+$ ]] || { echo "[ERROR] --min-free-mb 必须是非负整数" >&2; return 1; }
    [[ "$VOLUME" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "[ERROR] -v 必须是 ≥ 0 的数字" >&2; return 1; }
    [ -f "$CHECKER" ] || { echo "[ERROR] 找不到检测脚本：$CHECKER" >&2; return 1; }
    MUSIC_DIR="$(cd "$MUSIC_DIR" && pwd)"
    local cmd
    for cmd in python3 nc ffmpeg ffprobe timeout awk df sort stat; do
        command -v "$cmd" >/dev/null 2>&1 || { echo "[ERROR] 缺少命令：$cmd" >&2; return 1; }
    done
    python3 -c 'import numpy' >/dev/null 2>&1 \
        || { echo "[ERROR] Python 缺少 NumPy：sudo apt install -y python3-numpy" >&2; return 1; }

    local file base ext excluded skip
    shopt -s nullglob
    for file in "$MUSIC_DIR"/*; do
        [ -f "$file" ] || continue
        base="$(basename "$file")"
        ext="${base##*.}"
        ext="${ext,,}"
        case "$ext" in mp3|wav|flac|m4a|aac|ogg) ;; *) continue ;; esac
        skip=0
        for excluded in "${EXCLUDES[@]}"; do
            if [ "$base" = "$excluded" ]; then skip=1; break; fi
        done
        [ "$skip" -eq 0 ] && SONGS+=("$file")
    done
    shopt -u nullglob
    [ "${#SONGS[@]}" -gt 0 ] || { echo "[ERROR] 音乐目录没有可播放文件" >&2; return 1; }
    mapfile -d '' -t SONGS < <(printf '%s\0' "${SONGS[@]}" | sort -zV)

    if [ -z "$OUTDIR" ]; then OUTDIR="./playrec_folder_$(date +%Y%m%d_%H%M%S)"; fi
    if [ -d "$OUTDIR" ] && [ -n "$(ls -A "$OUTDIR")" ]; then
        echo "[ERROR] 输出目录已存在且非空，请换一个新目录：$OUTDIR" >&2; return 1
    fi
    mkdir -p "$OUTDIR"
    OUTDIR="$(cd "$OUTDIR" && pwd)"
    PREP_DIR="$OUTDIR/prepared_pcm"
    mkdir -p "$PREP_DIR" "$OUTDIR/reports_csv" "$OUTDIR/check_logs"
    RUN_LOG="$OUTDIR/run.log"
    PLAY_LOG="$OUTDIR/playback.log"
    CAP_LOG="$OUTDIR/capture_ffmpeg.log"
    MANIFEST="$OUTDIR/manifest.tsv"
    SUMMARY="$OUTDIR/本次测试_音频检测总报告.txt"
    : > "$RUN_LOG"; : > "$PLAY_LOG"; : > "$CAP_LOG"; : > "$MANIFEST"

    flog() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$RUN_LOG"; }
    flog "文件夹逐首模式：目录=$MUSIC_DIR；歌曲=${#SONGS[@]}；轮数=$ROUNDS；输出=$OUTDIR"
    [ "${#EXCLUDES[@]}" -eq 0 ] || flog "排除文件：${EXCLUDES[*]}"

    local idx pcm bytes duration
    for idx in "${!SONGS[@]}"; do
        file="${SONGS[$idx]}"
        pcm="$PREP_DIR/$(printf '%03d' $((idx + 1))).pcm"
        flog "[准备 $((idx + 1))/${#SONGS[@]}] $(basename "$file") → 16kHz mono PCM"
        ffmpeg -nostdin -hide_banner -loglevel warning -y -i "$file" \
            -af "volume=$VOLUME" -ar 16000 -ac 1 -c:a pcm_s16le -f s16le "$pcm" >> "$CAP_LOG" 2>&1
        bytes=$(stat -c%s "$pcm")
        [ "$bytes" -gt 0 ] || { echo "[ERROR] 转换后 PCM 为空：$file" >&2; return 1; }
        duration=$(awk "BEGIN{printf \"%.6f\", $bytes/32000}")
        DURATIONS+=("$duration")
        flog "  播放时长：${duration}s"
    done

    flog "[预检] $BOARD_IP:7355 和 7356"
    nc -z -w2 "$BOARD_IP" 7355 || { flog "[ERROR] 采集端口不可达"; return 1; }
    nc -z -w2 "$BOARD_IP" 7356 || { flog "[ERROR] 播放端口不可达"; return 1; }

    local cycle song_stem rec csv check_log cap_pid record_sec timeout_sec free_mb status failures=0
    local capture_ok play_ok check_ok
    for ((cycle = 1; cycle <= ROUNDS; cycle++)); do
        for idx in "${!SONGS[@]}"; do
            file="${SONGS[$idx]}"
            base="$(basename "$file")"
            song_stem="$(printf '第%03d轮_%02d_%s' "$cycle" $((idx + 1)) "${base%.*}")"
            rec="$OUTDIR/$song_stem.flac"
            csv="$OUTDIR/reports_csv/$song_stem.csv"
            check_log="$OUTDIR/check_logs/$song_stem.log"
            duration="${DURATIONS[$idx]}"
            record_sec=$(awk "BEGIN{printf \"%.6f\", $PRE_ROLL+$duration+$POST_ROLL}")
            timeout_sec=$(awk "BEGIN{printf \"%d\", $record_sec+21}")
            free_mb=$(df -Pm "$OUTDIR" | awk 'NR==2 {print $4}')
            if [ "$free_mb" -lt "$MIN_FREE_MB" ]; then
                flog "[ERROR] 磁盘剩余 ${free_mb}MB，低于保护阈值，停止"
                failures=$((failures + 1)); break 2
            fi

            flog "[第 $cycle/$ROUNDS 轮｜歌曲 $((idx + 1))/${#SONGS[@]}] $base"
            ( printf 'R' | timeout --signal=TERM --kill-after=5 "$timeout_sec" nc "$BOARD_IP" 7355 ) \
                | ffmpeg -nostdin -hide_banner -loglevel warning -f s16le -ar 16000 -ac 8 -i pipe:0 \
                    -t "$record_sec" -c:a flac -compression_level 5 "$rec" >> "$CAP_LOG" 2>&1 &
            cap_pid=$!
            sleep "$PRE_ROLL"

            play_ok=1
            if ! ffmpeg -nostdin -hide_banner -loglevel warning -re \
                    -f s16le -ar 16000 -ac 1 -i "$PREP_DIR/$(printf '%03d' $((idx + 1))).pcm" \
                    -c:a pcm_s16le -f s16le - 2>> "$PLAY_LOG" \
                    | nc -q 1 "$BOARD_IP" 7356 >> "$PLAY_LOG" 2>&1; then
                play_ok=0
                flog "[WARN] 播放链路异常：$base"
            fi
            wait "$cap_pid" 2>/dev/null || true

            capture_ok=1
            if ! ffprobe -v error -select_streams a:0 -show_entries stream=channels \
                    -of default=nokey=1:noprint_wrappers=1 "$rec" 2>/dev/null | awk '$1==8{ok=1} END{exit !ok}'; then
                capture_ok=0
                flog "[WARN] 录音文件无效或不是 8 通道：$rec"
            fi

            check_ok=0
            if [ "$capture_ok" -eq 1 ] && python3 "$CHECKER" "$rec" --t1-r \
                    --start "$PRE_ROLL" --duration "$duration" --csv "$csv" > "$check_log" 2>&1; then
                check_ok=1
            else
                flog "[WARN] 自动检测失败，详见：$check_log"
            fi
            status="OK"
            { [ "$play_ok" -eq 1 ] && [ "$capture_ok" -eq 1 ] && [ "$check_ok" -eq 1 ]; } || {
                status="ERROR"; failures=$((failures + 1));
            }
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                "$cycle" "$((idx + 1))" "$base" "$(basename "$rec")" \
                "${song_stem}_音频检测.txt" "$csv" "$status" >> "$MANIFEST"
            flog "  完成：$(basename "$rec")；状态=$status"
        done
    done

    python3 - "$MANIFEST" "$SUMMARY" "$((ROUNDS * ${#SONGS[@]}))" <<'PY'
import csv
import sys
from pathlib import Path
manifest, output = map(Path, sys.argv[1:3])
expected = int(sys.argv[3])
lines = ["文件夹逐首音频检测总报告", ""]
total = failures = 0
with manifest.open(encoding="utf-8") as f:
    for row in csv.reader(f, delimiter="\t"):
        if len(row) != 7:
            continue
        cycle, index, song, recording, report, csv_path, status = row
        total += 1
        lines.append(f"第{int(cycle):03d}轮｜歌曲{int(index):02d}｜{song}")
        lines.append(f"录音文件：{recording}")
        lines.append(f"详细报告：{report}")
        if status != "OK":
            failures += 1
            lines.append(f"流程状态：{status}（播放、录音或检测未完成）")
            lines.append("")
            continue
        lines.append("流程状态：完成")
        song_issues = 0
        with open(csv_path, encoding="utf-8-sig", newline="") as cf:
            for ch in csv.DictReader(cf):
                low = int(ch["low_volume_interval_count"])
                zero = int(ch["digital_zero_run_count"])
                clip = int(ch["digital_clipping_region_count"])
                count = low + zero + clip
                song_issues += count
                result = "未发现异常" if count == 0 else f"低音量{low}；数字静音{zero}；数字削波区域{clip}"
                lines.append(f"  {ch['channel']}：{result}")
        lines.append(f"本首异常数量：{song_issues}")
        lines.append("")
lines.append(f"汇总：计划检测={expected}；实际生成详细报告={total}；流程失败数={failures}；未完成={expected-total}")
output.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
print(f"总报告：{output}")
PY
    flog "全部轮次结束；流程失败数=$failures"
    [ "$failures" -eq 0 ]
}

folder_mode() {
    local MUSIC_DIR="$1"
    shift
    local BOARD_IP="192.168.0.105" OUTDIR="" VOLUME="1.0" ROUNDS=1 MIN_FREE_MB=1024
    local KEEP_ZERO=2.0 KEEP_CLIP_MS=10 CLIP_CONTEXT=2.0 MATCH_TOLERANCE=0.1 MAX_DRIFT=0.25
    local KEEP_FULL=0 CHECKER SCRIPT_DIR
    local -a EXCLUDES=() SONGS=() DURATIONS=() PCM_HASHES=() SOURCE_HASHES=()
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    CHECKER="$SCRIPT_DIR/audio_check.py"

    folder_usage_v2() {
        cat <<'EOF'
文件夹逐首模式：
  bash playrec-aec-loop.sh 音乐文件夹 -n 轮数 [参数]
  -i IP                 音频板 IP，默认 192.168.0.105
  -o 目录               新输出目录
  -v 倍数               音量，默认 1.0
  --exclude 文件名       排除文件，可重复
  --keep-full           所有歌曲均保留整段FLAC（默认按规则清理）
  --keep-zero-seconds S 整段保留静音阈值，默认 2
  --keep-clip-ms MS     整段保留连续满幅阈值，默认 10ms
  --clip-context-seconds S 异常前后切片长度，默认 2
  --match-tolerance S   跨轮同位置容差，默认 0.1
  --max-drift-seconds S 单首允许时钟漂移，默认 0.25
  --checker 路径         audio_check.py 路径
  --min-free-mb MB      磁盘保护阈值，默认 1024
EOF
    }
    while [ $# -gt 0 ]; do
        case "$1" in
            -n|--rounds) ROUNDS="$2"; shift 2 ;;
            -i|--ip) BOARD_IP="$2"; shift 2 ;;
            -o|--outdir) OUTDIR="$2"; shift 2 ;;
            -v|--volume) VOLUME="$2"; shift 2 ;;
            --exclude) EXCLUDES+=("$2"); shift 2 ;;
            --keep-full) KEEP_FULL=1; shift ;;
            --keep-zero-seconds) KEEP_ZERO="$2"; shift 2 ;;
            --keep-clip-ms) KEEP_CLIP_MS="$2"; shift 2 ;;
            --clip-context-seconds) CLIP_CONTEXT="$2"; shift 2 ;;
            --match-tolerance) MATCH_TOLERANCE="$2"; shift 2 ;;
            --max-drift-seconds) MAX_DRIFT="$2"; shift 2 ;;
            --checker) CHECKER="$2"; shift 2 ;;
            --min-free-mb) MIN_FREE_MB="$2"; shift 2 ;;
            -h|--help) folder_usage_v2; return 0 ;;
            *) echo "[ERROR] 文件夹模式不识别参数：$1" >&2; return 1 ;;
        esac
    done
    [[ "$ROUNDS" =~ ^[1-9][0-9]*$ ]] || { echo "[ERROR] -n 必须是正整数" >&2; return 1; }
    [[ "$MIN_FREE_MB" =~ ^[0-9]+$ ]] || { echo "[ERROR] --min-free-mb 必须是非负整数" >&2; return 1; }
    [[ "$VOLUME" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "[ERROR] -v 必须是 ≥ 0 的数字" >&2; return 1; }
    [ -f "$CHECKER" ] || { echo "[ERROR] 找不到检测脚本：$CHECKER" >&2; return 1; }
    MUSIC_DIR="$(cd "$MUSIC_DIR" && pwd)"
    local cmd
    for cmd in python3 nc ffmpeg ffprobe timeout awk df sort stat sha256sum; do
        command -v "$cmd" >/dev/null 2>&1 || { echo "[ERROR] 缺少命令：$cmd" >&2; return 1; }
    done
    python3 -c 'import numpy' >/dev/null 2>&1 \
        || { echo "[ERROR] Python 缺少 NumPy：sudo apt install -y python3-numpy" >&2; return 1; }

    local file base ext excluded skip
    shopt -s nullglob
    for file in "$MUSIC_DIR"/*; do
        [ -f "$file" ] || continue
        base="$(basename "$file")"; ext="${base##*.}"; ext="${ext,,}"
        case "$ext" in mp3|wav|flac|m4a|aac|ogg) ;; *) continue ;; esac
        skip=0
        for excluded in "${EXCLUDES[@]}"; do [ "$base" = "$excluded" ] && { skip=1; break; }; done
        [ "$skip" -eq 0 ] && SONGS+=("$file")
    done
    shopt -u nullglob
    [ "${#SONGS[@]}" -gt 0 ] || { echo "[ERROR] 音乐目录没有可播放文件" >&2; return 1; }
    mapfile -d '' -t SONGS < <(printf '%s\0' "${SONGS[@]}" | sort -zV)

    if [ -z "$OUTDIR" ]; then OUTDIR="./playrec_folder_$(date +%Y%m%d_%H%M%S)"; fi
    if [ -d "$OUTDIR" ] && [ -n "$(ls -A "$OUTDIR")" ]; then
        echo "[ERROR] 输出目录已存在且非空，请换一个新目录：$OUTDIR" >&2; return 1
    fi
    mkdir -p "$OUTDIR/prepared_pcm"
    OUTDIR="$(cd "$OUTDIR" && pwd)"
    local RUN_LOG="$OUTDIR/run.log" PLAY_LOG="$OUTDIR/playback.log" CAP_LOG="$OUTDIR/capture_ffmpeg.log"
    local PREP_LIST="$OUTDIR/prepared_pcm/素材清单.tsv" MANIFEST="$OUTDIR/manifest.tsv"
    : > "$RUN_LOG"; : > "$PLAY_LOG"; : > "$CAP_LOG"
    printf '歌曲序号\t源文件路径\t源文件SHA256\tPCM相对路径\tPCMSHA256\tPCM时长（秒）\t转换状态\n' > "$PREP_LIST"
    printf '轮次\t歌曲序号\t歌曲\t歌曲目录\t流程状态\n' > "$MANIFEST"
    flog_v2() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$RUN_LOG"; }
    flog_v2 "文件夹逐首模式：歌曲=${#SONGS[@]}；轮数=$ROUNDS；目录=$MUSIC_DIR；输出=$OUTDIR"
    [ "${#EXCLUDES[@]}" -eq 0 ] || flog_v2 "排除文件：${EXCLUDES[*]}"
    if awk "BEGIN{exit !($VOLUME > 1.0)}"; then flog_v2 "[WARN] 音量 ${VOLUME}x 大于1，转换时可能产生数字削波"; fi

    local idx pcm bytes duration source_sha pcm_sha
    for idx in "${!SONGS[@]}"; do
        file="${SONGS[$idx]}"; pcm="$OUTDIR/prepared_pcm/$(printf '%03d' $((idx + 1))).pcm"
        flog_v2 "[准备 $((idx + 1))/${#SONGS[@]}] $(basename "$file")"
        ffmpeg -nostdin -hide_banner -loglevel warning -y -i "$file" \
            -af "volume=$VOLUME" -ar 16000 -ac 1 -c:a pcm_s16le -f s16le "$pcm" >> "$CAP_LOG" 2>&1
        bytes=$(stat -c%s "$pcm"); [ "$bytes" -gt 0 ] || { flog_v2 "[ERROR] PCM为空"; return 1; }
        duration=$(awk "BEGIN{printf \"%.6f\", $bytes/32000}")
        source_sha=$(sha256sum "$file" | awk '{print $1}'); pcm_sha=$(sha256sum "$pcm" | awk '{print $1}')
        DURATIONS+=("$duration"); PCM_HASHES+=("$pcm_sha"); SOURCE_HASHES+=("$source_sha")
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$((idx+1))" "$file" "$source_sha" \
            "prepared_pcm/$(printf '%03d' $((idx + 1))).pcm" "$pcm_sha" "$duration" "成功" >> "$PREP_LIST"
    done
    flog_v2 "[预检] $BOARD_IP:7355 和 7356"
    nc -z -w2 "$BOARD_IP" 7355 || { flog_v2 "[ERROR] 采集端口不可达"; return 1; }
    nc -z -w2 "$BOARD_IP" 7356 || { flog_v2 "[ERROR] 播放端口不可达"; return 1; }

    local cycle round_dir song_dir rec duration record_sec timeout_sec free_mb cap_pid
    local play_status capture_status flow_status failures=0 delete_arg=""
    [ "$KEEP_FULL" -eq 0 ] && delete_arg="--delete-full"
    for ((cycle = 1; cycle <= ROUNDS; cycle++)); do
        round_dir="$OUTDIR/$(printf '第%03d轮' "$cycle")"; mkdir -p "$round_dir"
        for idx in "${!SONGS[@]}"; do
            file="${SONGS[$idx]}"; base="$(basename "$file")"
            song_dir="$round_dir/$(printf '%02d_%s' $((idx + 1)) "${base%.*}")"
            mkdir -p "$song_dir/异常片段"
            rec="$song_dir/原始录音.flac"; duration="${DURATIONS[$idx]}"
            record_sec=$(awk "BEGIN{printf \"%.6f\", 1+$duration+1}")
            timeout_sec=$(awk "BEGIN{printf \"%d\", $record_sec+21}")
            free_mb=$(df -Pm "$OUTDIR" | awk 'NR==2 {print $4}')
            if [ "$free_mb" -lt "$MIN_FREE_MB" ]; then flog_v2 "[ERROR] 磁盘保护停止"; failures=$((failures+1)); break 2; fi
            flog_v2 "[第 $cycle/$ROUNDS 轮｜歌曲 $((idx+1))/${#SONGS[@]}] $base"
            ( printf 'R' | timeout --signal=TERM --kill-after=5 "$timeout_sec" nc "$BOARD_IP" 7355 ) \
                | ffmpeg -nostdin -hide_banner -loglevel warning -f s16le -ar 16000 -ac 8 -i pipe:0 \
                    -t "$record_sec" -c:a flac -compression_level 5 "$rec" >> "$CAP_LOG" 2>&1 &
            cap_pid=$!
            sleep 1
            play_status="成功"
            if ! ffmpeg -nostdin -hide_banner -loglevel warning -re -f s16le -ar 16000 -ac 1 \
                    -i "$OUTDIR/prepared_pcm/$(printf '%03d' $((idx + 1))).pcm" \
                    -c:a pcm_s16le -f s16le - 2>> "$PLAY_LOG" | nc -q 1 "$BOARD_IP" 7356 >> "$PLAY_LOG" 2>&1; then
                play_status="失败"; failures=$((failures+1)); flog_v2 "[WARN] 播放失败：$base"
            fi
            wait "$cap_pid" 2>/dev/null || true
            capture_status="成功"
            if ! ffprobe -v error -select_streams a:0 -show_entries stream=channels \
                    -of default=nokey=1:noprint_wrappers=1 "$rec" 2>/dev/null | awk '$1==8{ok=1} END{exit !ok}'; then
                capture_status="失败"; failures=$((failures+1)); flog_v2 "[WARN] 采集失败：$base"
            fi
            flow_status="流程完成"; { [ "$play_status" = "成功" ] && [ "$capture_status" = "成功" ]; } || flow_status="流程失败"
            if python3 "$CHECKER" --song-job --song-dir "$song_dir" --output-root "$OUTDIR" \
                --pcm "$OUTDIR/prepared_pcm/$(printf '%03d' $((idx + 1))).pcm" --source "$file" \
                --source-sha256 "${SOURCE_HASHES[$idx]}" --pcm-sha256 "${PCM_HASHES[$idx]}" \
                --round-number "$cycle" --song-index "$((idx+1))" --song-name "$base" \
                --flow-status "$flow_status" --playback-status "$play_status" --capture-status "$capture_status" \
                --keep-zero-seconds "$KEEP_ZERO" --keep-clip-ms "$KEEP_CLIP_MS" \
                --clip-context-seconds "$CLIP_CONTEXT" --max-drift-seconds "$MAX_DRIFT" $delete_arg \
                >> "$RUN_LOG" 2>&1; then
                :
            elif [ -f "$song_dir/.audio_job.json" ]; then
                flog_v2 "[WARN] 本首无法得到有效检测结论，继续后续歌曲：$base"
            else
                flog_v2 "[WARN] 检测接口异常：$base"
            fi
            if [ ! -f "$song_dir/.audio_job.json" ]; then
                python3 - "$song_dir" "$OUTDIR" "$cycle" "$((idx+1))" "$base" "$flow_status" <<'PY'
import json,sys,csv
from pathlib import Path
song,root,cycle,index,name,flow=sys.argv[1:]
p=Path(song);root=Path(root)
job={"轮次":int(cycle),"歌曲序号":int(index),"歌曲名":name,"歌曲目录":str(p.relative_to(root)),
     "流程状态":flow,"播放状态":"未知","采集状态":"未知","检测状态":"检测失败","检测结论":"无法判定",
     "对齐状态":"对齐失败","完整性状态":"未知","独立异常数":0,"异常片段数":0,"是否严重":True,
     "整段是否保留":True,"清理结果":"检测接口异常，保留整段","事件":[]}
(p/'.audio_job.json').write_text(json.dumps(job,ensure_ascii=False,indent=2),encoding='utf-8')
(p/'检测记录.txt').write_text('歌曲检测记录\n检测状态：检测失败\n检测接口异常，保留整段。\n',encoding='utf-8-sig')
fields=['文件','通道','分析起点（录音秒）','分析时长（秒）','整体RMS平均电平（dBFS）','窗口最小RMS电平（dBFS）','窗口最大RMS电平（dBFS）','峰值电平（dBFS）','低音量区间数','数字静音段数','最长数字静音（秒）','满幅采样点数','数字削波原始段数','数字削波合并区域数']
with (p/'通道指标.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for ch in ['麦克风0','麦克风1','麦克风2','麦克风3','麦克风4','麦克风5','参考回采0','参考回采1']:w.writerow({'文件':'原始录音.flac','通道':ch})
PY
                failures=$((failures+1))
            fi
            printf '%s\t%s\t%s\t%s\t%s\n' "$cycle" "$((idx+1))" "$base" \
                "$(basename "$round_dir")/$(basename "$song_dir")" "$flow_status" >> "$MANIFEST"
        done
    done
    if python3 "$CHECKER" --summarize-root "$OUTDIR" --expected-total "$((ROUNDS*${#SONGS[@]}))" \
        --expected-rounds "$ROUNDS" --match-tolerance "$MATCH_TOLERANCE" | tee -a "$RUN_LOG"; then
        :
    else
        failures=$((failures+1)); flog_v2 "[ERROR] 总报告生成失败"
    fi
    # 最后一道任务门槛：无法判定不阻断后续歌曲，但整次任务必须返回非0。
    if python3 - "$OUTDIR" "$((ROUNDS*${#SONGS[@]}))" <<'PY'
from pathlib import Path
import json,sys
root=Path(sys.argv[1]);expected=int(sys.argv[2]);bad=[];paths=sorted(root.glob('第*轮/*/.audio_job.json'))
for path in paths:
    try:job=json.loads(path.read_text(encoding='utf-8'))
    except Exception as exc:
        bad.append((str(path),f'记录读取失败:{exc}'));continue
    valid=(job.get('流程状态')=='流程完成' and job.get('对齐状态') in ['对齐成功','固定范围（离线回归）']
           and job.get('完整性状态')=='完整' and job.get('检测状态')=='检测完成'
           and job.get('检测结论') in ['未发现候选','存在候选','严重异常'])
    if not valid:
        bad.append((str(path.relative_to(root)),f"流程={job.get('流程状态')}；对齐={job.get('对齐状态')}；完整={job.get('完整性状态')}；检测={job.get('检测状态')}；结论={job.get('检测结论')}"))
if len(paths)!=expected:bad.append(('任务记录数量',f'应有{expected}，实际{len(paths)}'))
for name,reason in bad:print(f'[未完成] {name}：{reason}')
print(f'最终任务校验：{"已完成" if not bad else "未完成"}；无效记录={len(bad)}')
sys.exit(1 if bad else 0)
PY
    then
        if [ "$failures" -eq 0 ]; then
            flog_v2 "全部轮次结束；任务状态=已完成；Shell流程失败数=0；prepared_pcm保留"
        else
            flog_v2 "全部轮次结束；任务状态=未完成；Shell流程失败数=$failures；prepared_pcm保留"
        fi
    else
        failures=$((failures+1)); flog_v2 "全部轮次结束；任务状态=未完成；存在无法判定或记录缺失；Shell流程失败数=$failures；prepared_pcm保留"
    fi
    [ "$failures" -eq 0 ]
}

if [ $# -gt 0 ] && [ -d "$1" ]; then
    folder_mode "$@"
    exit $?
fi

BOARD_IP="192.168.0.105"
DURATION_SEC=28800       # 默认 8 小时
SEGMENT_SEC=600          # 默认每 10 分钟一个文件
FORMAT="flac"           # flac：无损压缩；wav：体积大但兼容性更直接
VOLUME="1.0"
OUTDIR=""
MIN_FREE_MB=1024         # 剩余空间低于此值即停止，避免写满系统盘
AUDIO_FILE=""
CAP_PORT=7355
PLAY_PORT=7356
CAP_PID=""
PLAY_PID=""
STOP_REASON=""
START_EPOCH=$(date +%s)
END_EPOCH=$((START_EPOCH + DURATION_SEC))

usage() {
    cat <<'EOF'
用法：
  bash playrec-aec-loop.sh 音频.wav [参数]
  bash playrec-aec-loop.sh 音乐文件夹 -n 2 --exclude okra.flac -o ./result

文件夹逐首模式：
  第一个参数为目录时自动进入；-n 指定完整轮数，--exclude 可重复排除文件。
  每首独立录音、独立检测，文件名包含轮次，并生成总报告。

单文件连续模式参数：
  -i IP             音频板 IP，默认 192.168.0.105
  -t 秒             总运行时长，默认 28800（8 小时）
  -g 秒             单个录音分段时长，默认 600（10 分钟）
  -f flac|wav       录音格式，默认 flac（无损压缩）
  -v 倍数           播放音量，默认 1.0；大于 1 可能削波
  -o 目录           输出目录，默认 ./playrec_loop_时间戳
  --min-free-mb MB  最小磁盘剩余量，默认 1024 MB，低于此值自动停止
  -h                显示帮助

示例：
  # 先跑 60 秒、每 10 秒分段，确认链路
  bash playrec-aec-loop.sh 01_normal_20s.wav -t 60 -g 10 -o ./loop_smoke_test

  # 8 小时连续自播自录，每 10 分钟一个 FLAC
  bash playrec-aec-loop.sh 01_normal_20s.wav -t 28800 -g 600 -o ./playrec_overnight

说明：
  R 原始流约 0.92 GB/小时（未压缩）；FLAC 实际体积取决于声音内容。
  FLAC 保留全部 8 个通道，需要时可用 sox 按通道拆出。
EOF
}

log() {
    printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$RUN_LOG"
}

while [ $# -gt 0 ]; do
    case "$1" in
        -i|--ip) BOARD_IP="$2"; shift 2 ;;
        -t|--duration) DURATION_SEC="$2"; shift 2 ;;
        -g|--segment) SEGMENT_SEC="$2"; shift 2 ;;
        -f|--format) FORMAT="$2"; shift 2 ;;
        -v|--volume) VOLUME="$2"; shift 2 ;;
        -o|--outdir) OUTDIR="$2"; shift 2 ;;
        --min-free-mb) MIN_FREE_MB="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *)
            if [ -z "$AUDIO_FILE" ]; then
                AUDIO_FILE="$1"; shift
            else
                echo "[ERROR] 多余参数：$1" >&2; exit 1
            fi
            ;;
    esac
done

[ -n "$AUDIO_FILE" ] || { usage; exit 1; }
[ -f "$AUDIO_FILE" ] || { echo "[ERROR] 找不到音频：$AUDIO_FILE" >&2; exit 1; }
[[ "$DURATION_SEC" =~ ^[1-9][0-9]*$ ]] || { echo "[ERROR] -t 必须是正整数秒" >&2; exit 1; }
[[ "$SEGMENT_SEC" =~ ^[1-9][0-9]*$ ]] || { echo "[ERROR] -g 必须是正整数秒" >&2; exit 1; }
[[ "$MIN_FREE_MB" =~ ^[0-9]+$ ]] || { echo "[ERROR] --min-free-mb 必须是非负整数" >&2; exit 1; }
[[ "$VOLUME" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "[ERROR] -v 必须是 ≥ 0 的数字" >&2; exit 1; }
[[ "$FORMAT" == "flac" || "$FORMAT" == "wav" ]] || { echo "[ERROR] -f 只支持 flac 或 wav" >&2; exit 1; }

for cmd in nc ffmpeg ffprobe timeout awk df; do
    command -v "$cmd" >/dev/null 2>&1 || { echo "[ERROR] 缺少命令：$cmd" >&2; exit 1; }
done

if [ -z "$OUTDIR" ]; then
    OUTDIR="./playrec_loop_$(date +%Y%m%d_%H%M%S)"
fi
if [ -d "$OUTDIR" ] && [ -n "$(ls -A "$OUTDIR")" ]; then
    echo "[ERROR] 输出目录已存在且非空，请换一个新目录：$OUTDIR" >&2
    exit 1
fi
mkdir -p "$OUTDIR"
OUTDIR="$(cd "$OUTDIR" && pwd)"
RUN_LOG="$OUTDIR/run.log"
PLAY_LOG="$OUTDIR/playback.log"
FFMPEG_LOG="$OUTDIR/capture_ffmpeg.log"
PLAY_PCM="$OUTDIR/playback_16k_mono.pcm"
: > "$RUN_LOG"
: > "$PLAY_LOG"
: > "$FFMPEG_LOG"
END_EPOCH=$((START_EPOCH + DURATION_SEC))

RAW_BYTES_PER_SEC=$((16000 * 2 * 8))
ESTIMATED_RAW_MB=$((DURATION_SEC * RAW_BYTES_PER_SEC / 1024 / 1024))
FREE_MB=$(df -Pm "$OUTDIR" | awk 'NR==2 {print $4}')

log "============================================================"
log "连续自播自录启动"
log "音频板：$BOARD_IP；采集：R / 8ch / 16kHz / S16_LE"
log "素材：$AUDIO_FILE；音量：${VOLUME}x"
log "总时长：${DURATION_SEC}s；分段：${SEGMENT_SEC}s；格式：$FORMAT"
log "输出：$OUTDIR"
log "当前可用磁盘：${FREE_MB}MB；未压缩 8ch 估算：${ESTIMATED_RAW_MB}MB"
log "磁盘保护阈值：剩余 ${MIN_FREE_MB}MB"
log "============================================================"

if [ "$FORMAT" = "wav" ] && [ "$FREE_MB" -lt $((ESTIMATED_RAW_MB + MIN_FREE_MB)) ]; then
    log "[ERROR] WAV 所需空间加安全余量不足，未启动。请释放空间或改用 -f flac。"
    exit 1
fi
if [ "$FREE_MB" -lt $((MIN_FREE_MB + 100)) ]; then
    log "[ERROR] 可用空间不足，未启动。"
    exit 1
fi

log "[预检] 检查 $BOARD_IP:$CAP_PORT 和 $BOARD_IP:$PLAY_PORT"
timeout 2 bash -c "</dev/tcp/$BOARD_IP/$CAP_PORT" 2>/dev/null \
    || { log "[ERROR] $BOARD_IP:$CAP_PORT 不可达，chat 未运行或网络不通。"; exit 1; }
timeout 2 bash -c "</dev/tcp/$BOARD_IP/$PLAY_PORT" 2>/dev/null \
    || { log "[ERROR] $BOARD_IP:$PLAY_PORT 不可达，chat 未运行或网络不通。"; exit 1; }

log "[1/3] 播放素材转换一次 → 16kHz mono S16_LE"
if awk "BEGIN{exit !($VOLUME > 1.0)}" 2>/dev/null; then
    log "[WARN] 音量 ${VOLUME}x 大于 1，转换时可能产生数字削波。"
fi
ffmpeg -nostdin -hide_banner -loglevel warning -y -i "$AUDIO_FILE" \
    -af "volume=$VOLUME" -ar 16000 -ac 1 -c:a pcm_s16le \
    -f s16le "$PLAY_PCM" >> "$FFMPEG_LOG" 2>&1
[ -s "$PLAY_PCM" ] || { log "[ERROR] 转换后的播放 PCM 为空。"; exit 1; }

stop_processes() {
    local reason="${1:-用户停止}"
    STOP_REASON="$reason"
    trap - INT TERM
    log "正在停止：$reason"
    if [ -n "$PLAY_PID" ] && kill -0 "$PLAY_PID" 2>/dev/null; then
        kill -TERM "$PLAY_PID" 2>/dev/null || true
    fi
    if [ -n "$CAP_PID" ] && kill -0 "$CAP_PID" 2>/dev/null; then
        # 让 ffmpeg 正常关闭当前分段，尽量避免最后一个文件损坏。
        kill -INT "$CAP_PID" 2>/dev/null || true
    fi
}
trap 'stop_processes "用户中断（Ctrl+C）"' INT
trap 'stop_processes "收到 TERM 信号"' TERM

START_EPOCH=$(date +%s)
END_EPOCH=$((START_EPOCH + DURATION_SEC))
log "[2/3] 启动连续采集；ffmpeg 直接写入分段 $FORMAT"
if [ "$FORMAT" = "flac" ]; then
    CODEC="flac"
    CODEC_OPTS=(-compression_level 5)
else
    CODEC="pcm_s16le"
    CODEC_OPTS=()
fi
(
    printf 'R' | timeout --signal=TERM --kill-after=5 "$DURATION_SEC" nc "$BOARD_IP" "$CAP_PORT"
) | ffmpeg -nostdin -hide_banner -loglevel warning \
    -f s16le -ar 16000 -ac 8 -i pipe:0 \
    -c:a "$CODEC" "${CODEC_OPTS[@]}" \
    -f segment -segment_time "$SEGMENT_SEC" -reset_timestamps 1 \
    "$OUTDIR/capture_%04d.$FORMAT" >> "$FFMPEG_LOG" 2>&1 &
CAP_PID=$!

sleep 0.5

start_playback() {
    local now remaining
    now=$(date +%s)
    remaining=$((END_EPOCH - now))
    [ "$remaining" -gt 0 ] || return 1
    log "启动/重建播放连接，剩余 ${remaining}s"
    (
        timeout --signal=TERM --kill-after=5 "$remaining" bash -c '
            file="$1"; log_file="$2"; cycle=0
            while true; do
                cycle=$((cycle + 1))
                printf "[%s] cycle=%d\n" "$(date "+%F %T")" "$cycle" >> "$log_file"
                cat "$file"
            done
        ' _ "$PLAY_PCM" "$PLAY_LOG"
    ) | ffmpeg -nostdin -hide_banner -loglevel warning -re \
        -f s16le -ar 16000 -ac 1 -i pipe:0 \
        -c:a pcm_s16le -f s16le - 2>> "$PLAY_LOG" \
      | nc -q 1 "$BOARD_IP" "$PLAY_PORT" >> "$PLAY_LOG" 2>&1 &
    PLAY_PID=$!
}

log "[3/3] 按 16kHz 实时速度循环推送；连接保持，不重复转换音频"
start_playback

while kill -0 "$CAP_PID" 2>/dev/null; do
    NOW=$(date +%s)
    FREE_MB=$(df -Pm "$OUTDIR" | awk 'NR==2 {print $4}')
    if [ "$FREE_MB" -lt "$MIN_FREE_MB" ]; then
        stop_processes "磁盘剩余 ${FREE_MB}MB，低于保护阈值 ${MIN_FREE_MB}MB"
        break
    fi

    if [ "$NOW" -lt "$END_EPOCH" ] && ! kill -0 "$PLAY_PID" 2>/dev/null; then
        log "[WARN] 播放连接提前退出，2 秒后尝试重建；采集仍在继续。"
        sleep 2
        start_playback || true
    fi

    if [ $((NOW - START_EPOCH)) -gt 0 ] && [ $(((NOW - START_EPOCH) % 60)) -lt 5 ]; then
        log "运行中：已 $((NOW - START_EPOCH))s，剩余磁盘 ${FREE_MB}MB"
    fi
    sleep 5
done

if [ -n "$PLAY_PID" ] && kill -0 "$PLAY_PID" 2>/dev/null; then
    kill -TERM "$PLAY_PID" 2>/dev/null || true
fi
wait "$PLAY_PID" 2>/dev/null || true
wait "$CAP_PID" 2>/dev/null || true
CAP_PID=""
PLAY_PID=""

END_ACTUAL=$(date +%s)
shopt -s nullglob
CAPTURE_FILES=("$OUTDIR"/capture_*."$FORMAT")
VALID_CAPTURE_FILES=()
for CAPTURE_FILE in "${CAPTURE_FILES[@]}"; do
    # segment muxer 在正常结束时可能留下一个只有封装头的空文件；按实际音频包数清理。
    PACKETS=$(ffprobe -v error -count_packets -select_streams a:0 \
        -show_entries stream=nb_read_packets -of default=nokey=1:noprint_wrappers=1 \
        "$CAPTURE_FILE" 2>/dev/null || true)
    if [[ "$PACKETS" =~ ^[0-9]+$ ]] && [ "$PACKETS" -gt 0 ]; then
        VALID_CAPTURE_FILES+=("$CAPTURE_FILE")
    else
        log "清理空录音容器（无音频数据包）：$(basename "$CAPTURE_FILE")"
        rm -f -- "$CAPTURE_FILE"
    fi
done
FILE_COUNT=${#VALID_CAPTURE_FILES[@]}
shopt -u nullglob
TOTAL_SIZE=$(du -sh "$OUTDIR" | awk '{print $1}')
FINAL_FREE_MB=$(df -Pm "$OUTDIR" | awk 'NR==2 {print $4}')
log "============================================================"
log "结束：${STOP_REASON:-达到设定时长或采集流结束}"
log "实际运行：$((END_ACTUAL - START_EPOCH))s；有效分段文件数：$FILE_COUNT；目录总量：$TOTAL_SIZE"
log "最终剩余磁盘：${FINAL_FREE_MB}MB"
log "ffmpeg 日志：$FFMPEG_LOG"
log "说明：playback.log 若仅在正常停止时出现 Broken pipe，是播放连接关闭的收尾信息。"
log "============================================================"

if [ "$FILE_COUNT" -eq 0 ]; then
    log "[ERROR] 没有生成录音分段，请查看 capture_ffmpeg.log。"
    exit 2
fi
if [ "$END_ACTUAL" -lt $((END_EPOCH - 10)) ] && [ -z "$STOP_REASON" ]; then
    log "[ERROR] 采集提前结束，不能视为完整长稳测试。"
    exit 3
fi
