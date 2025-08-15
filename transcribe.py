import argparse
import os
import re
import sys
import json
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple, Any
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.formatters import TextFormatter, SRTFormatter, WebVTTFormatter

if os.name == "nt":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass



# ---- Utils -------------------------------------------------------------------
YT_ID_RE = re.compile(r"(?:v=|youtu\.be/|/shorts/|/live/)([A-Za-z0-9_-]{11})")

def parse_video_id(url_or_id: str) -> str:
    m = YT_ID_RE.search(url_or_id)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url_or_id):
        return url_or_id
    raise ValueError("Couldn't parse YouTube video ID. Pass a standard watch URL or the 11-char ID.")

def is_local_media(path_or_url: str) -> bool:
    p = Path(path_or_url)
    return p.exists() and p.is_file()

def _which_ffbin(bin_name: str, ffmpeg_location: Optional[str]) -> str:
    if ffmpeg_location:
        fp = Path(ffmpeg_location)
        if fp.is_dir():
            cand = fp / (bin_name + (".exe" if os.name == "nt" else ""))
            return str(cand)
        if fp.is_file() and bin_name.startswith("ffmpeg"):
            return str(fp)
    return bin_name  # let PATH resolve

# ---- YouTube captions path (FetchedTranscript) --------------------------------
def fetch_captions_ft(video_id: str, lang_priority: List[str], debug: bool = False):
    api = YouTubeTranscriptApi()

    try:
        ft = api.fetch(video_id, languages=list(lang_priority))
        if any(seg.text.strip() for seg in ft):
            if debug:
                print(f"[DEBUG] Captions fetched directly for langs={lang_priority}")
            return ft
    except Exception as e:
        if debug:
            print(f"[DEBUG] fetch() with preferred langs failed: {type(e).__name__}: {e}")

    try:
        tlist = api.list(video_id)

        for finder_name in ("find_manually_created_transcript", "find_generated_transcript"):
            finder = getattr(tlist, finder_name, None)
            if finder:
                try:
                    tr = finder(list(lang_priority))
                    ft = tr.fetch()
                    if any(seg.text.strip() for seg in ft):
                        if debug:
                            print(f"[DEBUG] Captions via {finder_name} with langs={lang_priority}: {tr.language_code}")
                        return ft
                except Exception as e:
                    if debug:
                        print(f"[DEBUG] {finder_name} failed: {type(e).__name__}: {e}")

        target = (list(lang_priority) or ["en"])[0]
        for tr in tlist:
            if getattr(tr, "is_translatable", False):
                try:
                    ft = tr.translate(target).fetch()
                    if any(seg.text.strip() for seg in ft):
                        if debug:
                            print(f"[DEBUG] Captions translated from {tr.language_code} -> {target}")
                        return ft
                except Exception as e:
                    if debug:
                        print(f"[DEBUG] translate({target}) failed: {type(e).__name__}: {e}")

        for tr in tlist:
            try:
                ft = tr.fetch()

                
                if any(seg.text.strip() for seg in ft):
                    if debug:
                        print(f"[DEBUG] Captions fallback: using track {tr.language_code}")
                    return ft
            except Exception as e:
                if debug:
                    print(f"[DEBUG] generic fetch on track failed: {type(e).__name__}: {e}")

    except Exception as e:
        if debug:
            print(f"[DEBUG] list(video_id) failed: {type(e).__name__}: {e}")

    return None

# ---- YouTube audio download (yt-dlp) ------------------------------------------
def download_audio(url: str, outdir: Path, ffmpeg_location: Optional[str], debug: bool=False) -> Path:
    out_tpl = str(outdir / "%(id)s.%(ext)s")
    cmd = ["yt-dlp", "-f", "bestaudio/best", "-o", out_tpl, url]
    if ffmpeg_location:
        cmd += ["--ffmpeg-location", ffmpeg_location]
    if debug:
        print("[DEBUG] Running:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {proc.stderr.strip()}")
    files = sorted(outdir.glob("*.*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise RuntimeError("Audio download succeeded but no file found.")
    if debug:
        print(f"[DEBUG] Downloaded audio: {files[0]}")
    return files[0]

# ---- Local MP4: find & extract subtitles -------------------------------------
def ffprobe_subtitle_streams(media: Path, ffmpeg_location: Optional[str], debug: bool=False) -> List[dict]:
    """
    Return a list of subtitle streams with index/codec_name/lang/title.
    """
    ffprobe_bin = _which_ffbin("ffprobe", ffmpeg_location)
    cmd = [
        ffprobe_bin, "-v", "error",
        "-select_streams", "s",
        "-show_entries", "stream=index,codec_name,codec_type:stream_tags=language,title",
        "-of", "json",
        str(media)
    ]
    if debug:
        print("[DEBUG] ffprobe:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        if debug:
            print(f"[DEBUG] ffprobe failed: {proc.stderr.strip()}")
        return []
    data = json.loads(proc.stdout or "{}")
    return data.get("streams", []) or []

def pick_subtitle_stream(streams: List[dict], lang_priority: List[str]) -> Optional[dict]:
    # Try to match language priority in tags.language
    def lang_of(s):
        tags = s.get("tags") or {}
        return (tags.get("language") or tags.get("LANGUAGE") or "").lower()
    lp = [l.lower() for l in lang_priority]
    for lang in lp:
        for s in streams:
            if lang and lang_of(s) == lang:
                return s
    # Fallback: first stream
    return streams[0] if streams else None

def extract_subs_to_srt(media: Path, stream_index: int, out_srt: Path, ffmpeg_location: Optional[str], debug: bool=False) -> bool:
    ffmpeg_bin = _which_ffbin("ffmpeg", ffmpeg_location)
    cmd = [
        ffmpeg_bin, "-y", "-i", str(media),
        "-map", f"0:s:{stream_index}",
        "-c:s", "srt",
        str(out_srt)
    ]
    if debug:
        print("[DEBUG] ffmpeg:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0 and out_srt.exists() and out_srt.stat().st_size > 0

# ---- Minimal SRT → dict segments parser --------------------------------------
_SRT_TS_RE = re.compile(
    r"(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2}),(?P<ms>\d{3})\s*-->\s*(?P<h2>\d{2}):(?P<m2>\d{2}):(?P<s2>\d{2}),(?P<ms2>\d{3})"
)

def _ts_to_seconds(h, m, s, ms) -> float:
    return int(h)*3600 + int(m)*60 + int(s) + int(ms)/1000.0

def parse_srt_to_segments(srt_text: str) -> List[dict]:
    segments: List[dict] = []
    # Split on blank lines
    blocks = re.split(r"\r?\n\r?\n", srt_text.strip(), flags=re.MULTILINE)
    for block in blocks:
        lines = [ln.strip("\ufeff") for ln in block.splitlines() if ln.strip() != ""]
        if not lines:
            continue
        # optional cue number line first
        if lines and lines[0].isdigit() and len(lines) >= 2:
            lines = lines[1:]
        if not lines:
            continue
        m = _SRT_TS_RE.search(lines[0])
        if not m:
            # Sometimes the timestamp is line 2
            if len(lines) > 1:
                m = _SRT_TS_RE.search(lines[1])
                text_lines = lines[2:]
            else:
                continue
        else:
            text_lines = lines[1:]
        if not m:
            continue
        start = _ts_to_seconds(m.group("h"), m.group("m"), m.group("s"), m.group("ms"))
        end   = _ts_to_seconds(m.group("h2"), m.group("m2"), m.group("s2"), m.group("ms2"))
        text  = " ".join(ln.replace("\u2028", " ").replace("\u2029", " ") for ln in text_lines).strip()
        if text:
            segments.append({"text": text, "start": start, "duration": max(0.0, end - start)})
    return segments

# ---- Whisper ASR --------------------------------------------------------------
def whisper_transcribe(
    audio_or_video_path: Path,
    model_size: str = "medium",
    device: str = "auto",
    word_timestamps: bool = False,
    vad: bool = True,
    language: Optional[str] = None,
    debug: bool = False,
) -> Tuple[List[dict], str]:
    from faster_whisper import WhisperModel  # lazy import

    if device == "auto":
        device_arg = "cuda"
        try:
            import torch  # type: ignore
            if not torch.cuda.is_available():  # type: ignore
                device_arg = "cpu"
        except Exception:
            device_arg = "cpu"
    else:
        device_arg = device

    compute_type = "int8_float16" if device_arg == "cuda" else "int8"
    if debug:
        print(f"[DEBUG] Loading Whisper model='{model_size}', device='{device_arg}', compute_type='{compute_type}'")

    model = WhisperModel(model_size, device=device_arg, compute_type=compute_type)

    segments_iter, info = model.transcribe(
        str(audio_or_video_path),
        vad_filter=vad,
        word_timestamps=word_timestamps,
        language=language,
    )
    lang = getattr(info, "language", None) or "unknown"

    segments: List[dict] = []
    for seg in segments_iter:
        start = float(seg.start); end = float(seg.end)
        text = (seg.text or "").strip()
        if text:
            segments.append({"text": text, "start": start, "duration": max(0.0, end - start)})

    if debug:
        print(f"[DEBUG] Whisper produced {len(segments)} segments; lang={lang}")
    return segments, lang

# ---- Manual writers for dict segments ----------------------------------------
def _srt_ts(seconds: float) -> str:
    ms = int(round((seconds - int(seconds)) * 1000))
    s = int(seconds) % 60
    m = (int(seconds) // 60) % 60
    h = int(seconds) // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def _vtt_ts(seconds: float) -> str:
    ms = int(round((seconds - int(seconds)) * 1000))
    s = int(seconds) % 60
    m = (int(seconds) // 60) % 60
    h = int(seconds) // 3600
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

def write_txt_from_dicts(segments: List[dict], outpath: Path):
    pieces = []
    for s in segments:
        t = (s.get("text", "") or "").replace("\n", " ").strip()
        if t:
            pieces.append(t)
    outpath.write_text(" ".join(pieces), encoding="utf-8")

def write_srt_from_dicts(segments: List[dict], outpath: Path):
    lines = []
    idx = 1
    for s in segments:
        t = (s.get("text", "") or "").replace("\n", " ").strip()
        if not t:
            continue
        start = float(s.get("start", 0.0))
        end = start + float(s.get("duration", 0.0))
        lines.append(str(idx))
        lines.append(f"{_srt_ts(start)} --> {_srt_ts(end)}")
        lines.append(t)
        lines.append("")
        idx += 1
    outpath.write_text("\n".join(lines), encoding="utf-8")

def write_vtt_from_dicts(segments: List[dict], outpath: Path):
    lines = ["WEBVTT", ""]
    for s in segments:
        t = (s.get("text", "") or "").replace("\n", " ").strip()
        if not t:
            continue
        start = float(s.get("start", 0.0))
        end = start + float(s.get("duration", 0.0))
        lines.append(f"{_vtt_ts(start)} --> {_vtt_ts(end)}")
        lines.append(t)
        lines.append("")
    outpath.write_text("\n".join(lines), encoding="utf-8")

# ---- Orchestration ------------------------------------------------------------
def transcribe(
    input_arg: str,
    outdir: Path,
    lang_priority: List[str],
    force_asr: bool,
    asr_model: str,
    device: str,
    word_timestamps: bool,
    write_txt_out: bool,
    write_srt_out: bool,
    write_vtt_out: bool,
    asr_language: Optional[str],
    no_vad: bool,
    ffmpeg_location: Optional[str],
    debug: bool,
) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)

    if is_local_media(input_arg):
        # ---------- Local media ----------
        media_path = Path(input_arg)
        base = outdir / "transcript"

        used_asr = False
        dict_segments: List[dict] = []

        if not force_asr:
            # Try embedded subs
            streams = ffprobe_subtitle_streams(media_path, ffmpeg_location, debug=debug)
            if streams:
                pick = pick_subtitle_stream(streams, lang_priority)
                if pick is not None:
                    idx = pick.get("index", 0)
                    with tempfile.TemporaryDirectory() as td:
                        srt_out = Path(td) / f"transcript.srt"
                        ok = extract_subs_to_srt(media_path, idx, srt_out, ffmpeg_location, debug=debug)
                        if ok:
                            srt_text = srt_out.read_text(encoding="utf-8", errors="replace")
                            dict_segments = parse_srt_to_segments(srt_text)
                            if debug:
                                print(f"[DEBUG] Extracted SRT → {len(dict_segments)} segments from embedded subs.")
            # If no usable subs, switch to ASR
            if not dict_segments:
                if debug:
                    print("[DEBUG] No embedded subtitles (or empty); switching to ASR.")
                force_asr = True

        if force_asr:
            used_asr = True
            dict_segments, detected_lang = whisper_transcribe(
                media_path,
                model_size=asr_model,
                device=device,
                word_timestamps=word_timestamps,
                language=asr_language,
                vad=not no_vad,
                debug=debug,
            )
            if debug:
                print(f"[DEBUG] ASR language detected: {detected_lang}")

        final_count = len(dict_segments)
        if debug:
            print(f"[DEBUG] Final segment count: {final_count}")
        if final_count == 0:
            raise RuntimeError("Transcription produced 0 segments for local media. Try --force-asr, --no-vad, or check ffmpeg/ffprobe.")

        # Write outputs (dict writers)
        if write_txt_out:
            write_txt_from_dicts(dict_segments, base.with_suffix(".txt"))
        if write_srt_out:
            write_srt_from_dicts(dict_segments, base.with_suffix(".srt"))
        if write_vtt_out:
            write_vtt_from_dicts(dict_segments, base.with_suffix(".vtt"))

        return base

    else:
        # ---------- YouTube ----------
        vid = parse_video_id(input_arg)
        base = outdir / "transcript"

        used_asr = False
        captions_ft: Any = None
        dict_segments: List[dict] = []

        if not force_asr:
            if debug:
                print("[DEBUG] Trying YouTube captions path first…")
            captions_ft = fetch_captions_ft(vid, lang_priority, debug=debug)
            if captions_ft is None:
                if debug:
                    print("[DEBUG] No usable captions; switching to ASR.")
                force_asr = True

        if force_asr:
            used_asr = True
            with tempfile.TemporaryDirectory() as td:
                audio = download_audio(input_arg, Path(td), ffmpeg_location=ffmpeg_location, debug=debug)
                dict_segments, detected_lang = whisper_transcribe(
                    Path(audio),
                    model_size=asr_model,
                    device=device,
                    word_timestamps=word_timestamps,
                    language=asr_language,
                    vad=not no_vad,
                    debug=debug,
                )
                if debug:
                    print(f"[DEBUG] ASR language detected: {detected_lang}")

        final_count = (len(dict_segments) if used_asr else len(captions_ft or []))
        if debug:
            print(f"[DEBUG] Final segment count: {final_count}")
        if final_count == 0:
            raise RuntimeError("Transcription produced 0 segments for YouTube. Try --force-asr, --no-vad, or adjust languages.")

        # Write outputs
        if not used_asr:
            # Use library formatters
            if write_txt_out:
                Path(base.with_suffix(".txt")).write_text(
                    TextFormatter().format_transcript(captions_ft), encoding="utf-8"
                )
            if write_srt_out:
                Path(base.with_suffix(".srt")).write_text(
                    SRTFormatter().format_transcript(captions_ft), encoding="utf-8"
                )
            if write_vtt_out:
                Path(base.with_suffix(".vtt")).write_text(
                    WebVTTFormatter().format_transcript(captions_ft), encoding="utf-8"
                )
        else:
            # Dict writers for ASR
            if write_txt_out:
                write_txt_from_dicts(dict_segments, base.with_suffix(".txt"))
            if write_srt_out:
                write_srt_from_dicts(dict_segments, base.with_suffix(".srt"))
            if write_vtt_out:
                write_vtt_from_dicts(dict_segments, base.with_suffix(".vtt"))

        return base

# ---- CLI ---------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Transcribe a YouTube URL or local media (captions first, Whisper fallback).")
    p.add_argument("input", help="YouTube URL/ID OR local media path (e.g., .mp4)")
    p.add_argument("-o", "--outdir", default="out", help="Output directory (default: out)")
    p.add_argument("--lang-priority", default="en,en-US,en-GB", help="Comma list of preferred languages")
    p.add_argument("--force-asr", action="store_true", help="Skip captions/subtitles and use Whisper directly")
    p.add_argument("--asr-model", default="medium", help="Whisper model: tiny/base/small/medium/large-v3")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="ASR device (default auto)")
    p.add_argument("--word-timestamps", action="store_true", help="Word-level timing (ASR cost ↑)")
    p.add_argument("--txt", action="store_true", help="Write plain text transcript")
    p.add_argument("--srt", action="store_true", help="Write SRT subtitles")
    p.add_argument("--vtt", action="store_true", help="Write VTT subtitles")
    p.add_argument("--asr-language", default=None, help="Force ASR language (e.g., en); default: auto-detect")
    p.add_argument("--no-vad", action="store_true", help="Disable VAD filtering in ASR")
    p.add_argument("--ffmpeg-location", default=None, help="Path to ffmpeg bin dir or ffmpeg.exe (and ffprobe)")
    p.add_argument("--debug", action="store_true", help="Print debug info")
    args = p.parse_args()

    write_txt_out = args.txt or (not args.srt and not args.vtt)  # default to TXT if none chosen

    base = transcribe(
        input_arg=args.input,
        outdir=Path(args.outdir),
        lang_priority=[x.strip() for x in args.lang_priority.split(",") if x.strip()],
        force_asr=args.force_asr,
        asr_model=args.asr_model,
        device=args.device,
        word_timestamps=args.word_timestamps,
        write_txt_out=write_txt_out,
        write_srt_out=args.srt,
        write_vtt_out=args.vtt,
        asr_language=args.asr_language,
        no_vad=args.no_vad,
        ffmpeg_location=args.ffmpeg_location,
        debug=args.debug,
    )
    print(f"Done. Outputs at: {base}.(txt|srt|vtt)")

if __name__ == "__main__":
    main()
