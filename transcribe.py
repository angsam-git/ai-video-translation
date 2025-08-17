import argparse
import os
import re
import sys
import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Any
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.formatters import TextFormatter, SRTFormatter  # kept for fallback if you want

# Global config
OUTDIR = Path(os.getenv("TRANSCRIBE_OUTDIR", "out"))
LANG_PRIORITY = [x.strip() for x in os.getenv("TRANSCRIBE_LANG_PRIORITY", "en,en-US,en-GB").split(",") if x.strip()]
ASR_MODEL = os.getenv("TRANSCRIBE_ASR_MODEL", "medium")   # tiny/base/small/medium/large-v3
DEVICE = os.getenv("TRANSCRIBE_DEVICE", "auto")           # auto/cpu/cuda

# UTF-8 console encoding on Windows
if os.name == "nt":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Utils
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

# Data structs
@dataclass
class Segment:
    text: str
    start: float
    end: float

@dataclass
class Sentence:
    start: float
    end: float
    text: str

# Sentence merging (segment-based)
_PUNCT_BREAK = {".", "!", "?", "。", "！", "？"}
_PAUSE_BREAK_SEC = 0.60  # break sentence if gap between segments >= 600ms

def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def _ends_sentence(s: str) -> bool:
    s = _clean_text(s)
    return bool(s) and s[-1] in _PUNCT_BREAK

def segments_to_sentences(segments: List[Segment],
                          pause_break: float = _PAUSE_BREAK_SEC) -> List[Sentence]:
    """Merge adjacent ASR (or caption) segments into full sentences using punctuation or long gaps."""
    out: List[Sentence] = []
    buf_text = []
    sent_start = None
    last_end = None

    for i, seg in enumerate(segments):
        t = _clean_text(seg.text)
        if not t:
            continue
        if sent_start is None:
            sent_start = seg.start
        buf_text.append(t)

        end_here = False
        if _ends_sentence(t):
            end_here = True
        else:
            # lookahead gap to next seg
            if i + 1 < len(segments):
                gap = max(0.0, segments[i+1].start - seg.end)
                if gap >= pause_break:
                    end_here = True
        if end_here:
            full = _clean_text(" ".join(buf_text))
            out.append(Sentence(start=sent_start, end=seg.end, text=full))
            buf_text = []
            sent_start = None
        last_end = seg.end

    # tail
    if buf_text and sent_start is not None and last_end is not None:
        full = _clean_text(" ".join(buf_text))
        out.append(Sentence(start=sent_start, end=last_end, text=full))

    return out

DEFAULT_CPS = 13.0      # chars/sec
MAX_CHARS_PER_CUE = 84  # ~2 lines × 42 chars
MIN_DUR = 1.0           # sec
MAX_DUR = 7.0           # sec

def _split_text_by_budget(text: str, budget: int) -> List[str]:
    text = _clean_text(text)
    if not text:
        return []
    out, cur = [], []
    cur_len = 0
    for tok in text.split(" "):
        add = len(tok) + (1 if cur else 0)
        if cur_len + add > budget and cur:
            out.append(" ".join(cur))
            cur, cur_len = [tok], len(tok)
        else:
            cur.append(tok)
            cur_len += add
    if cur:
        out.append(" ".join(cur))
    return out

def sentence_to_cues(sent: Sentence,
                     cps: float = DEFAULT_CPS,
                     max_chars_per_cue: int = MAX_CHARS_PER_CUE,
                     min_dur: float = MIN_DUR,
                     max_dur: float = MAX_DUR) -> List[dict]:
    """
    Split one sentence into 1..N cues. Durations are proportional to char count
    and clamped, but total equals the sentence span. No word-boundary snapping (no word times).
    """
    chunks = _split_text_by_budget(sent.text, max_chars_per_cue)
    if not chunks:
        return []
    S = max(0.0, sent.end - sent.start)
    if S <= 0.0:
        # zero/negative span: make a tiny cue
        return [{"text": chunks[0], "start": sent.start, "duration": 0.01}]

    # initial desired durations by cps, clamped
    desired = [max(min_dur, min(max_dur, max(0.01, len(c)/max(1e-6, cps)))) for c in chunks]
    # scale to sentence span
    total_desired = sum(desired) or 1.0
    scale = S / total_desired
    desired = [d * scale for d in desired]

    # build cues linearly over the sentence span
    cues = []
    t = sent.start
    for i, c in enumerate(chunks):
        dur = desired[i]
        # ensure we don't exceed sentence end on accumulation
        if i == len(chunks) - 1:
            end_t = sent.end
        else:
            end_t = min(sent.end, t + dur)
        cues.append({"text": c, "start": t, "duration": max(0.0, end_t - t)})
        t = end_t
    return cues

def adjust_cue_boundaries(cues: List[dict], gap: float = 0.3) -> List[dict]:
    if not cues:
        return cues
    half = gap / 2.0

    for i in range(len(cues) - 1):
        c1 = cues[i]
        c2 = cues[i + 1]

        s1, e1 = c1["start"], c1["end"]
        s2, e2 = c2["start"], c2["end"]

        if (s2 - e1) >= gap:
            continue

        mid = 0.5 * (e1 + s2)
        new_e1 = max(s1, mid - half)
        new_s2 = min(e2, mid + half)

        c1["end"] = new_e1
        c1["duration"] = max(0.0, new_e1 - s1)

        c2["start"] = new_s2
        c2["duration"] = max(0.0, e2 - new_s2)

    return cues


# YouTube captions path (FetchedTranscript)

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

def ft_to_segments(ft) -> List[Segment]:
    segs: List[Segment] = []
    for item in ft:
        txt = _clean_text(getattr(item, "text", "") or "")
        if not txt:
            continue
        start = float(getattr(item, "start", 0.0))
        dur = float(getattr(item, "duration", 0.0))
        segs.append(Segment(text=txt, start=start, end=start+dur))
    return segs


# YouTube audio download (yt-dlp)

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


# Local MP4: find & extract subtitles

def ffprobe_subtitle_streams(media: Path, ffmpeg_location: Optional[str], debug: bool=False) -> List[dict]:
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
    def lang_of(s):
        tags = s.get("tags") or {}
        return (tags.get("language") or tags.get("LANGUAGE") or "").lower()
    lp = [l.lower() for l in lang_priority]
    for lang in lp:
        for s in streams:
            if lang and lang_of(s) == lang:
                return s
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

# Minimal SRT
_SRT_TS_RE = re.compile(
    r"(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2}),(?P<ms>\d{3})\s*-->\s*(?P<h2>\d{2}):(?P<m2>\d{2}):(?P<s2>\d{2}),(?P<ms2>\d{3})"
)

def _ts_to_seconds(h, m, s, ms) -> float:
    return int(h)*3600 + int(m)*60 + int(s) + int(ms)/1000.0

def parse_srt_to_segments(srt_text: str) -> List[Segment]:
    segs: List[Segment] = []
    blocks = re.split(r"\r?\n\r?\n", srt_text.strip(), flags=re.MULTILINE)
    for block in blocks:
        lines = [ln.strip("\ufeff") for ln in block.splitlines() if ln.strip() != ""]
        if not lines:
            continue
        if lines and lines[0].isdigit() and len(lines) >= 2:
            lines = lines[1:]
        if not lines:
            continue
        m = _SRT_TS_RE.search(lines[0])
        if not m:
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
            segs.append(Segment(text=_clean_text(text), start=start, end=end))
    return segs


# Whisper ASR

def whisper_transcribe(
    audio_or_video_path: Path,
    model_size: str = "medium",
    device: str = "auto",
    vad: bool = True,
    language: Optional[str] = None,
    debug: bool = False,
) -> Tuple[List[Segment], str]:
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
        language=language,
    )
    lang = getattr(info, "language", None) or "unknown"

    segs: List[Segment] = []
    for seg in segments_iter:
        txt = _clean_text(seg.text or "")
        if not txt:
            continue
        start = float(seg.start); end = float(seg.end)
        segs.append(Segment(text=txt, start=start, end=end))

    if debug:
        print(f"[DEBUG] Whisper produced {len(segs)} segments; lang={lang}")
    return segs, lang


# Writers

def _srt_ts(seconds: float) -> str:
    ms = int(round((seconds - int(seconds)) * 1000))
    s = int(seconds) % 60
    m = (int(seconds) // 60) % 60
    h = int(seconds) // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def write_txt_from_sentences(sents: List[Sentence], outpath: Path):
    outpath.write_text(" ".join(_clean_text(s.text) for s in sents if _clean_text(s.text)), encoding="utf-8")

def write_srt_from_cues(cues: List[dict], outpath: Path):
    lines = []
    idx = 1
    for cu in cues:
        t = _clean_text(cu.get("text", ""))
        if not t:
            continue
        start = float(cu.get("start", 0.0))
        end = start + float(cu.get("duration", 0.0))
        lines.append(str(idx))
        lines.append(f"{_srt_ts(start)} --> {_srt_ts(end)}")
        lines.append(t)
        lines.append("")
        idx += 1
    
    outpath.write_text("\n".join(lines), encoding="utf-8")


# Transcribe

def transcribe(
    input_arg: str,
    force_asr: bool,
    asr_language: Optional[str],
    no_vad: bool,
    ffmpeg_location: Optional[str],
    debug: bool,
) -> Path:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    base = OUTDIR / "transcript"

    def build_and_write_from_segments(segs: List[Segment]):
        sents = segments_to_sentences(segs)

        write_txt_from_sentences(sents, base.with_suffix(".txt"))

        cues: List[dict] = []
        for s in sents:
            cues.append({
                "text": s.text,
                "start": s.start,
                "end": s.end,
                "duration": max(0.0, s.end - s.start)
            })

        cues = adjust_cue_boundaries(cues, gap=0.3)

        write_srt_from_cues(cues, base.with_suffix(".srt"))


    if is_local_media(input_arg):
        media_path = Path(input_arg)
        segs: List[Segment] = []

        if not force_asr:
            streams = ffprobe_subtitle_streams(media_path, ffmpeg_location, debug=debug)
            if streams:
                pick = pick_subtitle_stream(streams, LANG_PRIORITY)
                if pick is not None:
                    idx = pick.get("index", 0)
                    with tempfile.TemporaryDirectory() as td:
                        srt_out = Path(td) / "transcript.srt"
                        ok = extract_subs_to_srt(media_path, idx, srt_out, ffmpeg_location, debug=debug)
                        if ok:
                            srt_text = srt_out.read_text(encoding="utf-8", errors="replace")
                            segs = parse_srt_to_segments(srt_text)
                            if debug:
                                print(f"[DEBUG] Extracted SRT → {len(segs)} segments from embedded subs.")
        if not segs:
            if debug:
                print("[DEBUG] No embedded subtitles (or empty); switching to ASR.")
            segs, detected_lang = whisper_transcribe(
                media_path,
                model_size=ASR_MODEL,
                device=DEVICE,
                language=asr_language,
                vad=not no_vad,
                debug=debug,
            )
            if debug:
                print(f"[DEBUG] ASR language detected: {detected_lang}")

        if not segs:
            raise RuntimeError("No subtitles extracted and ASR produced 0 segments.")

        build_and_write_from_segments(segs)
        return base

    else:
        vid = parse_video_id(input_arg)
        segs: List[Segment] = []
        captions_ft: Any = None

        if not force_asr:
            if debug:
                print("[DEBUG] Trying YouTube captions path first…")
            captions_ft = fetch_captions_ft(vid, LANG_PRIORITY, debug=debug)
            if captions_ft is not None:
                segs = ft_to_segments(captions_ft)

        if not segs:
            if debug:
                print("[DEBUG] No usable captions; switching to ASR.")
            with tempfile.TemporaryDirectory() as td:
                audio = download_audio(input_arg, Path(td), ffmpeg_location=ffmpeg_location, debug=debug)
                segs, detected_lang = whisper_transcribe(
                    Path(audio),
                    model_size=ASR_MODEL,
                    device=DEVICE,
                    language=asr_language,
                    vad=not no_vad,
                    debug=debug,
                )
                if debug:
                    print(f"[DEBUG] ASR language detected: {detected_lang}")

        if not segs:
            raise RuntimeError("Transcription produced 0 segments for YouTube.")

        build_and_write_from_segments(segs)
        return base

def main():
    p = argparse.ArgumentParser(
        description="Transcribe a YouTube URL or local media (captions first, Whisper fallback). "
                    "Always writes transcript.txt and transcript.srt. "
                    "Globals control outdir/lang-priority/asr-model/device."
    )
    p.add_argument("input", help="YouTube URL/ID OR local media path (e.g., .mp4)")
    p.add_argument("--force-asr", action="store_true", help="Skip captions/subtitles and use Whisper directly")
    p.add_argument("--asr-language", default=None, help="Force ASR language (e.g., en); default: auto-detect")
    p.add_argument("--no-vad", action="store_true", help="Disable VAD filtering in ASR")
    p.add_argument("--ffmpeg-location", default=None, help="Path to ffmpeg bin dir or ffmpeg.exe (and ffprobe)")
    p.add_argument("--debug", action="store_true", help="Print debug info")
    args = p.parse_args()

    base = transcribe(
        input_arg=args.input,
        force_asr=args.force_asr,
        asr_language=args.asr_language,
        no_vad=args.no_vad,
        ffmpeg_location=args.ffmpeg_location,
        debug=args.debug,
    )
    print(f"Successfully transcribed video to: {base.with_suffix('.txt')} and {base.with_suffix('.srt')}")

if __name__ == "__main__":
    main()
