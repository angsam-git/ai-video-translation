import argparse
import os
import re
import sys
import json
import subprocess
import tempfile
import mmap
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Any, Dict, Iterator
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from youtube_transcript_api import YouTubeTranscriptApi

# Global config
OUTDIR = Path("tmp") 
LANG_PRIORITY = [x.strip() for x in os.getenv("TRANSCRIBE_LANG_PRIORITY", "en,en-US,en-GB").split(",") if x.strip()]
ASR_MODEL = os.getenv("TRANSCRIBE_ASR_MODEL", "medium")   # tiny/base/small/medium/large-v3
DEVICE = os.getenv("TRANSCRIBE_DEVICE", "auto")           # auto/cpu/cuda

# Global model cache for performance
_WHISPER_MODEL_CACHE: Dict[str, Any] = {}

# Performance tuning constants
MAX_WORKERS = min(32, (os.cpu_count() or 1) + 4)  # Optimal thread count
CHUNK_SIZE = 8192  # For file I/O operations
USE_MEMORY_MAPPING = True  # For large files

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

# Precompiled regex patterns for better performance
_PUNCT_BREAK = {".", "!", "?", "。", "！", "？"}
_PAUSE_BREAK_SEC = 0.60  # break sentence if gap between segments >= 600ms
_WHITESPACE_RE = re.compile(r"\s+")  # Precompiled for performance

def _read_file_optimized(file_path: Path, encoding: str = "utf-8") -> str:
    """Optimized file reading with memory mapping for large files."""
    try:
        file_size = file_path.stat().st_size
        
        # Use memory mapping for files larger than 1MB
        if USE_MEMORY_MAPPING and file_size > 1024 * 1024:
            with open(file_path, 'rb') as f:
                with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                    return mm.read().decode(encoding, errors='replace')
        else:
            # Standard reading for smaller files
            return file_path.read_text(encoding=encoding, errors='replace')
    except Exception:
        # Fallback to standard method
        return file_path.read_text(encoding=encoding, errors='replace')


def _batch_process_segments(segments: List[Segment], batch_size: int = 50) -> Iterator[List[Segment]]:
    """Yield segments in batches for more efficient processing."""
    for i in range(0, len(segments), batch_size):
        yield segments[i:i + batch_size]


def _clean_text(s: str) -> str:
    """Optimized text cleaning with precompiled regex."""
    if not s:
        return ""
    return _WHITESPACE_RE.sub(" ", s.strip())

def _ends_sentence(s: str) -> bool:
    s = _clean_text(s)
    return bool(s) and s[-1] in _PUNCT_BREAK

def segments_to_sentences_parallel(segments: List[Segment],
                                  pause_break: float = _PAUSE_BREAK_SEC,
                                  use_parallel: bool = True) -> List[Sentence]:
    """Parallel version of segments to sentences for large datasets."""
    if not segments or len(segments) < 100 or not use_parallel:
        return segments_to_sentences(segments, pause_break)
    
    # For large segment lists, process in parallel batches
    batch_size = max(50, len(segments) // MAX_WORKERS)
    batches = list(_batch_process_segments(segments, batch_size))
    
    def process_batch(batch_with_index):
        batch_idx, batch = batch_with_index
        return batch_idx, segments_to_sentences(batch, pause_break)
    
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(batches))) as executor:
        results = list(executor.map(process_batch, enumerate(batches)))
    
    # Merge results in order
    all_sentences = []
    for _, sentences in sorted(results):
        all_sentences.extend(sentences)
    
    return all_sentences


def segments_to_sentences(segments: List[Segment],
                          pause_break: float = _PAUSE_BREAK_SEC) -> List[Sentence]:
    """Merge adjacent ASR (or caption) segments into full sentences using punctuation or long gaps."""
    if not segments:  # Early exit for empty input
        return []
    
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
            # lookahead gap to next seg - optimized check
            if i + 1 < len(segments):
                gap = segments[i+1].start - seg.end
                if gap >= pause_break:
                    end_here = True
        
        if end_here:
            full = " ".join(buf_text).strip()  # Optimized join
            if full:  # Only add non-empty sentences
                out.append(Sentence(start=sent_start, end=seg.end, text=full))
            buf_text = []
            sent_start = None
        last_end = seg.end

    # tail
    if buf_text and sent_start is not None and last_end is not None:
        full = " ".join(buf_text).strip()
        if full:  # Only add non-empty sentences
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
    """Optimized caption fetching with early exits."""
    if not lang_priority:
        lang_priority = ["en"]
    
    api = YouTubeTranscriptApi()
    
    # Try direct fetch first (fastest path)
    try:
        ft = api.fetch(video_id, languages=lang_priority)
        if ft and any(getattr(seg, 'text', '').strip() for seg in ft):
            if debug:
                print(f"[DEBUG] Captions fetched directly for langs={lang_priority}")
            return ft
    except Exception as e:
        if debug:
            print(f"[DEBUG] Direct fetch failed: {type(e).__name__}: {e}")

    # Try transcript list methods
    try:
        tlist = api.list(video_id)
        
        # Try manually created first, then generated
        for finder_name in ("find_manually_created_transcript", "find_generated_transcript"):
            finder = getattr(tlist, finder_name, None)
            if finder:
                try:
                    tr = finder(lang_priority)
                    ft = tr.fetch()
                    if ft and any(getattr(seg, 'text', '').strip() for seg in ft):
                        if debug:
                            print(f"[DEBUG] Captions via {finder_name}: {tr.language_code}")
                        return ft
                except Exception as e:
                    if debug:
                        print(f"[DEBUG] {finder_name} failed: {type(e).__name__}: {e}")

        # Try translation as fallback
        target_lang = lang_priority[0]
        for tr in tlist:
            if getattr(tr, "is_translatable", False):
                try:
                    ft = tr.translate(target_lang).fetch()
                    if ft and any(getattr(seg, 'text', '').strip() for seg in ft):
                        if debug:
                            print(f"[DEBUG] Captions translated from {tr.language_code} -> {target_lang}")
                        return ft
                except Exception as e:
                    if debug:
                        print(f"[DEBUG] Translation failed: {type(e).__name__}: {e}")

        # Last resort: any available transcript
        for tr in tlist:
            try:
                ft = tr.fetch()
                if ft and any(getattr(seg, 'text', '').strip() for seg in ft):
                    if debug:
                        print(f"[DEBUG] Captions fallback: using track {tr.language_code}")
                    return ft
            except Exception:
                continue  # Skip failed tracks
                
    except Exception as e:
        if debug:
            print(f"[DEBUG] Transcript list failed: {type(e).__name__}: {e}")

    return None

def ft_to_segments(ft) -> List[Segment]:
    """Optimized conversion from FetchedTranscript to segments."""
    if not ft:
        return []
    
    segs: List[Segment] = []
    for item in ft:
        txt = _clean_text(getattr(item, "text", "") or "")
        if not txt:
            continue
        start = float(getattr(item, "start", 0.0))
        dur = float(getattr(item, "duration", 0.0))
        segs.append(Segment(text=txt, start=start, end=start+dur))
    return segs


# YouTube video download (yt-dlp)

def download_video(url: str, outdir: Path, ffmpeg_location: Optional[str], debug: bool=False) -> Tuple[Path, Path]:
    """Download full video and extract audio for transcription.
    
    Returns:
        Tuple[Path, Path]: (video_path, audio_path) - Always original_video.mp4 and original_audio.wav
    """
    # Define fixed output paths
    video_path = outdir / "original_video.mp4"
    audio_path = outdir / "original_audio.wav"
    
    # Download the full video with fixed filename
    cmd = [
        "yt-dlp",
        "--user-agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
        "--referer", "https://www.youtube.com/",
        "--add-header", "Accept-Language:en-US,en;q=0.9",
        "--sleep-interval", "1",
        "--max-sleep-interval", "3",
        "-f", "best[ext=mp4]/best",
        "-o", str(video_path),
        url
    ]
    if ffmpeg_location:
        cmd += ["--ffmpeg-location", ffmpeg_location]
    if debug:
        print("[DEBUG] Downloading video:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp video download failed: {proc.stderr.strip()}")
    
    if not video_path.exists():
        raise RuntimeError("Video download succeeded but file was not created at expected location.")
    
    if debug:
        print(f"[DEBUG] Downloaded video: {video_path}")
    
    # Extract audio from the video for transcription
    ffmpeg_bin = _which_ffbin("ffmpeg", ffmpeg_location)
    
    extract_cmd = [
        ffmpeg_bin, "-y", "-i", str(video_path),
        "-vn",  # No video
        "-acodec", "pcm_s16le",  # Uncompressed audio for best quality
        "-ar", "16000",  # 16kHz sample rate (optimal for Whisper)
        "-ac", "1",  # Mono
        str(audio_path)
    ]
    
    if debug:
        print("[DEBUG] Extracting audio:", " ".join(extract_cmd))
    
    proc = subprocess.run(extract_cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Audio extraction failed: {proc.stderr.strip()}")
    
    if debug:
        print(f"[DEBUG] Extracted audio: {audio_path}")
    
    return video_path, audio_path


def download_audio(url: str, outdir: Path, ffmpeg_location: Optional[str], debug: bool=False) -> Path:
    """Legacy function - now downloads video and returns audio path for backward compatibility."""
    _, audio_path = download_video(url, outdir, ffmpeg_location, debug)
    return audio_path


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

def parse_srt_to_segments(srt_text: str, use_streaming: bool = True) -> List[Segment]:
    """Optimized SRT parsing with streaming for large files."""
    if not srt_text.strip():
        return []
    
    # For very large SRT files, use streaming approach
    if use_streaming and len(srt_text) > 100000:  # 100KB+
        return _parse_srt_streaming(srt_text)
    
    # Standard approach for smaller files
    segs: List[Segment] = []
    blocks = re.split(r"\r?\n\r?\n", srt_text.strip(), flags=re.MULTILINE)
    
    for block in blocks:
        lines = [ln.strip("\ufeff") for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:  # Need at least timing line and text
            continue
            
        # Skip index line if present
        start_idx = 1 if lines[0].isdigit() else 0
        if start_idx >= len(lines):
            continue
            
        # Find timing line
        timing_line = None
        text_start_idx = start_idx
        
        for i in range(start_idx, min(start_idx + 2, len(lines))):  # Check first 2 lines max
            if _SRT_TS_RE.search(lines[i]):
                timing_line = lines[i]
                text_start_idx = i + 1
                break
                
        if not timing_line or text_start_idx >= len(lines):
            continue
            
        # Parse timing
        m = _SRT_TS_RE.search(timing_line)
        if not m:
            continue
            
        start = _ts_to_seconds(m.group("h"), m.group("m"), m.group("s"), m.group("ms"))
        end = _ts_to_seconds(m.group("h2"), m.group("m2"), m.group("s2"), m.group("ms2"))
        
        # Join text lines efficiently
        text_lines = lines[text_start_idx:]
        if text_lines:
            text = " ".join(ln.replace("\u2028", " ").replace("\u2029", " ") for ln in text_lines).strip()
            if text:
                segs.append(Segment(text=_clean_text(text), start=start, end=end))
                
    return segs


def _parse_srt_streaming(srt_text: str) -> List[Segment]:
    """Streaming SRT parser for large files."""
    segs: List[Segment] = []
    current_block = []
    
    for line in srt_text.splitlines():
        line = line.strip("\ufeff").strip()
        
        if not line:  # Empty line indicates block boundary
            if current_block:
                seg = _parse_srt_block(current_block)
                if seg:
                    segs.append(seg)
                current_block = []
        else:
            current_block.append(line)
    
    # Process final block
    if current_block:
        seg = _parse_srt_block(current_block)
        if seg:
            segs.append(seg)
    
    return segs


def _parse_srt_block(lines: List[str]) -> Optional[Segment]:
    """Parse a single SRT block efficiently."""
    if len(lines) < 2:
        return None
    
    # Skip index line if present
    start_idx = 1 if lines[0].isdigit() else 0
    if start_idx >= len(lines):
        return None
    
    # Find timing line (check first 2 lines max)
    timing_line = None
    text_start_idx = start_idx
    
    for i in range(start_idx, min(start_idx + 2, len(lines))):
        if _SRT_TS_RE.search(lines[i]):
            timing_line = lines[i]
            text_start_idx = i + 1
            break
    
    if not timing_line or text_start_idx >= len(lines):
        return None
    
    # Parse timing
    m = _SRT_TS_RE.search(timing_line)
    if not m:
        return None
    
    start = _ts_to_seconds(m.group("h"), m.group("m"), m.group("s"), m.group("ms"))
    end = _ts_to_seconds(m.group("h2"), m.group("m2"), m.group("s2"), m.group("ms2"))
    
    # Join text lines efficiently
    text_lines = lines[text_start_idx:]
    if text_lines:
        text = " ".join(ln.replace("\u2028", " ").replace("\u2029", " ") for ln in text_lines).strip()
        if text:
            return Segment(text=_clean_text(text), start=start, end=end)
    
    return None


# Whisper ASR

def _get_cached_whisper_model(model_size: str, device_arg: str, compute_type: str, debug: bool = False):
    """Get or create a cached Whisper model for better performance."""
    cache_key = f"{model_size}_{device_arg}_{compute_type}"
    
    if cache_key in _WHISPER_MODEL_CACHE:
        if debug:
            print(f"[DEBUG] Using cached Whisper model: {cache_key}")
        return _WHISPER_MODEL_CACHE[cache_key]
    
    # Lazy import for faster startup when ASR isn't needed
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise RuntimeError("faster-whisper not installed. Run: pip install faster-whisper")
    
    if debug:
        print(f"[DEBUG] Loading new Whisper model='{model_size}', device='{device_arg}', compute_type='{compute_type}'")
    
    model = WhisperModel(model_size, device=device_arg, compute_type=compute_type)
    _WHISPER_MODEL_CACHE[cache_key] = model
    
    return model


def whisper_transcribe(
    audio_or_video_path: Path,
    model_size: str = "medium",
    device: str = "auto",
    vad: bool = True,
    language: Optional[str] = None,
    debug: bool = False,
) -> Tuple[List[Segment], str]:
    """Optimized Whisper transcription with caching and performance tuning."""
    
    # Determine device with better error handling
    if device == "auto":
        device_arg = "cuda"
        try:
            import torch  # type: ignore
            if not torch.cuda.is_available():  # type: ignore
                device_arg = "cpu"
        except ImportError:
            device_arg = "cpu"
    else:
        device_arg = device

    compute_type = "int8_float16" if device_arg == "cuda" else "int8"
    
    # Use cached model
    model = _get_cached_whisper_model(model_size, device_arg, compute_type, debug)

    # Optimized transcription parameters
    transcribe_params = {
        "vad_filter": vad,
        "language": language,
        "beam_size": 5 if device_arg == "cuda" else 1,  # Optimize based on device
    }

    # Transcribe
    segments_iter, info = model.transcribe(
        str(audio_or_video_path),
        **transcribe_params
    )
    lang = getattr(info, "language", None) or "unknown"

    # Convert segments efficiently
    segs: List[Segment] = []
    for seg in segments_iter:
        txt = _clean_text(seg.text or "")
        if txt:  # Only add non-empty segments
            segs.append(Segment(text=txt, start=float(seg.start), end=float(seg.end)))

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
    """Optimized transcription with advanced optimizations and better flow control."""
    OUTDIR.mkdir(parents=True, exist_ok=True)
    base = OUTDIR / "transcript"

    def build_and_write_from_segments(segs: List[Segment]) -> None:
        if not segs:
            raise RuntimeError("No segments to process")
        
        # Use parallel processing for large segment lists
        sents = segments_to_sentences_parallel(segs)
            
        if not sents:
            raise RuntimeError("No sentences generated from segments")

        # Build cues more efficiently
        cues = [
            {
                "text": s.text,
                "start": s.start,
                "end": s.end,
                "duration": max(0.0, s.end - s.start)
            }
            for s in sents
        ]

        cues = adjust_cue_boundaries(cues, gap=0.3)
        write_srt_from_cues(cues, base.with_suffix(".srt"))

    # Early path determination
    is_local = is_local_media(input_arg)
    
    if is_local:
        media_path = Path(input_arg)
        segs: List[Segment] = []

        # Try embedded subtitles first (if not forcing ASR)
        if not force_asr:
            streams = ffprobe_subtitle_streams(media_path, ffmpeg_location, debug=debug)
            if streams:
                pick = pick_subtitle_stream(streams, LANG_PRIORITY)
                if pick is not None:
                    idx = pick.get("index", 0)
                    with tempfile.TemporaryDirectory() as td:
                        srt_out = Path(td) / "transcript.srt"
                        if extract_subs_to_srt(media_path, idx, srt_out, ffmpeg_location, debug=debug):
                            # Use optimized file reading
                            srt_text = _read_file_optimized(srt_out)
                            segs = parse_srt_to_segments(srt_text)
                            if debug:
                                print(f"[DEBUG] Extracted SRT → {len(segs)} segments from embedded subs.")
        
        # Fall back to ASR if needed
        if not segs:
            if debug:
                print("[DEBUG] No embedded subtitles (or empty); switching to ASR.")
            
            # Use optimized Whisper transcription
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

        build_and_write_from_segments(segs)
        return base

    else:
        # YouTube/URL path
        vid = parse_video_id(input_arg)
        segs: List[Segment] = []

        # Try captions first (if not forcing ASR)
        if not force_asr:
            if debug:
                print("[DEBUG] Trying YouTube captions path first…")
            captions_ft = fetch_captions_ft(vid, LANG_PRIORITY, debug=debug)
            if captions_ft:
                segs = ft_to_segments(captions_ft)

        # Fall back to ASR if needed
        if not segs:
            if debug:
                print("[DEBUG] No usable captions; switching to ASR.")
            
            # Download video and extract audio (keep video in output directory)
            video_path, audio_path = download_video(input_arg, OUTDIR, ffmpeg_location=ffmpeg_location, debug=debug)
            if debug:
                print(f"[DEBUG] Video saved to: {video_path}")
                print(f"[DEBUG] Audio extracted to: {audio_path}")
            
            # Use optimized Whisper transcription
            segs, detected_lang = whisper_transcribe(
                audio_path,
                model_size=ASR_MODEL,
                device=DEVICE,
                language=asr_language,
                vad=not no_vad,
                debug=debug,
            )
            if debug:
                print(f"[DEBUG] ASR language detected: {detected_lang}")

        build_and_write_from_segments(segs)
        return base

def clear_whisper_cache():
    """Clear the Whisper model cache to free memory."""
    global _WHISPER_MODEL_CACHE
    _WHISPER_MODEL_CACHE.clear()


def main():
    global OUTDIR
    
    p = argparse.ArgumentParser(
        description="Transcribe a YouTube URL or local media"
    )
    p.add_argument("input", help="YouTube URL/ID OR local media path (e.g., .mp4)")
    p.add_argument("--force-asr", action="store_true", help="Skip captions/subtitles and use Whisper directly")
    p.add_argument("--asr-language", default=None, help="Force ASR language (e.g., en); default: auto-detect")
    p.add_argument("--no-vad", action="store_true", help="Disable VAD filtering in ASR")
    p.add_argument("--ffmpeg-location", default=None, help="Path to ffmpeg bin dir or ffmpeg.exe (and ffprobe)")
    p.add_argument("--outdir", help="Output directory (default: tmp)")
    p.add_argument("--debug", action="store_true", help="Print debug info")
    p.add_argument("--clear-cache", action="store_true", help="Clear Whisper model cache after transcription")
    args = p.parse_args()

    # Set global output directory only if provided
    if args.outdir:
        OUTDIR = Path(args.outdir)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    try:
        # Use optimized transcription
        base = transcribe(
            input_arg=args.input,
            force_asr=args.force_asr,
            asr_language=args.asr_language,
            no_vad=args.no_vad,
            ffmpeg_location=args.ffmpeg_location,
            debug=args.debug,
        )

        print(f"Successfully transcribed video to: {base.with_suffix('.srt')}")

    finally:
        if args.clear_cache:
            clear_whisper_cache()
            if args.debug:
                print("[DEBUG] Cleared Whisper model cache")

if __name__ == "__main__":
    main()
