import argparse
import os
import re
import sys
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from pydub import AudioSegment
from openai import OpenAI
from pydub.silence import detect_nonsilent


# Global config
OUTDIR = Path("tmp")


# UTF-8 console encoding on Windows
if os.name == "nt":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# SRT parsing

_SRT_TS_RE = re.compile(
    r"(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2}),(?P<ms>\d{3})\s*-->\s*"
    r"(?P<h2>\d{2}):(?P<m2>\d{2}):(?P<s2>\d{2}),(?P<ms2>\d{3})"
)

def _to_seconds(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

@dataclass
class Cue:
    idx: int
    start: float
    end: float
    text: str

def parse_srt(s: str) -> List[Cue]:
    cues: List[Cue] = []
    blocks = re.split(r"\r?\n\r?\n", s.strip(), flags=re.MULTILINE)
    next_idx = 1
    for block in blocks:
        lines = [ln.strip("\ufeff") for ln in block.splitlines() if ln.strip() != ""]
        if not lines:
            continue
        p = 0
        if lines[0].isdigit() and len(lines) > 1:
            p = 1
        if p >= len(lines):
            continue
        m = _SRT_TS_RE.search(lines[p])
        if not m:
            p += 1
            if p >= len(lines):
                continue
            m = _SRT_TS_RE.search(lines[p])
            p += 1
            if not m:
                continue
        else:
            p += 1
        start = _to_seconds(m.group("h"), m.group("m"), m.group("s"), m.group("ms"))
        end = _to_seconds(m.group("h2"), m.group("m2"), m.group("s2"), m.group("ms2"))
        text = " ".join(lines[p:]).replace("\u2028", " ").replace("\u2029", " ").strip()
        cues.append(Cue(next_idx, start, end, text))
        next_idx += 1
    return cues


# OpenAI TTS

def tts_openai_to_segment(text: str, model: str, voice: str, fmt: str) -> AudioSegment:
    if fmt not in ("mp3", "wav", "ogg"):
        raise ValueError("Unsupported fmt. Use 'mp3', 'wav', or 'ogg'.")

    client = OpenAI()
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / f"cue.{fmt}"
        with client.audio.speech.with_streaming_response.create(
            model=model,
            voice=voice,
            input=text,
            response_format=fmt,
        ) as resp:
            resp.stream_to_file(out)
        
        return AudioSegment.from_file(out, format=fmt)


# Helpers for compressing/expanding audio segments

def trim_silence(seg: AudioSegment, silence_thresh=-50, min_silence_len=120) -> AudioSegment:
    rngs = detect_nonsilent(seg, min_silence_len=min_silence_len, silence_thresh=silence_thresh)
    if not rngs:
        return seg
    start, end = rngs[0][0], rngs[-1][1]
    return seg[start:end]

def normalize(seg: AudioSegment, rate=24000) -> AudioSegment:
    return seg.set_frame_rate(rate).set_channels(1).set_sample_width(2)

def _ffmpeg_atempo_chain(factor: float) -> str:
    stages = []
    f = factor
    while f < 0.5:
        stages.append(0.5)
        f /= 0.5
    while f > 2.0:
        stages.append(2.0)
        f /= 2.0
    stages.append(f)
    return ",".join(f"atempo={s:.6f}" for s in stages)

def time_stretch_pitch_preserving(seg: AudioSegment, factor: float) -> AudioSegment:
    if factor <= 0 or len(seg) == 0:
        return seg
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.wav"
        out = Path(td) / "out.wav"
        seg.export(inp, format="wav")
        chain = _ffmpeg_atempo_chain(1.0 / factor)
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(inp),
            "-filter:a", chain,
            str(out)
        ]
        res = subprocess.run(cmd)
        if res.returncode != 0 or not out.exists():
            return seg
        return AudioSegment.from_file(out, format="wav")

def fit_to_window(
    segment: AudioSegment,
    target_ms: int,
    max_expand=0.25,
) -> AudioSegment:
    cur = len(segment)
    if target_ms <= 0:
        return segment[:1]
    if cur == 0:
        return AudioSegment.silent(duration=target_ms)

    factor = target_ms / cur

    # Pad when expansion limit reached
    if factor > (1.0 + max_expand):
        if cur >= target_ms:
            return segment[:target_ms]
        return segment + AudioSegment.silent(duration=target_ms - cur)

    stretched = time_stretch_pitch_preserving(segment, factor=factor)

    # Corrective nudging
    tol = 2  # ms
    diff = len(stretched) - target_ms
    if abs(diff) > tol and len(stretched) > 0:
        correction = target_ms / max(1, len(stretched))
        correction *= 0.998 if correction < 1.0 else 1.002
        stretched = time_stretch_pitch_preserving(stretched, factor=correction)

    # Final snap
    if len(stretched) > target_ms:
        return stretched[:target_ms]
    if len(stretched) < target_ms:
        return stretched + AudioSegment.silent(duration=target_ms - len(stretched))
    return stretched


def apply_autoducking(original_audio: AudioSegment, new_audio: AudioSegment, duck_factor: float = 0.3, fade_ms: int = 100) -> AudioSegment:
    """Apply autoducking: reduce original audio volume when new audio is present."""
    if len(original_audio) != len(new_audio):
        # Ensure both tracks are the same length
        max_len = max(len(original_audio), len(new_audio))
        if len(original_audio) < max_len:
            original_audio += AudioSegment.silent(duration=max_len - len(original_audio))
        if len(new_audio) < max_len:
            new_audio += AudioSegment.silent(duration=max_len - len(new_audio))
    
    # Create ducked version of original audio
    ducked_original = original_audio - (20 * (1 - duck_factor))  # Reduce volume by converting duck_factor to dB
    
    # Mix the tracks: use ducked original where new audio exists, full original elsewhere
    result = AudioSegment.empty()
    
    # Process in small chunks to create smooth transitions
    chunk_size = 100  # ms
    for i in range(0, len(original_audio), chunk_size):
        chunk_end = min(i + chunk_size, len(original_audio))
        
        orig_chunk = original_audio[i:chunk_end]
        new_chunk = new_audio[i:chunk_end]
        
        # Check if new audio has significant volume in this chunk
        if new_chunk.dBFS > -40:  # Threshold for "audio present"
            # Use ducked original + new audio
            mixed_chunk = ducked_original[i:chunk_end].overlay(new_chunk)
        else:
            # Use full original audio
            mixed_chunk = orig_chunk
        
        result += mixed_chunk
    
    return result


def overlay_audio_on_video(video_path: Path, new_audio: AudioSegment, output_path: Path, autoducking: bool = True, original_audio_path: Optional[Path] = None, debug: bool = False) -> None:
    """Overlay new audio on video with optional autoducking."""
    with tempfile.TemporaryDirectory() as td:
        temp_audio_path = Path(td) / "new_audio.wav"
        
        # Export new audio to temporary file
        new_audio.export(temp_audio_path, format="wav")
        
        # Only apply autoducking if original audio file is provided and exists
        if autoducking and original_audio_path and original_audio_path.exists():
            if debug:
                print(f"[DEBUG] Applying autoducking with original audio file: {original_audio_path}")
            
            # Load original audio directly from file
            original_audio = AudioSegment.from_file(original_audio_path)
            
            # Convert to 44.1kHz stereo to match video output
            original_audio = original_audio.set_frame_rate(44100).set_channels(2)
            
            # Apply autoducking and export mixed audio
            mixed_audio = apply_autoducking(original_audio, new_audio)
            temp_mixed_audio_path = Path(td) / "mixed_audio.wav"
            mixed_audio.export(temp_mixed_audio_path, format="wav")
            temp_audio_path = temp_mixed_audio_path
        else:
            if debug:
                if autoducking and not original_audio_path:
                    print("[DEBUG] No original audio file provided - skipping autoducking, just overlaying new audio")
                elif autoducking and not original_audio_path.exists():
                    print(f"[DEBUG] Original audio file not found: {original_audio_path} - skipping autoducking")
                else:
                    print("[DEBUG] Autoducking disabled - just overlaying new audio")
        
        # Combine video with new/mixed audio
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-i", str(video_path), "-i", str(temp_audio_path),
            "-c:v", "copy",  # Copy video stream without re-encoding
            "-c:a", "aac",   # Encode audio as AAC
            "-map", "0:v:0", "-map", "1:a:0",  # Use video from first input, audio from second
            str(output_path)
        ]
        
        if debug:
            print("[DEBUG] Combining video with audio:", " ".join(ffmpeg_cmd))
        
        proc = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to combine video with audio: {proc.stderr}")


# Cue Synthesis for each thread

def synthesize_cue(cue: Cue, model: str, voice: str, fmt: str, debug=False) -> Tuple[int, AudioSegment, float, float]:
    """Synthesize audio for a single cue with timing alignment."""
    natural_seg = tts_openai_to_segment(cue.text, model, voice, fmt)
    natural_seg = trim_silence(natural_seg)
    natural_seg = normalize(natural_seg)

    target_ms = int(round((cue.end - cue.start) * 1000))
    fitted_seg = fit_to_window(natural_seg, target_ms)
    
    if debug:
        print(f"[DEBUG] Cue {cue.idx}: text='{cue.text[:30]}...', "
              f"target={target_ms}ms, natural={len(natural_seg)}ms, fitted={len(fitted_seg)}ms")
    
    return cue.idx, fitted_seg, cue.start, cue.end


# Main

def main():
    global OUTDIR
    
    ap = argparse.ArgumentParser(description="Generate video with aligned audio from SRT with OpenAI TTS (one call per cue).")
    ap.add_argument("--srt", required=True, help="SRT file (timing + text)")
    ap.add_argument("--voice", default="alloy", help="OpenAI TTS voice")
    ap.add_argument("--model", default="gpt-4o-mini-tts", help="OpenAI TTS model")
    ap.add_argument("--format", default="wav", choices=["wav", "mp3", "ogg"], help="Output audio format")
    ap.add_argument("--outdir", help="Output directory (default: out)")
    ap.add_argument("--workers", type=int, default=5, help="Parallel TTS worker count")
    ap.add_argument("--video-input", help="Path to original video file for overlay (enables video output)")
    ap.add_argument("--audio-input", help="Path to original audio file for autoducking (optional)")
    ap.add_argument("--autoducking", action="store_true", help="Apply autoducking to reduce original audio when new audio plays")
    ap.add_argument("--debug", action="store_true", help="Verbose logs")
    args = ap.parse_args()

    # Set global output directory only if provided
    if args.outdir:
        OUTDIR = Path(args.outdir)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # Validate inputs
    srt_path = Path(args.srt)
    if not srt_path.exists():
        raise SystemExit(f"SRT not found: {srt_path}")

    out_prefix = OUTDIR / "output"

    # Parse SRT file
    srt_raw = srt_path.read_text(encoding="utf-8", errors="replace")
    cues = parse_srt(srt_raw)
    if not cues:
        raise SystemExit("No cues parsed from SRT.")

    # Run parallel synthesis
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(synthesize_cue, c, args.model, args.voice, args.format, args.debug) for c in cues]
        for f in as_completed(futures):
            idx, seg, start, end = f.result()
            results[idx] = (seg, start, end)

    # Rebuild timeline in order
    full_timeline = AudioSegment.silent(duration=0)
    cursor_ms = 0
    
    for c in cues:
        seg, start, end = results[c.idx]
        cue_start_ms = int(round(start * 1000))
        
        if cue_start_ms > cursor_ms:
            full_timeline += AudioSegment.silent(duration=cue_start_ms - cursor_ms)
            cursor_ms = cue_start_ms
            
        full_timeline += seg
        cursor_ms += len(seg)

    end_of_last_cue_ms = int(round(cues[-1].end * 1000))
    if cursor_ms < end_of_last_cue_ms:
        full_timeline += AudioSegment.silent(duration=end_of_last_cue_ms - cursor_ms)

    # Check if video input is provided
    if args.video_input:
        video_path = Path(args.video_input)
        if not video_path.exists():
            raise SystemExit(f"Video file not found: {video_path}")
        
        # Check for optional audio input for autoducking
        audio_input_path = None
        will_autoduck = False
        
        if args.audio_input:
            audio_input_path = Path(args.audio_input)
            if not audio_input_path.exists():
                print(f"Warning: Audio input file not found: {audio_input_path}. Autoducking disabled.")
                audio_input_path = None
            else:
                will_autoduck = args.autoducking
        else:
            if args.autoducking and args.debug:
                print("[DEBUG] No audio input provided. Autoducking disabled - will just overlay new audio on video.")
        
        # Output as video with audio overlay
        out_path = out_prefix.with_suffix(".mp4")
        overlay_audio_on_video(video_path, full_timeline, out_path, autoducking=args.autoducking, original_audio_path=audio_input_path, debug=args.debug)
        
        if will_autoduck:
            print(f"Done. Wrote video with autoducked audio overlay: {out_path}")
        else:
            print(f"Done. Wrote video with new audio overlay: {out_path}")
    else:
        # Output as audio file only
        out_path = out_prefix.with_suffix(f".{args.format}")
        full_timeline.export(out_path, format=args.format)
        print(f"Done. Wrote audio: {out_path}")


if __name__ == "__main__":
    main()
