import argparse
import os
import re
import sys
import math
import subprocess
import tempfile
import tiktoken
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
from pydub import AudioSegment
from openai import OpenAI
if os.name == "nt":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ------------------------ SRT parsing / rendering ------------------------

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


# ------------------------ TXT sentence segmentation ------------------------

_SENT_SPLIT_RE = re.compile(
    r"(?<=[\.\?\!。！？])\s+"
)

def split_into_sentences(text: str) -> List[str]:
    """
    A pragmatic sentence splitter. Keeps punctuation; trims whitespace.
    """
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    parts = _SENT_SPLIT_RE.split(text)
    out = [p.strip() for p in parts if p.strip()]
    return out


# ------------------------ Token counting ------------------------

def _get_encoder(model_hint: str = "cl100k_base"):
    if not tiktoken:
        return None
    try:
        return tiktoken.encoding_for_model(model_hint)
    except Exception:
        try:
            return tiktoken.get_encoding("cl100k_base")
        except Exception:
            return None

def token_len(s: str, model_hint: str = "cl100k_base") -> int:
    enc = _get_encoder(model_hint)
    if not enc:
        # crude fallback
        return max(1, len(s) // 4)
    try:
        return len(enc.encode(s))
    except Exception:
        return max(1, len(s) // 4)


# ------------------------ Allocation: sentences → cue groups ------------------------

@dataclass
class Group:
    cue_start_idx: int          # index in cues list (inclusive)
    cue_end_idx: int            # index in cues list (inclusive)
    start_time: float           # group's start time (seconds)
    end_time: float             # group's end time (seconds)
    text_indices: Tuple[int,int]  # [sent_start, sent_end] inclusive

def build_groups(cues: List[Cue], sentences: List[str], model_hint: str, max_group_sentences: int = 3) -> List[Group]:
    """
    Greedy proportional allocator:
      - Compute total timeline duration T and total text weight W (sum tokens).
      - Walk through cues accumulating duration; walk through sentences accumulating weight.
      - Create groups where cumulative proportions roughly match, but never exceed max_group_sentences per group.
    """
    if not cues or not sentences:
        return []

    # Durations per cue
    cue_durs = [max(0.0, c.end - c.start) for c in cues]
    T = sum(cue_durs)
    if T <= 0:
        # degenerate: make one big group over all cues
        return [Group(0, len(cues)-1, cues[0].start, cues[-1].end, (0, len(sentences)-1))]

    # Token weights per sentence
    weights = [max(1, token_len(s, model_hint)) for s in sentences]
    W = sum(weights)

    groups: List[Group] = []
    s_idx = 0
    c_idx = 0

    while s_idx < len(sentences) and c_idx < len(cues):
        group_sent_start = s_idx
        group_cue_start = c_idx
        group_weight = 0
        group_time = 0.0

        # target: sentence weight proportional to remaining timeline
        # We'll pack up to max_group_sentences sentences or until proportions match "enough".
        while s_idx < len(sentences) and (s_idx - group_sent_start) < max_group_sentences:
            # Add this sentence
            group_weight += weights[s_idx]
            s_idx += 1

            # Find a minimal set of cues whose total duration reaches the proportional target
            target_time = (group_weight / W) * T

            # The time spanned by cues [group_cue_start .. c_idx] is group_time + cue_durs[c_idx]...
            # We'll expand c_idx until group_time >= target_time * fraction_remaining
            while c_idx < len(cues) and (group_time + cue_durs[c_idx]) < target_time:
                group_time += cue_durs[c_idx]
                c_idx += 1

            # If we hit cue limit, break
            if c_idx >= len(cues):
                break

            # Heuristic stop: if we've assigned at least 1 sentence and we have *some* cue time,
            # we can close this group; otherwise continue to add sentence(s).
            if (s_idx - group_sent_start) >= 1 and (c_idx - group_cue_start) >= 0:
                # If we already have enough sentences, we stop here to avoid over-packing.
                break

        # Ensure at least one cue is included
        if c_idx < len(cues):
            # include current cue in the group
            group_time += cue_durs[c_idx]
            c_idx_end = c_idx
            c_idx += 1
        else:
            # ran out of cues; cap at last
            c_idx_end = len(cues) - 1

        # finalize times
        g_start = cues[group_cue_start].start
        g_end = cues[c_idx_end].end

        groups.append(Group(
            cue_start_idx=group_cue_start,
            cue_end_idx=c_idx_end,
            start_time=g_start,
            end_time=g_end,
            text_indices=(group_sent_start, s_idx - 1)
        ))

    # If any remaining sentences or cues left unmatched, merge into last group
    if groups:
        last = groups[-1]
        if last.cue_end_idx < len(cues) - 1:
            groups[-1] = Group(
                cue_start_idx=last.cue_start_idx,
                cue_end_idx=len(cues)-1,
                start_time=last.start_time,
                end_time=cues[-1].end,
                text_indices=last.text_indices
            )
        if last.text_indices[1] < len(sentences) - 1:
            groups[-1] = Group(
                cue_start_idx=groups[-1].cue_start_idx,
                cue_end_idx=groups[-1].cue_end_idx,
                start_time=groups[-1].start_time,
                end_time=groups[-1].end_time,
                text_indices=(last.text_indices[0], len(sentences)-1)
            )
    else:
        # Edge: no groups created (shouldn't happen)
        groups = [Group(0, len(cues)-1, cues[0].start, cues[-1].end, (0, len(sentences)-1))]

    return groups


# ------------------------ OpenAI TTS ------------------------

def tts_openai_to_segment(text: str, model: str, voice: str, fmt: str) -> AudioSegment:
    """
    text -> AudioSegment using OpenAI TTS (current SDK).
    fmt: "mp3" | "wav" | "ogg"
    """
    if fmt not in ("mp3", "wav", "ogg"):
        raise ValueError("Unsupported fmt. Use 'mp3', 'wav', or 'ogg'.")

    client = OpenAI()
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / f"group.{fmt}"
        # Preferred streaming path
        try:
            with client.audio.speech.with_streaming_response.create(
                model=model,
                voice=voice,
                input=text,            # IMPORTANT: we pass only the content to speak; no filler/context.
                response_format=fmt,
            ) as resp:
                resp.stream_to_file(out)
        except Exception as e:
            # Fallback to non-streaming
            resp = client.audio.speech.create(
                model=model,
                voice=voice,
                input=text,
                response_format=fmt,
            )
            # Common payload shapes across SDK versions
            if hasattr(resp, "content"):
                out.write_bytes(resp.content)
            elif hasattr(resp, "read"):
                out.write_bytes(resp.read())
            else:
                raise RuntimeError(f"Unexpected TTS response shape: {type(resp)}") from e

        return AudioSegment.from_file(out, format=fmt)


# ------------------------ Fit group audio to window ------------------------


def _ffmpeg_atempo_chain(factor: float) -> str:
    """
    Build an atempo chain string for FFmpeg to achieve the overall factor.
    Each atempo stage must be within 0.5..2.0.
    """
    if factor <= 0:
        factor = 1.0
    stages = []
    f = factor
    # Scale via multiple 0.5..2.0 steps
    while f < 0.5:
        stages.append(0.5)
        f /= 0.5
    while f > 2.0:
        stages.append(2.0)
        f /= 2.0
    stages.append(f)
    return ",".join(f"atempo={s:.6f}" for s in stages)

def time_stretch_pitch_preserving(seg: AudioSegment, factor: float) -> AudioSegment:
    """
    Tempo change without pitch shift using ffmpeg atempo.
    factor > 1.0 => LONGER output (slower tempo)
    factor < 1.0 => SHORTER output (faster tempo)
    """
    if factor <= 0 or len(seg) == 0:
        return seg

    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.wav"
        out = Path(td) / "out.wav"
        seg.export(inp, format="wav")

        chain = _ffmpeg_atempo_chain(1.0 / factor)  
        # Note: atempo N changes *speed* by N; we want duration*factor -> speed = 1/factor

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(inp),
            "-filter:a", chain,
            str(out)
        ]
        res = subprocess.run(cmd)
        if res.returncode != 0 or not out.exists():
            # fall back to original segment if ffmpeg fails
            return seg
        return AudioSegment.from_file(out, format="wav")


def fit_to_window(segment: AudioSegment, target_ms: int,
                  soft_band=(0.90, 1.10), hard_caps=(0.80, 1.20)) -> AudioSegment:
    """
    Fit segment to target length using pitch-preserving tempo for small adjustments,
    and padding/trimming otherwise.
    """
    cur = len(segment)
    if target_ms <= 0:
        return segment[:1]
    if cur == 0:
        return AudioSegment.silent(duration=target_ms)

    ratio = cur / target_ms  # >1 => audio too long (needs slower tempo or trimming)

    # Small adjustments → use atempo to preserve pitch
    if soft_band[0] <= ratio <= soft_band[1]:
        return time_stretch_pitch_preserving(segment, factor=ratio)

    # Outside soft band: clamp to hard caps to avoid artifacts
    clamped = max(hard_caps[0], min(hard_caps[1], ratio))
    stretched = time_stretch_pitch_preserving(segment, factor=clamped)

    cur2 = len(stretched)
    if cur2 > target_ms:
        # Prefer trimming trailing silence first
        tail = stretched[-300:]
        # if tail is quiet, just cut; else cut anyway (we cannot overflow)
        return stretched[:target_ms]
    if cur2 < target_ms:
        return stretched + AudioSegment.silent(duration=target_ms - cur2)
    return stretched



# ------------------------ Slice fitted group back into cues ------------------------

def slice_group_to_cues(fitted: AudioSegment, group: Group, cues: List[Cue]) -> List[AudioSegment]:
    """
    Given a fitted group AudioSegment that spans group.start_time..group.end_time,
    cut it into slices for each cue in [cue_start_idx .. cue_end_idx].
    """
    slices: List[AudioSegment] = []
    g_start = group.start_time
    for i in range(group.cue_start_idx, group.cue_end_idx + 1):
        c = cues[i]
        # compute relative offsets in ms
        start_ms = int(round((c.start - g_start) * 1000))
        end_ms   = int(round((c.end   - g_start) * 1000))
        start_ms = max(0, start_ms)
        end_ms   = max(start_ms, end_ms)
        # guard against overflow beyond fitted length
        end_ms = min(end_ms, len(fitted))
        slices.append(fitted[start_ms:end_ms])
    return slices


# ------------------------ Main orchestration ------------------------

def main():
    ap = argparse.ArgumentParser(description="Generate aligned audio from TXT (content) + SRT (timing) with OpenAI TTS.")
    ap.add_argument("--txt", required=True, help="Cleaned/translated TXT (content truth)")
    ap.add_argument("--srt", required=True, help="SRT (timing truth)")
    ap.add_argument("--voice", default="alloy", help="OpenAI TTS voice (e.g., alloy)")
    ap.add_argument("--model", default="gpt-4o-mini-tts", help="OpenAI TTS model")
    ap.add_argument("--format", default="wav", choices=["wav", "mp3", "ogg"], help="Output audio format")
    ap.add_argument("--out", default="out/output", help="Output path prefix (folder/prefix without extension)")
    ap.add_argument("--max-group-sentences", type=int, default=3, help="Max sentences per TTS group")
    ap.add_argument("--model-hint", default="cl100k_base", help="Tokenizer model hint for token counting")
    ap.add_argument("--soft-band", default="0.90,1.10", help="Soft stretch band (min,max)")
    ap.add_argument("--hard-caps", default="0.80,1.20", help="Hard stretch caps (min,max)")
    ap.add_argument("--debug", action="store_true", help="Verbose logs")
    args = ap.parse_args()

    txt_path = Path(args.txt)
    srt_path = Path(args.srt)
    if not txt_path.exists():
        raise SystemExit(f"TXT not found: {txt_path}")
    if not srt_path.exists():
        raise SystemExit(f"SRT not found: {srt_path}")

    out_prefix = Path(args.out)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    soft_band = tuple(float(x) for x in args.soft_band.split(","))
    hard_caps = tuple(float(x) for x in args.hard_caps.split(","))

    # Load inputs
    txt = txt_path.read_text(encoding="utf-8", errors="replace").strip()
    srt_raw = srt_path.read_text(encoding="utf-8", errors="replace")
    cues = parse_srt(srt_raw)
    if not txt:
        raise SystemExit("TXT is empty.")
    if not cues:
        raise SystemExit("No cues parsed from SRT.")

    # Split TXT into sentences (content truth)
    sentences = split_into_sentences(txt)
    if not sentences:
        # fall back: treat the whole text as one sentence
        sentences = [txt]
    if args.debug:
        print(f"[DEBUG] Sentences: {len(sentences)} | Cues: {len(cues)}")

    # Build cue groups (allocation)
    groups = build_groups(
        cues=cues,
        sentences=sentences,
        model_hint=args.model_hint,
        max_group_sentences=args.max_group_sentences
    )
    if args.debug:
        print(f"[DEBUG] Groups formed: {len(groups)}")
        for gi, g in enumerate(groups):
            print(f"  - Group {gi+1}: cues {g.cue_start_idx+1}-{g.cue_end_idx+1}, "
                  f"time {g.start_time:.3f}-{g.end_time:.3f}s, "
                  f"sentences {g.text_indices[0]}..{g.text_indices[1]}")

    # Synthesize, fit, slice
    full_timeline = AudioSegment.silent(duration=0)
    cursor_ms = 0

    for gi, g in enumerate(groups):
        sent_start, sent_end = g.text_indices
        group_text = " ".join(sentences[sent_start:sent_end+1]).strip()

        if args.debug:
            print(f"[DEBUG] TTS group {gi+1}: text len {len(group_text)} chars, "
                  f"window {(g.end_time - g.start_time):.3f}s")

        # 1) TTS for the group's text (single segment)
        natural_seg = tts_openai_to_segment(group_text, model=args.model, voice=args.voice, fmt=args.format)

        # 2) Fit to group window
        target_ms = int(round((g.end_time - g.start_time) * 1000))
        fitted_seg = fit_to_window(natural_seg, target_ms, soft_band=soft_band, hard_caps=hard_caps)

        # 3) Slice fitted seg per cue and append to timeline in order
        cue_slices = slice_group_to_cues(fitted_seg, g, cues)

        # Insert leading silence if needed before this group's first cue
        if gi == 0:
            timeline_start_ms = int(round(cues[0].start * 1000))
            if timeline_start_ms > 0:
                full_timeline += AudioSegment.silent(duration=timeline_start_ms)
                cursor_ms += timeline_start_ms
        else:
            # ensure we are at group's first cue start
            target_start_ms = int(round(cues[g.cue_start_idx].start * 1000))
            if target_start_ms > cursor_ms:
                full_timeline += AudioSegment.silent(duration=target_start_ms - cursor_ms)
                cursor_ms = target_start_ms

        # Append slices for each cue in this group
        for slice_seg, i in zip(cue_slices, range(g.cue_start_idx, g.cue_end_idx + 1)):
            full_timeline += slice_seg
            cursor_ms += len(slice_seg)
            # If this cue is shorter than slice (shouldn't after fit), we already trimmed.

        # If there is a gap after the last cue of this group before next cue, add silence later in next loop iteration

    # Tail pad (in case timeline shorter than last cue end due to trimming)
    end_of_last_cue_ms = int(round(cues[-1].end * 1000))
    if cursor_ms < end_of_last_cue_ms:
        full_timeline += AudioSegment.silent(duration=end_of_last_cue_ms - cursor_ms)
        cursor_ms = end_of_last_cue_ms

    # Export
    out_path = out_prefix.with_suffix(f".{args.format}")
    full_timeline.export(out_path, format=args.format)
    print(f"Done. Wrote: {out_path}")

if __name__ == "__main__":
    main()
