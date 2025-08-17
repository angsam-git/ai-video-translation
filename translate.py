import argparse, os, re, sys, time
from dataclasses import dataclass
from pathlib import Path
from typing import List
from openai import OpenAI

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.3
DEFAULT_OUTPUT_DIR = "out"
MAX_RETRIES = 3

# UTF-8 console encoding on Windows
if os.name == "nt":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# SRT helpers
_SRT_TS_RE = re.compile(
    r"(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2}),(?P<ms>\d{3})\s*-->\s*"
    r"(?P<h2>\d{2}):(?P<m2>\d{2}):(?P<s2>\d{2}),(?P<ms2>\d{3})"
)

def _ts_to_seconds(h, m, s, ms): 
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

def _seconds_to_srt_ts(x):
    ms = int(round((x - int(x)) * 1000))
    s = int(x) % 60
    m = (int(x) // 60) % 60
    h = int(x) // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

@dataclass
class SrtCue:
    idx: int
    start: float
    end: float
    text: str

def parse_srt(s: str) -> List[SrtCue]:
    cues = []
    blocks = re.split(r"\r?\n\r?\n", s.strip(), flags=re.MULTILINE)
    i = 1
    for b in blocks:
        lines = [ln.strip("\ufeff") for ln in b.splitlines() if ln.strip()!=""]
        if not lines:
            continue
        p = 0
        if lines[0].isdigit() and len(lines) > 1:
            p = 1
        m = _SRT_TS_RE.search(lines[p])
        if not m and p + 1 < len(lines):
            m = _SRT_TS_RE.search(lines[p+1])
            p += 1
        if not m:
            continue
        start = _ts_to_seconds(m.group("h"),m.group("m"),m.group("s"),m.group("ms"))
        end   = _ts_to_seconds(m.group("h2"),m.group("m2"),m.group("s2"),m.group("ms2"))
        text  = " ".join(lines[p+1:]).strip()
        cues.append(SrtCue(i, start, end, text))
        i += 1
    return cues

def render_srt(cues:List[SrtCue]) -> str:
    out = []
    for i,c in enumerate(cues,1):
        out.append(str(i))
        out.append(f"{_seconds_to_srt_ts(c.start)} --> {_seconds_to_srt_ts(c.end)}")
        out.append(c.text.strip())
        out.append("")
    return "\n".join(out).strip()+"\n"

# LLM wrapper class
class LLM:
    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = DEFAULT_TEMPERATURE, max_retries: int = MAX_RETRIES):
        self.client = OpenAI()
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries

    def chat(self, system: str, user: str) -> str:
        delay = 1.0
        last = None
        for _ in range(self.max_retries):
            try:
                r = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user}
                    ],
                    temperature=self.temperature,
                )
                return r.choices[0].message.content.strip()
            except Exception as e:
                last = e
                time.sleep(delay)
                delay = min(10, delay*2)
        raise RuntimeError(f"LLM call failed after retries: {last}")

# Systems
CLEAN_SYSTEM = (
    "You are a transcript cleaner. Fix casing and punctuation, remove obvious ASR artifacts, "
    "keep meaning faithful. Do NOT summarize or add content."
)
TRANSLATE_SYSTEM = (
    "You are a precise translator. Translate the text into the requested target language. "
    "Preserve meaning and tone. Preserve each sentence's syllable count as closely as possible. "
    "Output only the translation matching the input syllable count as closely as possible"
)

def main():
    ap = argparse.ArgumentParser(description="Translate SRT cue-by-cue, keeping alignment 1-to-1.")
    ap.add_argument("--srt", required=True, help="Path to input SRT file")
    ap.add_argument("--target-lang", required=True, help="Target language (e.g., es, Japanese)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="OpenAI model (default: gpt-4o-mini)")
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--outdir", default=DEFAULT_OUTPUT_DIR)
    args = ap.parse_args()

    srt_path = Path(args.srt)
    if not srt_path.exists():
        raise SystemExit(f"SRT not found: {srt_path}")

    srt_raw = srt_path.read_text(encoding="utf-8", errors="replace")
    cues = parse_srt(srt_raw)
    if not cues:
        raise SystemExit("No cues parsed from SRT.")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = srt_path.stem

    llm = LLM(model=args.model, temperature=args.temperature)

    new_cues = []
    for cue in cues:
        if not cue.text.strip():
            new_cues.append(cue)
            continue
        cleaned = llm.chat(CLEAN_SYSTEM, f"Clean this transcript text:\n\n{cue.text}")
        translated = llm.chat(TRANSLATE_SYSTEM, f"Matching the sentence syllable count as closely as possible, translate this to {args.target_lang}:\n\n{cleaned}")
        new_cues.append(SrtCue(cue.idx, cue.start, cue.end, translated))

    srt_out = render_srt(new_cues)
    out_path = outdir / f"{stem}-translated.srt"
    out_path.write_text(srt_out, encoding="utf-8")

    print(f"Successfully translated transcript to: {out_path}")

if __name__ == "__main__":
    main()
