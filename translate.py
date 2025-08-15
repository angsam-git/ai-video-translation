import argparse, os, re, sys, time, tiktoken
from dataclasses import dataclass
from pathlib import Path
from typing import List
from openai import OpenAI

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_MAX_CHUNK_TOKENS = 3200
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

# -------- SRT helpers --------
_SRT_TS_RE = re.compile(
    r"(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2}),(?P<ms>\d{3})\s*-->\s*(?P<h2>\d{2}):(?P<m2>\d{2}):(?P<s2>\d{2}),(?P<ms2>\d{3})"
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
        if lines:
            p = 0
            if lines[0].isdigit() and len(lines)>1:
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
        start = _ts_to_seconds(m.group("h"),m.group("m"),m.group("s"),m.group("ms"))
        end = _ts_to_seconds(m.group("h2"),m.group("m2"),m.group("s2"),m.group("ms2"))
        text = " ".join(lines[p:]).replace("\u2028"," ").replace("\u2029"," ").strip()
        cues.append(SrtCue(i,start,end,text))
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

# -------- Chunking (model-agnostic) --------
def _get_encoder(model: str):
    try:
        return tiktoken.encoding_for_model(model)
    except Exception:
        # Fallback to a broad BPE if model unknown (covers gpt-3.5/4/5 families fine)
        return tiktoken.get_encoding("cl100k_base")

def tokenize_len(text: str, model: str) -> int:
    enc = _get_encoder(model)
    if not enc:
        return max(1,len(text)//4)  # crude fallback
    return len(enc.encode(text))

def smart_chunks(text: str, model: str, max_tokens: int) -> List[str]:
    paras = re.split(r"\n{2,}", text.strip())
    chunks = []
    cur = []
    cur_tok = 0
    for p in paras:
        t = tokenize_len(p,model)
        if t > max_tokens:
            sents=re.split(r"(?<=[.!?。！？])\s+", p)
            buf = []
            buf_tok = 0
            for s in sents:
                ts = tokenize_len(s,model)
                if buf_tok+ts>max_tokens and buf:
                    chunks.append(" ".join(buf))
                    buf = [s]
                    buf_tok = ts
                else:
                    buf.append(s)
                    buf_tok += ts
            if buf: chunks.append(" ".join(buf))
            continue
        if cur_tok+t>max_tokens and cur:
            chunks.append("\n\n".join(cur))
            cur = [p]
            cur_tok = t
        else:
            cur.append(p)
            cur_tok += t
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks

# -------- LLM Wrapper Class --------
class LLM:
    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = DEFAULT_TEMPERATURE, max_retries: int = MAX_RETRIES, chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS):
        self.client = OpenAI()
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.chunk_tokens = chunk_tokens

    def _chat_once(self, system:str, user:str) -> str:
        r = self.client.chat.completions.create(
            model = self.model,
            messages = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}
                ],
            temperature = self.temperature,
        )
        return r.choices[0].message.content.strip()

    def chat(self, system:str, user: str) -> str:
        delay = 1.0
        last = None
        for _ in range(self.max_retries):
            try:
                return self._chat_once(system,user)
            except Exception as e:
                last = e
                time.sleep(delay)
                delay = min(10, delay * 2)
        raise RuntimeError(f"LLM call failed after retries: {last}")

CLEAN_SYSTEM=("You are a transcript cleaner. Fix casing and punctuation, remove obvious ASR artifacts, "
              "keep meaning faithful. Do NOT summarize or add content.")
TRANSLATE_SYSTEM=("You are a precise translator. Translate the text into the requested target language. "
                  "Preserve meaning and tone. Output only the meaningful translation.")

def llm_clean_text(llm:LLM, raw:str) -> str:
    out = []
    for ch in smart_chunks(raw, llm.model, llm.chunk_tokens):
        user = f"CLEAN this transcript chunk. Keep meaning. Do not summarize.\n\n---\n{ch}\n---"
        out.append(llm.chat(CLEAN_SYSTEM, user))
    return "\n\n".join(out).strip()

def llm_translate_text(llm:LLM, text:str, target_lang:str) -> str:
    out = []
    for ch in smart_chunks(text, llm.model, llm.chunk_tokens):
        user=f"Translate the following text to {target_lang}.\n\n---\n{ch}\n---"
        out.append(llm.chat(TRANSLATE_SYSTEM, user))
    return "\n\n".join(out).strip()

# -------- Alignment: distribute translation across SRT --------
def _split_on_word_boundary(s: str, start: int, target_len: int) -> int:
    n = len(s)
    if start >= n:
        return n
    end = min(n,start+target_len)
    if end == n:
        return n
    window = 80
    cut = end
    for i in range(end, max(start, end-window), -1):
        if s[i-1].isspace():
            cut = i
            break
    return cut

@dataclass
class SrtCueText:
    idx: int
    start: float
    end: float
    text: str

def partition_text_by_durations(text: str, cues: List[SrtCue]) -> List[str]:
    text = re.sub(r"\s+\n"," ",text.strip())
    text = re.sub(r"\s+"," ",text)
    total_chars = max(1,len(text))
    durations = [max(0.01,c.end-c.start) for c in cues]
    total_dur = sum(durations)
    weights = [(d/total_dur) if total_dur>0 else (1/len(cues)) for d in durations]
    chunks = []
    cursor = 0
    for i,w in enumerate(weights):
        if i == len(weights)-1:
            chunks.append(text[cursor:].strip())
            break
        target = int(round(w*total_chars))
        cut = _split_on_word_boundary(text,cursor,target)
        chunks.append(text[cursor:cut].strip())
        cursor=cut
    return chunks

# -------- Main --------
def main():
    ap = argparse.ArgumentParser(description="Translate with TXT (content truth) + align to SRT (timing truth).")
    ap.add_argument("--srt", required=True, help="Path to SRT timing file")
    ap.add_argument("--txt", required=True, help="Path to clean/noisy TXT content")
    ap.add_argument("--target-lang", required=True, help="Target language (e.g., es, Japanese)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="OpenAI chat model (default: gpt-4o-mini)")
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--chunk-tokens", type=int, default=DEFAULT_MAX_CHUNK_TOKENS, help="Max tokens per chunk sent to the model")
    ap.add_argument("--outdir", default=DEFAULT_OUTPUT_DIR, help="Output directory for translated files")
    args = ap.parse_args()

    srt_path = Path(args.srt)
    txt_path = Path(args.txt)

    if not srt_path.exists(): 
        raise SystemExit(f"SRT not found: {srt_path}")
    if not txt_path.exists(): 
        raise SystemExit(f"TXT not found: {txt_path}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = srt_path.stem

    srt_raw = srt_path.read_text(encoding="utf-8", errors="replace")
    cues=parse_srt(srt_raw)
    if not cues:
        raise SystemExit("No cues parsed from SRT.")
    
    raw_txt = txt_path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw_txt:
        raise SystemExit("Raw txt is empty.")

    llm = LLM(model=args.model, temperature=args.temperature, chunk_tokens=args.chunk_tokens)

    cleaned_txt = llm_clean_text(llm, raw_txt)
    #(outdir/f"{stem}.cleaned.txt").write_text(cleaned_txt, encoding="utf-8") for testing

    translated_full = llm_translate_text(llm, cleaned_txt, args.target_lang)
    (outdir/f"{stem}-translated.txt").write_text(translated_full, encoding="utf-8")

    translated_chunks = partition_text_by_durations(translated_full, cues)
    if len(translated_chunks) < len(cues):
        translated_chunks += [""]*(len(cues)-len(translated_chunks))
    elif len(translated_chunks)>len(cues):
        translated_chunks = translated_chunks[:len(cues)]

    new_cues = [SrtCue(c.idx,c.start,c.end,translated_chunks[i]) for i,c in enumerate(cues)]
    srt_out = render_srt(new_cues)

    (outdir/f"{stem}-translated.srt").write_text(srt_out, encoding="utf-8")

    print(f"Done.\n- {outdir/(stem+'-translated.txt')}\n- {outdir/(stem+'-translated.srt')}")

if __name__=="__main__": 
    main()