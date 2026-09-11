"""
FixO WER harness (Phase 1.6) — measures fixo_ear transcription accuracy.

Pipeline per phrase: `say` renders reference audio (Daniel, 16 kHz) ->
fixo_ear file mode -> the SAME accuracy pipeline production uses (bias
rescoring + learned corrections, Phase 1.4) -> compound-aware WER against
the reference.

Compound-aware normalization is symmetric: both reference and hypothesis are
tokenized, single tokens are fuzzy-mapped to known domain compounds
("abra" -> "abrar"), and adjacent token pairs whose concatenation fuzzy-matches
a compound are merged ("open code" -> "opencode", "sq live" -> "sqlite").
This measures semantic/intent accuracy — what a voice assistant is judged on —
without hand-coding hypothesis variants.

Gate: corpus WER < 8% (target of the Phase 1 acceptance criteria).

Usage:
    .venv/bin/python stt_wer.py [--phrases tests/data/wer_phrases.txt] [--verbose]
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import stt
import stt_accuracy

REPO = Path(__file__).parent
DEFAULT_PHRASES = REPO / "tests" / "data" / "wer_phrases.txt"
VOICE = "Daniel"

# Domain vocabulary whose "correct" spelling is idiosyncratic (proper nouns).
DOMAIN_COMPOUNDS = [
    "opencode", "fastapi", "websocket", "sqlite", "litellm", "threejs",
    "fixo", "jarvis", "ollama", "gemini", "whisper", "typescript",
    "openai", "applescript", "github",
]
COMPOUND_RATIO = 0.8
_FILLER = r"\b(um|uh|erm|ah)\b"


def _compounds() -> list[str]:
    """Domain compounds + live bias vocabulary (apps, projects, user name)."""
    terms = list(DOMAIN_COMPOUNDS)
    for t in stt_accuracy.get_bias_terms():
        c = re.sub(r"[^a-z0-9]", "", t.lower())
        if len(c) >= 4 and c not in terms:
            terms.append(c)
    return terms


def normalize(text: str, compounds: list[str] | None = None) -> list[str]:
    """Lowercase, strip punctuation/fillers, then compound-aware token mapping."""
    t = text.lower()
    t = re.sub(r"[,.!?;:'\"()\[\]]", " ", t)
    t = re.sub(_FILLER, " ", t)
    toks = t.split()
    if compounds is None:
        compounds = _compounds()
    low = [c.lower() for c in compounds]

    # single tokens fuzzy-mapped to compounds (proper-noun mishearing)
    mapped = []
    for tok in toks:
        best = None
        for c in low:
            if tok == c:
                best = c
                break
            r = difflib.SequenceMatcher(None, tok, c).ratio()
            if r >= COMPOUND_RATIO and (best is None or r > best[1]):
                best = (c, r)
        mapped.append(best[0] if isinstance(best, tuple) else (best or tok))

    # merge adjacent pairs whose concatenation fuzzy-matches a compound
    out: list[str] = []
    i = 0
    while i < len(mapped):
        if i + 1 < len(mapped):
            joined = mapped[i] + mapped[i + 1]
            best = None
            for c in low:
                r = difflib.SequenceMatcher(None, joined, c).ratio()
                if r >= COMPOUND_RATIO and (best is None or r > best[1]):
                    best = (c, r)
            if best:
                out.append(best[0])
                i += 2
                continue
        out.append(mapped[i])
        i += 1
    return out


def wer(ref: list[str], hyp: list[str]) -> float:
    """Levenshtein word error rate."""
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


def synthesize(phrase: str, out: Path) -> None:
    res = subprocess.run(
        ["say", "-v", VOICE, "-o", str(out), "--data-format=LEI16@16000", phrase],
        capture_output=True, text=True, timeout=60,
    )
    if res.returncode != 0 or not out.exists():
        raise RuntimeError(f"say failed for {phrase!r}: {res.stderr[:200]}")


def production_text(events: list[dict]) -> tuple[str, list[dict]]:
    """Run the transcript through the same accuracy pipeline as the live pump."""
    ends = [e for e in events if e.get("type") == "utterance_end"]
    if not ends:
        return "", []
    end = ends[-1]
    words = end.get("words") or []
    res = stt_accuracy.rescore_utterance(words)
    text = (res["text"] or end.get("text", "")).strip()
    text = stt_accuracy.apply_corrections(text)
    return text, res["fixes"]


async def run_menu(phrases: list[str], verbose: bool = False) -> dict:
    results = []
    total_ref = total_err = 0
    t_start = time.time()
    tmpdir = tempfile.mkdtemp(prefix="fixo_wer_")
    for idx, phrase in enumerate(phrases):
        wav = Path(tmpdir) / f"p{idx:03d}.wav"
        synthesize(phrase, wav)
        try:
            events = await stt.transcribe_file(wav, timeout_s=90)
        except Exception as e:
            ref = normalize(phrase)
            results.append({"phrase": phrase, "hyp": "", "wer": 1.0, "error": str(e)})
            total_ref += len(ref)
            total_err += len(ref)
            continue
        hyp_text, fixes = production_text(events)
        ref = normalize(phrase)
        hyp = normalize(hyp_text)
        w = wer(ref, hyp)
        total_ref += len(ref)
        total_err += round(w * len(ref))
        results.append({"phrase": phrase, "hyp": hyp_text, "wer": round(w, 3), "fixes": fixes})
        if verbose:
            fx = f"  fixes={fixes}" if fixes else ""
            print(f"[{idx + 1:02d}/{len(phrases)}] WER={w:.2f}  {phrase!r} -> {hyp_text!r}{fx}")
        wav.unlink(missing_ok=True)

    corpus_wer = (total_err / total_ref) if total_ref else 1.0
    perfect = sum(1 for r in results if r["wer"] == 0.0)
    return {
        "corpus_wer": round(corpus_wer, 4),
        "perfect": perfect,
        "total": len(results),
        "per_phrase": results,
        "wall_s": round(time.time() - t_start, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phrases", default=str(DEFAULT_PHRASES))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    phrases = [
        ln.strip()
        for ln in Path(args.phrases).read_text().splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    report = asyncio.run(run_menu(phrases, verbose=args.verbose))
    print(f"\nCorpus WER: {report['corpus_wer'] * 100:.2f}%  "
          f"({report['perfect']}/{report['total']} perfect)  "
          f"wall={report['wall_s']}s")
    worst = sorted(report["per_phrase"], key=lambda r: -r["wer"])[:5]
    print("Worst 5:")
    for r in worst:
        print(f"  WER={r['wer']:.2f}  {r['phrase']!r} -> {r['hyp']!r}")
    return 0 if report["corpus_wer"] < 0.08 else 1


if __name__ == "__main__":
    sys.exit(main())
