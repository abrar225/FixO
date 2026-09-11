"""Phase 1.4 tests — STT accuracy layer: bias rescoring, corrections, gate."""

import pytest

from db import get_connection
import stt_accuracy as sa


@pytest.fixture(autouse=True)
def _clean_corrections():
    conn = get_connection()
    try:
        sa._ensure_table(conn)
        yield
        conn.execute("DELETE FROM speech_corrections WHERE wrong LIKE 'test_%'")
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Hotword rescoring

BIAS = ["Ollama", "OpenCode", "Qwen", "Visual Studio Code", "Figma"]


def test_rescore_replaces_low_conf_token():
    words = [{"text": " open olama and ", "conf": 0.4, "alts": []}]
    res = sa.rescore_utterance(words, bias_terms=BIAS)
    assert "Ollama" in res["text"]
    assert res["fixes"] and res["fixes"][0]["from"].lower() == "olama"


def test_rescore_respects_high_confidence():
    words = [{"text": " open olama and ", "conf": 0.95, "alts": []}]
    res = sa.rescore_utterance(words, bias_terms=BIAS)
    assert "Ollama" not in res["text"]
    assert res["fixes"] == []


def test_rescore_via_alternatives():
    # alt token "qwen" is a decisive improvement over the heard "xkom",
    # chunk is single-token (safe 1:1 alignment)
    words = [{"text": " xkom", "conf": 0.5, "alts": [" qwen"]}]
    res = sa.rescore_utterance(words, bias_terms=BIAS)
    assert "Qwen" in res["text"]


def test_rescore_alternatives_must_not_mangle_multiword_chunks():
    # Regression (Phase 1.6 gate): alternatives of a multi-token chunk must
    # never replace original tokens — "Close" was rewritten to "Spotify".
    words = [{"text": " Close Spotify ", "conf": 0.5,
              "alts": [" Close Spotify ", " Spotify Spotify "]}]
    res = sa.rescore_utterance(words, bias_terms=["Spotify", "Visual Studio Code"])
    assert res["text"] == " Close Spotify " and res["fixes"] == []
    words2 = [{"text": " Open Visual Studio Code ", "conf": 0.5,
               "alts": [" Open code code "]}]
    res2 = sa.rescore_utterance(words2, bias_terms=["Visual Studio Code"])
    assert res2["fixes"] == [] and "Visual" in res2["text"]


def test_rescore_ignores_short_bias_terms():
    # generic short aliases must never bias rescoring of ordinary English
    words = [{"text": " open the code ", "conf": 0.5, "alts": []}]
    res = sa.rescore_utterance(words, bias_terms=["Code", "Maps"])
    assert res["fixes"] == []


def test_rescore_keeps_unknown_words():
    words = [{"text": " what time is it ", "conf": 0.9, "alts": []}]
    res = sa.rescore_utterance(words, bias_terms=BIAS)
    assert res["text"] == " what time is it "
    assert res["fixes"] == []


def test_skeleton_phonetic_boost():
    # vowels stripped: "vlvc" vs "vizual studio code" token check via direct pair
    assert sa._similarity("figmo", "figma") >= 0.74
    assert sa._similarity("totally", "Ollama") < 0.74


# ---------------------------------------------------------------------------
# Learned corrections

def test_token_correction_roundtrip():
    assert sa.record_correction("test_figmo", "figma") is True
    assert sa.record_correction("test_figmo", "figma") is True  # count increments
    assert sa.apply_corrections("open test_figmo now") == "open figma now"
    assert sa.apply_corrections("TEST_FIGMO board") == "figma board"


def test_exact_utterance_correction():
    wrong, right = "test_open olama and build", "open ollama and build"
    assert sa.record_correction(wrong, right) is True
    assert sa.apply_corrections(wrong) == right


def test_record_correction_rejects_garbage():
    assert sa.record_correction("", "x") is False
    assert sa.record_correction("same", "same") is False


def test_extract_token_correction():
    assert sa.extract_token_correction("open figmo now", "open figma now") == ("figmo", "figma")
    assert sa.extract_token_correction("open figmo", "open figma board") is None
    assert sa.extract_token_correction("same same", "same same") is None


# ---------------------------------------------------------------------------
# Confidence gate + confirmation parsing

def _words(confs):
    return [{"text": "w", "conf": c} for c in confs]


def test_gate_decisions():
    assert sa.confidence_gate_decision(_words([0.95, 0.9, 0.92, 0.88])) == "act"
    assert sa.confidence_gate_decision(_words([0.9, 0.9, 0.9, 0.4, 0.4])) == "act"       # 2/5 = 0.4 not > 0.4
    assert sa.confidence_gate_decision(_words([0.9, 0.9, 0.4, 0.4, 0.4])) == "confirm"   # 3/5 = 0.6 > 0.4
    assert sa.confidence_gate_decision(_words([0.4, 0.4, 0.4, 0.4])) == "pardon"         # 4/4 = 1.0 > 0.7
    assert sa.confidence_gate_decision(_words([0.4, 0.4, 0.9])) == "act"                 # 3 words bypasses MIN_GATE_WORDS=4


def test_parse_confirmation():
    assert sa.parse_confirmation("yes") == ("yes", "")
    assert sa.parse_confirmation("yeah") == ("yes", "")
    assert sa.parse_confirmation("no") == ("no", "")
    assert sa.parse_confirmation("nope") == ("no", "")
    assert sa.parse_confirmation("no i said open figma") == ("correct", "open figma")
    assert sa.parse_confirmation("i said open figma") == ("correct", "open figma")
    assert sa.parse_confirmation("what time is it") == ("none", "")
    assert sa.parse_confirmation("") == ("none", "")
