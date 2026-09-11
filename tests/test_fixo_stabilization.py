import asyncio
import pytest
import tts
from actions import close_macos_app


@pytest.mark.asyncio
async def test_sentence_assembler_drops_action_tags():
    """Verify SentenceAssembler completely filters action tags from streaming deltas."""
    asm = tts.SentenceAssembler()
    deltas = [
        "Setting coordinates ",
        "for Tokyo now, sir. ",
        "[ACTION:GEV_FLY:Tokyo]",
    ]
    sentences = []
    for d in deltas:
        for s in asm.add(d):
            sentences.append(s)
    rest = asm.flush()
    if rest:
        sentences.append(rest)

    assert len(sentences) == 1
    assert sentences[0] == "Setting coordinates for Tokyo now, sir."
    assert "Tokyo" not in sentences[1:]
    assert not any("[ACTION" in s for s in sentences)


@pytest.mark.asyncio
async def test_sentence_assembler_drops_split_action_tags():
    """Verify SentenceAssembler filters action tags even if delivered in chunks."""
    asm = tts.SentenceAssembler()
    deltas = [
        "Enabling satellite tracking now, sir. [ACT",
        "ION:GEV_LAYER:satellites",
        " ||| on]",
    ]
    sentences = []
    for d in deltas:
        for s in asm.add(d):
            sentences.append(s)
    rest = asm.flush()
    if rest:
        sentences.append(rest)

    assert len(sentences) == 1
    assert sentences[0] == "Enabling satellite tracking now, sir."
    assert "satellites" not in sentences[1:]


def test_sanitize_for_tts_normalizes_symbols_and_strips_tags():
    """Verify sanitize_for_tts expands degree symbols, percentages, pipes, and action tags."""
    raw = "The temperature is 32°C with 51% humidity. [ACTION:GEV_FLY:Ahmedabad] ||| cctv on"
    clean = tts.sanitize_for_tts(raw)
    assert "32 degrees Celsius" in clean
    assert "51 percent" in clean
    assert "[ACTION" not in clean
    assert "|||" not in clean


@pytest.mark.asyncio
async def test_close_gods_eye_dispatches_gev_view():
    """Verify 'close the gods eye' returns GEV core switch rather than trying to kill a macOS app."""
    res = await close_macos_app("the gods eye")
    assert res.get("success") is True
    assert res.get("action") == "gev_view"
    assert res.get("target") == "core"


@pytest.mark.asyncio
async def test_tts_module_has_unduck_spotify():
    """Verify tts.unduck_spotify exists and is callable as a coroutine."""
    import inspect
    assert hasattr(tts, "unduck_spotify")
    assert inspect.iscoroutinefunction(tts.unduck_spotify)
