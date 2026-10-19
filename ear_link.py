"""
FixO's ear: raw 16 kHz PCM in, finished transcripts out.

Both entry points need to listen — `server.py` (the capable monolith) and
`app.main:app` (the slim native daemon). Duplicating the intake loop is how the
two drift apart and one of them quietly stops hearing, so the ear lives here and
both call it, exactly like `gev_bridge.py` does for the globe.

What it owns:

* `stt.EarDaemon` — the streaming `fixo_ear` subprocess that emits partials and
  closes an utterance after trailing silence.
* `stt.WakeWordDetector` — the "hey fixo" gate. While asleep with gating on, STT
  stays cold and audio only collects in a short preroll ring; a detector hit
  flushes that ring into STT so the words *after* the wake word are not lost.
* `stt.SileroVad` — speech onset, used to interrupt playback ~90 ms sooner than
  waiting for the first transcript fragment.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import re
import time
from typing import Awaitable, Callable, Optional

import stt

log = logging.getLogger("fixo.ear")

EAR_SAMPLE_RATE = 16_000
# How much audio the wake gate keeps while cold. ~4 s at 16 kHz s16le mono.
PREROLL_BYTES = 4 * EAR_SAMPLE_RATE * 2
# How long the ear stays hot after a wake word, so "hey fixo, zoom in" arrives
# as one utterance rather than a wake word and a dropped command.
WAKE_CAPTURE_S = 10.0

_WAKE_PREFIX_RE = re.compile(
    r"^\s*(?:(?:hey|hi|hello|ok|okay|yo)[\s,.:;!-]+)?(?:fixo|fix\s*off|fix\s*oh|fix\s*on|fix\s*ow|fix\s*so|fixos|(?:you\s+)?think\s*so)\b[\s,.:;!?-]*",
    re.IGNORECASE,
)
_BARE_WAKE_RE = re.compile(
    r"^\s*(?:(?:hey|hi|hello|ok|okay|yo)[\s,.:;!-]+)?(?:fix|fixo|fix\s*off|fix\s*oh|fix\s*on|fix\s*ow|fix\s*so|fixos|(?:you\s+)?think\s*so|jarvis)[\s,.:;!?-]*$",
    re.IGNORECASE,
)
_MID_FIXO_RE = re.compile(
    r"\b(?:fix\s+off|fix\s+oh|fix\s+so|fix\s+or|fixow|(?:you\s+)?think\s+so)\b",
    re.IGNORECASE,
)


def clean_wake_transcript(text: str) -> tuple[bool, str]:
    """
    Strip leading wake-word variants ('Hey, fix off.', 'Hey FixO,') and normalize
    phonetic misrecognitions of 'FixO' from macOS SpeechAnalyzer.

    Returns (was_wake_uttered, remaining_command).
    If `was_wake_uttered` is True and `remaining_command` is empty, the user only
    spoke the wake word and is about to speak the command.
    """
    raw = (text or "").strip()
    if not raw:
        return False, ""
    if _BARE_WAKE_RE.match(raw):
        return True, ""
    m = _WAKE_PREFIX_RE.match(raw)
    if m:
        rest = raw[m.end():].strip(" ,.:;!?-")
        rest = _MID_FIXO_RE.sub("FixO", rest)
        return True, rest
    return False, _MID_FIXO_RE.sub("FixO", raw)


def is_bare_wake(text: str) -> tuple[bool, str]:
    """Return (True, '') when `text` is solely a wake word with no command."""
    was_wake, rest = clean_wake_transcript(text)
    return (was_wake and not rest), rest


TranscriptCallback = Callable[[str], Awaitable[None]]
WakeCallback = Callable[[], Awaitable[None]]
OnsetCallback = Callable[[], Awaitable[None]]


class BargeGate:
    """
    Decides when speech heard over FixO's own voice means "stop talking".

    One window matters: `grace_s` after playback starts is ignored, because a
    microphone sitting next to a speaker hears the speaker, and without this
    FixO interrupts himself mid-sentence.

    There is deliberately no second "sustained speech" stage. The VAD already
    debounces internally (it needs three consecutive 512-sample frames over
    threshold before it calls something speech) and reports an onset *once* per
    episode — it does not repeat while you keep talking. Requiring a second onset
    here would mean barge-in could never fire at all.

    Once it returns True it stays quiet until the next playback starts, so a
    single utterance cannot flood the client with stop commands.
    """

    def __init__(self, grace_s: float = 0.4, tail_s: float = 0.35, clock=time.monotonic) -> None:
        self.grace_s = grace_s
        self.tail_s = tail_s
        self._clock = clock
        self.playing = False
        self._since = 0.0
        self._stopped_at = -999.0

    def note_playback_start(self) -> None:
        self.playing = True
        self._since = self._clock()

    def note_playback_stop(self) -> None:
        self.playing = False
        self._stopped_at = self._clock()

    def should_mute_ear(self) -> bool:
        """True while speaker audio is playing or within the post-playback room-reverb tail."""
        if self.playing:
            return True
        return (self._clock() - self._stopped_at) < self.tail_s

    def note_onset(self) -> bool:
        if not self.playing:
            return False
        if self._clock() - self._since < self.grace_s:
            return False
        self.playing = False
        return True


class EarLink:
    """One streaming microphone session."""

    def __init__(
        self,
        on_transcript: Optional[TranscriptCallback] = None,
        on_wake: Optional[WakeCallback] = None,
        on_speech_onset: Optional[OnsetCallback] = None,
        locale: Optional[str] = None,
        silence_ms: int = 600,
        gate_stt_on_wake: bool = False,
    ) -> None:
        import os
        self.on_transcript = on_transcript
        self.on_wake = on_wake
        self.on_speech_onset = on_speech_onset
        self.locale = locale or os.getenv("FIXO_EAR_LOCALE", "en-US")
        self.silence_ms = silence_ms
        self.gate_stt_on_wake = gate_stt_on_wake

        self.daemon: Optional[stt.EarDaemon] = None
        self.wake: Optional[stt.WakeWordDetector] = None
        self.vad: Optional[stt.SileroVad] = None
        self._pump: Optional[asyncio.Task] = None
        self._preroll: collections.deque = collections.deque(maxlen=200)
        self._preroll_bytes = 0
        self._awake_until = 0.0
        self._started = False
        self.utterances = 0

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def start(self) -> bool:
        """Bring up STT, wake word and VAD. Returns False if STT is unavailable."""
        if self._started:
            return True
        self._started = True

        if not stt.ear_supported():
            log.warning("fixo_ear unavailable — the ear is deaf, transcripts "
                        "must come from the client")
            return False
        try:
            self.daemon = stt.EarDaemon(locale=self.locale, silence_ms=self.silence_ms)
            await self.daemon.start()
        except Exception as exc:
            log.warning("STT daemon failed to start: %s", exc)
            self.daemon = None
            return False

        try:
            self.wake = stt.WakeWordDetector()
            if hasattr(self.wake, "_load"):
                await asyncio.to_thread(self.wake._load)
        except Exception as exc:
            log.info("Wake-word engine unavailable: %s", exc)
            self.wake = None
        if self.gate_stt_on_wake and self.wake is None:
            # Gating on a wake word that cannot be detected would leave the ear
            # cold forever. Better to listen to everything than to hear nothing.
            log.warning("Wake gate requested but no wake engine loaded; "
                        "running with STT always on")
            self.gate_stt_on_wake = False
        try:
            self.vad = stt.SileroVad()
            if hasattr(self.vad, "_load"):
                await asyncio.to_thread(self.vad._load)
        except Exception as exc:
            log.info("VAD gate unavailable: %s", exc)
            self.vad = None

        self._pump = asyncio.create_task(self._drain())
        log.info("Ear linked (locale=%s, wake gate=%s)", self.locale,
                 "on" if self.gate_stt_on_wake else "off")
        return True

    async def stop(self) -> None:
        if self._pump:
            self._pump.cancel()
            self._pump = None
        if self.daemon:
            try:
                await self.daemon.stop()
            except Exception:
                pass
        self.daemon = None
        self._started = False

    def health(self) -> dict:
        return {
            "started": self._started,
            "ear": self.daemon.health() if self.daemon else None,
            "wake": self.wake is not None,
            "vad": self.vad is not None,
            "awake": time.time() < self._awake_until,
            "utterances": self.utterances,
        }

    # ── intake ───────────────────────────────────────────────────────────────

    async def feed(self, pcm: bytes) -> None:
        """Push one raw s16le 16 kHz mono frame from the microphone."""
        if not pcm:
            return

        awake = time.time() < self._awake_until

        if self.gate_stt_on_wake and self.wake is not None:
            try:
                if self.wake.feed(pcm):
                    await self._wake_hit()
            except Exception as exc:
                log.debug("wake detector drop: %s", exc)

        if self.gate_stt_on_wake and not awake:
            # Cold: keep the last few seconds so the wake utterance itself is not
            # lost, but do not run STT on everything the room says.
            self._remember(pcm)
            return

        if self.daemon and self.daemon.state == "running":
            await self.daemon.feed(pcm)

        if self.vad is not None and self.on_speech_onset is not None:
            try:
                if self.vad.feed(pcm):
                    await self.on_speech_onset()
            except Exception as exc:
                log.debug("vad drop: %s", exc)

    async def _wake_hit(self) -> None:
        self._awake_until = time.time() + WAKE_CAPTURE_S
        log.info("Wake word heard; ear open for %.0fs", WAKE_CAPTURE_S)
        if self.on_wake:
            await self.on_wake()
        if self.gate_stt_on_wake and self.daemon and self.daemon.state == "running":
            queued, self._preroll = list(self._preroll), collections.deque(maxlen=200)
            self._preroll_bytes = 0
            for buf in queued:
                await self.daemon.feed(buf)

    def _remember(self, pcm: bytes) -> None:
        self._preroll.append(pcm)
        self._preroll_bytes += len(pcm)
        while self._preroll_bytes > PREROLL_BYTES and len(self._preroll) > 1:
            self._preroll_bytes -= len(self._preroll.popleft())

    # ── transcripts ──────────────────────────────────────────────────────────

    async def _drain(self) -> None:
        """Turn daemon events into transcript callbacks, applying Laya-MLX filtering and disambiguation."""
        from laya_router import filter_and_disambiguate
        assert self.daemon is not None
        try:
            async for evt in self.daemon.events():
                kind = evt.get("type")
                if kind == "error":
                    log.warning("ear error: %s", str(evt)[:200])
                    continue
                if kind != "utterance_end":
                    continue
                raw_text = (evt.get("text") or "").strip()
                if not raw_text:
                    continue
                was_wake, text = clean_wake_transcript(raw_text)
                if was_wake and not text:
                    # User just said "Hey FixO" and paused to speak their command.
                    # Keep the ear hot for WAKE_CAPTURE_S instead of closing it!
                    log.info("Wake phrase heard (%r); keeping ear open for %.0fs", raw_text, WAKE_CAPTURE_S)
                    self._awake_until = time.time() + WAKE_CAPTURE_S
                    if self.on_wake:
                        await self.on_wake()
                    continue

                avg_conf = evt.get("avg_conf")
                min_conf = evt.get("min_conf")
                words = evt.get("words") if isinstance(evt.get("words"), list) else None
                is_valid, text = await filter_and_disambiguate(
                    text,
                    avg_conf=float(avg_conf) if isinstance(avg_conf, (int, float)) else None,
                    min_conf=float(min_conf) if isinstance(min_conf, (int, float)) else None,
                    words=words,
                )
                if not is_valid or not text:
                    continue

                self.utterances += 1
                self._awake_until = 0.0
                log.info("Heard: %s", text)
                if self.on_transcript:
                    try:
                        await self.on_transcript(text)
                    except Exception:
                        log.exception("transcript handler failed")
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("ear event pump died")

