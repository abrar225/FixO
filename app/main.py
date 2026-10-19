"""
FixO Native — Core FastAPI Application & Native Daemon Entrypoint.

Exposes:
1. /api/health, /api/status, and REST endpoints
2. Native IPC Unix domain socket (/tmp/fixo_native.sock) for the Swift menu bar and screen perimeter glow
3. /ws/voice WebSocket for streaming audio and chat compatibility
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.core.config import settings
from app.core.security import CommandFirewall
from app.core.hybrid_brain import HybridBrain
from app.core.turn_log import ensure_table as ensure_turn_table, record_turn, tier_counts
from app.core.turn_runner import TurnIO, TurnRunner
from app.db.connection import get_connection
from app.audio.tts_worker import synthesize_speech, shutdown_tts_executor
from app.tools.terminal import HeadlessTerminalSession
from ear_link import BargeGate, EarLink, clean_wake_transcript, is_bare_wake
from laya_router import laya_engine
from fixo_actions import strip_tags as fixo_strip_tags
from gev_bridge import (
    handle_inbound as gev_inbound,
    run_tags as gev_run_tags,
    strip_tags as gev_strip_tags,
    release_host as gev_release_host,
    gev as GEV_BRIDGE,
    host_summary as gev_host_summary,
)
from app.core.logging_config import setup_logging

setup_logging()
log = logging.getLogger("fixo.native")

_daemon_started = time.monotonic()
_voice_state = "idle"
_last_reply = ""
_voice_clients: set[WebSocket] = set()


def note_voice(state: str, reply: str = "") -> None:
    """What the cursor companion reads. A reply is kept only when one was spoken."""
    global _voice_state, _last_reply
    _voice_state = state or "idle"
    if reply:
        _last_reply = reply


async def push_spoken(text: str) -> None:
    """A price alert uses the same chat frame as a normal reply."""
    note_voice("speaking", text)
    dead = []
    for ws in list(_voice_clients):
        try:
            await ws.send_json({"type": "chat_event", "text": text, "role": "assistant"})
            await ws.send_json({"type": "status", "state": "speaking"})
        except Exception:
            dead.append(ws)
    for ws in dead:
        _voice_clients.discard(ws)


def _mac_notify(text: str) -> None:
    if os.getenv("FIXO_WATCH_NOTIFY", "true").strip().lower() in {"0", "false", "no"}:
        return
    safe = (text or "").replace("\\", " ").replace('"', "'")
    try:
        subprocess.run(
            ["osascript", "-e", f'display notification "{safe}" with title "FixO Price Alert"'],
            check=False,
            timeout=5,
        )
    except Exception as exc:
        log.debug("Price notification skipped: %s", exc)


async def _price_watch_loop() -> None:
    """Check stored watches on an interval. The first check waits for that interval."""
    try:
        minutes = max(1, int(os.getenv("FIXO_WATCH_INTERVAL_MIN", "15")))
    except ValueError:
        minutes = 15
    while True:
        await asyncio.sleep(minutes * 60)
        try:
            from price_watch import check_all_watches

            alerts = await check_all_watches()
        except Exception as exc:
            log.warning("Price watch check failed: %s", exc)
            continue
        for alert in alerts:
            await push_spoken(alert)
            _mac_notify(alert)
            note_voice("idle", alert)

# Interrupting FixO by talking over him. The grace window exists because a
# microphone next to a speaker hears the speaker: without it FixO interrupts
# himself mid-sentence. Same knob and default as the legacy backend.
BARGE_GRACE_S = float(os.getenv("FIXO_BARGE_GRACE_S", "0.4"))

# Native IPC Socket Path
IPC_SOCKET_PATH = settings.native_ipc_socket
brain = HybridBrain()


class ChatRequest(BaseModel):
    message: str
    context: Optional[dict] = None


class CommandRequest(BaseModel):
    command: str
    working_dir: Optional[str] = None


# ---------------------------------------------------------------------------
# Native IPC Server (Communicates with Swift Menu Bar & Screen Glow)
# ---------------------------------------------------------------------------

class NativeIPCServer:
    """Unix Domain Socket server coordinating with FixONative Swift process."""

    def __init__(self, socket_path: str = IPC_SOCKET_PATH):
        self.socket_path = socket_path
        self.server: Optional[asyncio.Server] = None
        self.connected_clients = set()
        self.screen_glow_active = False

    async def start(self):
        if os.path.exists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass

        self.server = await asyncio.start_unix_server(
            self._handle_client,
            path=self.socket_path,
        )
        log.info(f"⚡ Native IPC Socket listening at {self.socket_path}")

    async def stop(self):
        if self.server:
            self.server.close()
            await self.server.wait_closed()
        if os.path.exists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.connected_clients.add(writer)
        log.info("FixONative Swift client connected to IPC socket.")
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                try:
                    payload = json.loads(line.decode("utf-8"))
                    cmd = payload.get("cmd")
                    if cmd == "wake":
                        log.info("Wake received from native client. Activating glow.")
                        await self.broadcast({"event": "glow", "active": True})
                    elif cmd == "sleep":
                        log.info("Sleep received from native client. Deactivating glow.")
                        await self.broadcast({"event": "glow", "active": False})
                    elif cmd == "ping":
                        writer.write(b'{"status": "pong"}\n')
                        await writer.drain()
                except json.JSONDecodeError:
                    pass
        except Exception as e:
            log.warning(f"Native IPC client error: {e}")
        finally:
            self.connected_clients.discard(writer)
            writer.close()
            await writer.wait_closed()

    async def broadcast(self, data: dict):
        msg = (json.dumps(data) + "\n").encode("utf-8")
        for writer in list(self.connected_clients):
            try:
                writer.write(msg)
                await writer.drain()
            except Exception:
                self.connected_clients.discard(writer)

    async def set_screen_glow(self, active: bool):
        self.screen_glow_active = active
        await self.broadcast({"event": "glow", "active": active})


ipc_server = NativeIPCServer()


# ---------------------------------------------------------------------------
# FastAPI Lifespan & Application
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    # Ensure canonical database is primed
    conn = get_connection()
    conn.close()
    ensure_turn_table()
    try:
        from memory import init_db as init_memory_db
        init_memory_db()
    except Exception as exc:
        log.warning("Memory schema init skipped: %s", exc)

    try:
        from app.core.logging_config import PollingNoiseFilter
        for uv_name in ("uvicorn", "uvicorn.access", "uvicorn.error"):
            uv_l = logging.getLogger(uv_name)
            uv_l.addFilter(PollingNoiseFilter())
            for h in uv_l.handlers:
                h.addFilter(PollingNoiseFilter())
    except Exception:
        pass

    try:
        await ipc_server.start()
    except Exception as e:
        log.warning(f"Could not start native IPC server: {e}")

    # Boot report: which brains can actually be reached. FixO used to start
    # cheerfully with every provider dead and answer eight turns in a row with
    # "my brain is not reachable", so say it once here instead of twenty times later.
    # Guarded: a startup diagnostic must never be the thing that stops the daemon.
    try:
        installed = await brain.local_installed()
        snap = brain.snapshot()
        log.info(
            "🧠 brain at boot — cloud=%s (%s), local=%s installed=%s, %.1f GB free",
            snap["cloud_up"], snap["primary_model"] or "none available",
            brain.local_model, "yes" if installed else "NO",
            snap["available_gb"],
        )
        if not installed:
            log.warning("🧠 Local last-resort is unavailable on this machine; if the cloud "
                        "fails FixO will say so rather than guess.")
    except Exception as exc:
        log.debug("Boot brain report skipped: %s", exc)

    # Pre-warm Kokoro TTS worker and Laya-MLX Metal shaders so the first voice turn is instant
    warmup_task = asyncio.create_task(synthesize_speech("Ready."))
    laya_warmup_task = asyncio.create_task(laya_engine.warmup())
    watch_task = asyncio.create_task(_price_watch_loop())

    yield

    # Shutdown
    warmup_task.cancel()
    laya_warmup_task.cancel()
    watch_task.cancel()
    try:
        from browser_agent import close_browser

        await close_browser()
    except Exception as exc:
        log.debug("Browser shutdown skipped: %s", exc)
    shutdown_tts_executor()
    if getattr(brain, "last_model_used", "").startswith("ollama"):
        # Do not leave 5 GB of weights pinned for whatever starts next.
        await brain.evict_local()
    try:
        await ipc_server.stop()
    except Exception:
        pass


app = FastAPI(title="FixO Native", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# REST Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "mode": "native",
        "database": "wal",
        "screen_glow_active": ipc_server.screen_glow_active,
    }


@app.get("/api/status")
async def status():
    project = ""
    watches = 0
    beacon = None
    try:
        from work_mode import get_voice_session

        session = get_voice_session()
        if session.active:
            project = session.project_name or ""
    except Exception as exc:
        log.debug("Active project unavailable: %s", exc)
    try:
        from price_watch import count_active

        watches = count_active()
    except Exception as exc:
        log.debug("Watch count unavailable: %s", exc)
    try:
        from screen_pilot import get_last_beacon

        beacon = get_last_beacon()
    except Exception as exc:
        log.debug("Beacon lookup skipped: %s", exc)
    return {
        "status": "running",
        "state": _voice_state,
        "last_reply": _last_reply,
        "beacon": beacon,
        "active_project": project,
        "active_watch_count": watches,
        "uptime_s": int(time.monotonic() - _daemon_started),
        "brain": brain.snapshot(),
        "use_omniroute": settings.use_omniroute,
        "use_local_brain": settings.use_local_brain,
        "laya_mlx_ready": laya_engine.ready,
        "ipc_socket": settings.native_ipc_socket,
        "ipc_clients": len(ipc_server.connected_clients),
        # Which surface is showing the globe, if any. Without this, "the commands
        # go nowhere" and "nobody opened the globe" are indistinguishable.
        "geospatial": gev_host_summary(),
        # Which tier answered the last turns. This is the number the whole
        # cloud-first / local-last design is judged on, so it should not require
        # opening the database to see it.
        "turn_tiers": tier_counts(100),
    }


@app.post("/api/terminal")
async def run_terminal(req: CommandRequest):
    allowed, reason = CommandFirewall.evaluate_command(req.command)
    if not allowed:
        raise HTTPException(
            status_code=403,
            detail=f"Command rejected by security firewall: {reason}",
        )

    session = HeadlessTerminalSession(session_id="api", working_dir=req.working_dir)
    ret_code, output = await session.execute_collect(req.command, timeout=30.0)
    return {"command": req.command, "returncode": ret_code, "output": output}


class CompanionChatRequest(BaseModel):
    text: str = ""


@app.post("/api/chat")
async def post_chat(req: CompanionChatRequest):
    """Typed text from the cursor companion. Same turn loop as a spoken sentence."""
    said = (req.text or "").strip()
    if not said:
        return {"reply": "", "actions": []}
    spoken: list[str] = []

    async def _speak(text: str) -> None:
        spoken.append(text)
        note_voice("speaking", text)
        for ws in list(_voice_clients):
            try:
                await ws.send_json({"type": "chat_event", "text": text, "role": "assistant"})
            except Exception:
                pass

    async def _send_chat(text: str) -> None:
        spoken.append(text)
        note_voice("idle", text)
        for ws in list(_voice_clients):
            try:
                await ws.send_json({"type": "chat_event", "text": text})
            except Exception:
                pass

    async def _send_card(text: str) -> None:
        return None

    async def _status(state: str) -> None:
        note_voice(state)

    async def _glow(_active: bool) -> None:
        return None

    def _schedule(sentence: str):
        return None

    async def _play(_tasks) -> None:
        return None

    async def _cancel(_tasks) -> None:
        return None

    async def _dispatch(action: str, target: str):
        return False, ""

    async def _gev_tags(_text: str):
        return []

    note_voice("thinking")
    t0 = time.monotonic()
    result = await TurnRunner().run(
        raw_utterance=said,
        user_text=said,
        history=[],
        brain=brain,
        io=TurnIO(
            speak=_speak,
            send_chat=_send_chat,
            send_card=_send_card,
            set_status=_status,
            set_glow=_glow,
            schedule_sentence=_schedule,
            play_sentences=_play,
            cancel_sentences=_cancel,
            dispatch_gev=_dispatch,
            run_gev_tags=_gev_tags,
        ),
        t0=t0,
    )
    reply = result.reply or (spoken[-1] if spoken else "")
    note_voice("idle", reply)
    dur_ms = (time.monotonic() - t0) * 1000.0

    record_turn(
        utterance=said,
        tier=result.tier,
        model=result.model,
        action=",".join(result.actions),
        reply=reply,
        outcome=result.outcome,
        ttft_ms=result.ttft_ms,
        total_ms=dur_ms,
        detail=result.detail,
    )
    log.info(
        "🎯 [TURN:HTTP] Input: \"%s\" | Tier: %s | Model: %s | Actions: %s | Reply: \"%s\" (%.0fms)",
        said, result.tier, result.model or "n/a", result.actions or ["chat"], reply, dur_ms
    )
    return {"reply": reply, "actions": result.actions}


@app.post("/api/listen")
async def post_listen():
    """The companion's mic button. Connected voice clients hear the listening state."""
    note_voice("listening")
    dead = []
    for ws in list(_voice_clients):
        try:
            await ws.send_json({"type": "status", "state": "listening"})
        except Exception:
            dead.append(ws)
    for ws in dead:
        _voice_clients.discard(ws)
    return {"state": "listening"}


@app.post("/api/glow")
async def trigger_glow(active: bool):
    await ipc_server.set_screen_glow(active)
    return {"glow_active": active}


# ---------------------------------------------------------------------------
# WebSocket Voice Endpoint (Backwards-Compatible)
# ---------------------------------------------------------------------------

@app.websocket("/ws/voice")
async def voice_endpoint(ws: WebSocket):
    await ws.accept()
    _voice_clients.add(ws)
    log.info("WebSocket /ws/voice client connected.")

    async def _safe_send_json(payload: dict) -> None:
        try:
            await ws.send_json(payload)
        except Exception:
            pass

    # Send initial status
    await _safe_send_json({"type": "stt_mode", "mode": "native", "locale": os.getenv("FIXO_EAR_LOCALE", "en-US")})
    await _safe_send_json({"type": "status", "state": "idle"})

    ear = None          # EarLink, built on the first microphone frame
    ear_dead = False    # do not retry a failing subprocess on every 100 ms frame
    barge_gate = BargeGate(grace_s=BARGE_GRACE_S)
    history: list[dict] = []

    # One turn at a time, whichever door it came in through. The ear used to
    # `create_task(handle_text(...))` per transcript, so three partials in quick
    # succession produced three overlapping answers with three glow toggles.
    turn_q: asyncio.Queue = asyncio.Queue()

    async def _speak(text: str) -> None:
        note_voice("speaking", text)
        log.info("FixO: %s", text)
        # On screen immediately, then spoken when synthesis lands: a correction
        # should still appear if the voice takes a moment or fails.
        await _safe_send_json({"type": "chat_event", "text": text, "role": "assistant"})
        try:
            audio = await synthesize_speech(text)
        except Exception as exc:
            log.debug("Speech unavailable: %s", exc)
            return
        if not audio:
            return
        await _safe_send_json({"type": "status", "state": "speaking"})
        await _safe_send_json(
            {
                "type": "audio",
                "data": base64.b64encode(audio).decode("ascii"),
                "text": text,
            }
        )

    async def _on_wake() -> None:
        await ipc_server.set_screen_glow(True)
        await _safe_send_json({"type": "status", "state": "listening"})
        await _speak("At your service, sir.")

    async def _on_speech_onset() -> None:
        """Cut FixO off when the user talks over him. See BargeGate."""
        if not barge_gate.note_onset():
            return
        await _safe_send_json({"type": "barge_in"})
        log.info("Barge-in: user spoke over FixO; playback stopped.")

    async def _on_ear_transcript(text: str) -> None:
        turn_q.put_nowait(text)

    async def ensure_ear(gate_on_wake: bool) -> Optional[EarLink]:
        """
        One ear per connection, created on demand and kept warm across mode changes.
        """
        nonlocal ear, ear_dead
        if ear is not None:
            if ear.gate_stt_on_wake != gate_on_wake:
                ear.gate_stt_on_wake = gate_on_wake and (ear.wake is not None)
                log.info("Native ear mode switched (wake gate=%s).", "on" if ear.gate_stt_on_wake else "off")
            return ear
        if ear_dead:
            return None
        candidate = EarLink(
            on_transcript=_on_ear_transcript,
            on_wake=_on_wake,
            on_speech_onset=_on_speech_onset,
            gate_stt_on_wake=gate_on_wake,
        )
        if await candidate.start():
            ear = candidate
            log.info("Native ear open (wake gate=%s).", "on" if ear.gate_stt_on_wake else "off")
            return ear
        ear_dead = True
        await ws.send_json(
            {
                "type": "stt_mode",
                "mode": "webspeech",
                "reason": "fixo_ear unavailable — transcribe on the client",
            }
        )
        return None

    async def handle_text(user_text: str) -> None:
        """
        One utterance in, one answer out.

        Transport stays here: the socket, the glow, the history. What the
        sentence means, and which actions run, lives in TurnRunner so there
        is one copy of the tag firewalls.
        """
        raw_text = (user_text or "").strip()
        if not raw_text:
            return
        t0 = time.monotonic()

        was_wake, user_text = clean_wake_transcript(raw_text)
        if was_wake and not user_text:
            await _on_wake()
            return

        async def _synth_sentence(sentence: str) -> tuple[str, bytes]:
            clean = gev_strip_tags(fixo_strip_tags(sentence))
            if not clean:
                return sentence, b""
            try:
                audio_bytes = await synthesize_speech(clean)
            except Exception as exc:
                log.debug("Speech unavailable: %s", exc)
                audio_bytes = b""
            return sentence, audio_bytes

        async def _send_chat(text: str) -> None:
            await _safe_send_json({"type": "chat_event", "text": text})

        async def _send_card(text: str) -> None:
            await _safe_send_json({"type": "chat_event", "text": text, "role": "assistant"})

        async def _status(state: str) -> None:
            note_voice(state)
            await _safe_send_json({"type": "status", "state": state})

        async def _glow(active: bool) -> None:
            await ipc_server.set_screen_glow(active)

        def _schedule(sentence: str):
            return asyncio.create_task(_synth_sentence(sentence))

        async def _play(tasks) -> None:
            spoken_any = False
            for task in tasks:
                sent_text, audio_bytes = await task
                if audio_bytes:
                    if not spoken_any:
                        await _safe_send_json({"type": "status", "state": "speaking"})
                        spoken_any = True
                    b64 = base64.b64encode(audio_bytes).decode("ascii")
                    await _safe_send_json({"type": "audio", "data": b64, "text": sent_text})

        async def _cancel(tasks) -> None:
            for task in tasks:
                task.cancel()

        async def _dispatch(action: str, target: str):
            return await GEV_BRIDGE.dispatch(ws, action, target)

        async def _gev_tags(text: str):
            return await gev_run_tags(ws, text, speak=_speak)

        io = TurnIO(
            speak=_speak,
            send_chat=_send_chat,
            send_card=_send_card,
            set_status=_status,
            set_glow=_glow,
            schedule_sentence=_schedule,
            play_sentences=_play,
            cancel_sentences=_cancel,
            dispatch_gev=_dispatch,
            run_gev_tags=_gev_tags,
        )
        try:
            result = await TurnRunner().run(
                raw_utterance=raw_text,
                user_text=user_text,
                history=history,
                brain=brain,
                io=io,
                t0=t0,
            )
        finally:
            await ipc_server.set_screen_glow(False)
            await _safe_send_json({"type": "status", "state": "idle"})

        if result.tier != "gev" and result.reply:
            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": result.reply})
            del history[:-10]

        dur_ms = (time.monotonic() - t0) * 1000.0
        record_turn(
            utterance=raw_text,
            tier=result.tier,
            model=result.model,
            action=",".join(result.actions),
            reply=result.reply,
            outcome=result.outcome,
            ttft_ms=result.ttft_ms,
            total_ms=dur_ms,
            detail=result.detail,
        )
        log.info(
            "🎯 [TURN:VOICE] Utterance: \"%s\" | Tier: %s | Model: %s | Actions: %s | Outcome: %s (%.0fms)",
            raw_text, result.tier, result.model or "n/a", result.actions or ["chat"], result.outcome, dur_ms
        )

    async def _turn_worker() -> None:
        while True:
            text = await turn_q.get()
            extra_count = 0
            fragments = [text]
            while not turn_q.empty():
                try:
                    nxt = turn_q.get_nowait()
                    extra_count += 1
                    fragments.append(nxt)
                except asyncio.QueueEmpty:
                    break
            try:
                if len(fragments) > 1:
                    non_wake = [f for f in fragments if not is_bare_wake(f)[0]]
                    merged = " ".join(non_wake) if non_wake else fragments[-1]
                    log.info("🔄 Coalesced %d queued utterances into: %s", len(fragments), merged)
                    await handle_text(merged)
                else:
                    await handle_text(text)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                # A turn that dies must not take the queue with it, or the rest of
                # the session goes mute.
                log.warning("Turn failed: %s", exc, exc_info=True)
            finally:
                for _ in range(1 + extra_count):
                    turn_q.task_done()

    turn_task = asyncio.create_task(_turn_worker())
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                log.info("WebSocket /ws/voice client disconnected.")
                break

            # ── Microphone: raw s16le 16 kHz mono from the native client ─────
            audio = msg.get("bytes")
            if audio:
                await ensure_ear(gate_on_wake=False)
                if ear is not None and not barge_gate.should_mute_ear():
                    await ear.feed(audio)
                continue

            if "text" in msg and msg["text"]:
                try:
                    data = json.loads(msg["text"])
                except json.JSONDecodeError:
                    log.warning("Ignoring malformed frame from client (%d bytes)", len(msg["text"]))
                    continue
                msg_type = data.get("type")

                # God's Eye View frames: command results, suggestion requests,
                # and chip taps. Same handler as the legacy backend, so the
                # globe protocol exists in exactly one place.
                if await gev_inbound(ws, data, speak=_speak):
                    continue

                if msg_type == "fixo_listen":
                    if data.get("off"):
                        if ear is not None:
                            ear._awake_until = 0.0
                        await ipc_server.set_screen_glow(False)
                        await _safe_send_json({"type": "status", "state": "idle"})
                    else:
                        mode = data.get("mode") or "wake"
                        await ensure_ear(gate_on_wake=(mode != "push_to_talk"))
                        await _safe_send_json({"type": "status", "state": "listening"})
                    continue

                if msg_type == "transcript" and data.get("isFinal"):
                    # Enqueue rather than await: a 15 s globe round trip must not
                    # stop the microphone frames from being read.
                    turn_q.put_nowait(data.get("text", ""))

                elif msg_type == "playback_state":
                    # The client is the only thing that knows whether sound is
                    # actually leaving the machine. Barge-in depends on it.
                    if data.get("playing"):
                        barge_gate.note_playback_start()
                    else:
                        barge_gate.note_playback_stop()

                elif msg_type == "sleep":
                    await ipc_server.set_screen_glow(False)
                    await _safe_send_json({"type": "status", "state": "idle"})

                elif msg_type == "wake":
                    await ipc_server.set_screen_glow(True)
                    await _safe_send_json({"type": "status", "state": "listening"})

    except WebSocketDisconnect:
        log.info("WebSocket /ws/voice client disconnected.")
    except Exception as e:
        log.warning(f"WebSocket session error: {e}")
    finally:
        _voice_clients.discard(ws)
        turn_task.cancel()
        if ear is not None:
            await ear.stop()
        gev_release_host(ws)
        await ipc_server.set_screen_glow(False)
