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
from app.db.connection import get_connection
from app.audio.tts_worker import synthesize_speech
from app.tools.terminal import HeadlessTerminalSession
from app.tools.applescript import safe_osascript
from ear_link import BargeGate, EarLink
from fixo_actions import (
    Context as ActionContext,
    capability_catalogue as fixo_capability_catalogue,
    extract_tags as fixo_extract_tags,
    run as fixo_run,
    strip_tags as fixo_strip_tags,
)
from gev_bridge import (
    handle_inbound as gev_inbound,
    run_tags as gev_run_tags,
    strip_tags as gev_strip_tags,
    release_host as gev_release_host,
    fast_intent as gev_fast_intent,
    is_gev_action as gev_owns,
    gev as GEV_BRIDGE,
    full_prompt_block as gev_prompt_block,
    state_context as gev_state_context,
    host_summary as gev_host_summary,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("fixo.native")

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

    try:
        await ipc_server.start()
    except Exception as e:
        log.warning(f"Could not start native IPC server: {e}")

    yield

    # Shutdown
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
    return {
        "status": "running",
        "primary_model": brain.select_model(),
        "use_omniroute": settings.use_omniroute,
        "use_local_brain": settings.use_local_brain,
        "ipc_socket": settings.native_ipc_socket,
        "ipc_clients": len(ipc_server.connected_clients),
        # Which surface is showing the globe, if any. Without this, "the commands
        # go nowhere" and "nobody opened the globe" are indistinguishable.
        "geospatial": gev_host_summary(),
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
    log.info("WebSocket /ws/voice client connected.")

    # Send initial status
    await ws.send_json({"type": "stt_mode", "mode": "native", "locale": "en-GB"})
    await ws.send_json({"type": "status", "state": "idle"})

    ear = None          # EarLink, built on the first microphone frame
    ear_dead = False    # do not retry a failing subprocess on every 100 ms frame
    barge_gate = BargeGate(grace_s=BARGE_GRACE_S)

    async def _speak(text: str) -> None:
        # On screen immediately, then spoken when synthesis lands: a correction
        # should still appear if the voice takes a moment or fails.
        await ws.send_json({"type": "chat_event", "text": text, "role": "assistant"})
        try:
            audio = await synthesize_speech(text)
        except Exception as exc:
            log.debug("Speech unavailable: %s", exc)
            return
        if not audio:
            return
        await ws.send_json({"type": "status", "state": "speaking"})
        await ws.send_json(
            {
                "type": "audio",
                "data": base64.b64encode(audio).decode("ascii"),
                "text": text,
            }
        )

    async def _on_wake() -> None:
        await ipc_server.set_screen_glow(True)
        await ws.send_json({"type": "status", "state": "listening"})

    async def _on_speech_onset() -> None:
        """Cut FixO off when the user talks over him. See BargeGate."""
        if not barge_gate.note_onset():
            return
        await ws.send_json({"type": "barge_in"})
        log.info("Barge-in: user spoke over FixO; playback stopped.")

    async def ensure_ear(gate_on_wake: bool) -> Optional[EarLink]:
        """
        One ear per connection, created on demand.

        `gate_on_wake` matters: an always-open microphone must not run speech
        recognition over the whole room, but a client that was just told to
        listen — push-to-talk, or the globe's own button — has already said
        "hear me". Gating that on a wake word loses the command it was asked to
        catch.
        """
        nonlocal ear, ear_dead
        if ear is not None:
            if ear.gate_stt_on_wake != gate_on_wake:
                await ear.stop()
                ear = None
            else:
                return ear
        if ear_dead:
            return None
        candidate = EarLink(
            on_transcript=handle_text,
            on_wake=_on_wake,
            on_speech_onset=_on_speech_onset,
            gate_stt_on_wake=gate_on_wake,
        )
        if await candidate.start():
            ear = candidate
            log.info("Native ear open (wake gate=%s).", "on" if gate_on_wake else "off")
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

    async def run_capabilities(text: str) -> None:
        """
        Act on the [ACTION:...] tags the model asked for.

        Geospatial tags are left to gev_bridge, which owns that surface — two
        dispatchers driving one globe is how the two entry points drifted apart
        before. Everything else goes through the shared capability table.
        """
        ctx = ActionContext(brain=brain, user_text=text)
        for tag in fixo_extract_tags(text):
            if gev_owns(tag["action"]) or tag["action"] in ("sleep", "wake"):
                continue
            result = await fixo_run(tag, ctx)
            if result.text:
                await _speak(result.text)
            if result.card:
                await ws.send_json({"type": "chat_event", "text": result.card,
                                    "role": "assistant"})
            if result.deferred is not None:
                try:
                    report = await result.deferred()
                except Exception as exc:
                    log.warning("Lookup failed: %s", exc)
                    report = f"That lookup failed, sir: {exc}"
                if report:
                    await _speak(report)

    async def handle_text(user_text: str) -> None:
        """
        One utterance in, one answer out.

        This is the single place a spoken sentence is handled, whether it arrives
        as a browser Web-Speech transcript or as PCM through the native ear. Two
        entry points into the brain is how one of them quietly stops working.
        """
        user_text = (user_text or "").strip()
        if not user_text:
            return

        # Tier 0: an obvious globe command answers from the contract without a
        # model round trip, so the globe feels instant.
        gev_hit = gev_fast_intent(user_text)
        if gev_hit:
            _gev_ok, line = await GEV_BRIDGE.dispatch(
                ws, gev_hit["action"], gev_hit.get("target", "")
            )
            if not _gev_ok:
                log.warning("GEV command rejected: %s", line)
            await _speak(line)
            await ws.send_json({"type": "status", "state": "idle"})
            return

        # Activate screen glow telemetry during processing
        await ipc_server.set_screen_glow(True)
        await ws.send_json({"type": "status", "state": "thinking"})

        # Stream LLM response
        messages = [
            {
                "role": "system",
                "content": (
                    "You are FixO, a British butler and macOS developer assistant. "
                    "Economy of language, max 1-2 sentences.\n\n"
                    + fixo_capability_catalogue()
                    + "\n\n"
                    + gev_prompt_block()
                    + ("\n\n" + gev_state_context() if gev_state_context() else "")
                ),
            },
            {"role": "user", "content": user_text},
        ]

        async def on_sentence(sentence: str):
            clean = gev_strip_tags(fixo_strip_tags(sentence))
            if not clean:
                return
            audio_bytes = await synthesize_speech(clean)
            if audio_bytes:
                b64 = base64.b64encode(audio_bytes).decode("ascii")
                await ws.send_json({"type": "audio", "data": b64, "text": sentence})

        try:
            response_text = await brain.stream_chat(
                messages=messages,
                on_sentence_chunk=lambda s: asyncio.create_task(on_sentence(s)),
            )
        except Exception as exc:
            # Silence is the worst possible answer to someone who just spoke.
            log.warning("Brain unavailable: %s", exc)
            await _speak("My brain is not reachable at the moment, sir.")
            await ws.send_json({"type": "status", "state": "idle"})
            await ipc_server.set_screen_glow(False)
            return

        # Globe commands the model asked for, validated against the
        # contract; anything the engine rejects is spoken as a
        # correction rather than left as a promise.
        await gev_run_tags(ws, response_text, speak=_speak)
        await run_capabilities(response_text)

        await ws.send_json({"type": "chat_event",
                                 "text": gev_strip_tags(fixo_strip_tags(response_text))})
        await ws.send_json({"type": "status", "state": "idle"})
        await ipc_server.set_screen_glow(False)

    try:
        while True:
            msg = await ws.receive()

            # ── Microphone: raw s16le 16 kHz mono from the native client ─────
            audio = msg.get("bytes")
            if audio:
                # Not gated by default: a client that has started streaming has
                # already decided to be heard. An always-open ear says so with
                # `fixo_listen {mode: "wake"}` and gets the wake gate instead of
                # running recognition over the whole room.
                await ensure_ear(gate_on_wake=False)
                if ear is not None:
                    await ear.feed(audio)
                continue

            if "text" in msg and msg["text"]:
                data = json.loads(msg["text"])
                msg_type = data.get("type")

                # God's Eye View frames: command results, suggestion requests,
                # and chip taps. Same handler as the legacy backend, so the
                # globe protocol exists in exactly one place.
                if await gev_inbound(ws, data, speak=_speak):
                    continue

                if msg_type == "fixo_listen":
                    # The client is asking to be heard. Push-to-talk skips the
                    # wake gate — the user already said "listen". An always-open
                    # ear must not run speech recognition over the whole room.
                    if data.get("off"):
                        if ear is not None:
                            await ear.stop()
                            ear = None
                        await ws.send_json({"type": "status", "state": "idle"})
                    else:
                        mode = data.get("mode") or "wake"
                        await ensure_ear(gate_on_wake=(mode != "push_to_talk"))
                        await ws.send_json({"type": "status", "state": "listening"})
                    continue

                if msg_type == "transcript" and data.get("isFinal"):
                    await handle_text(data.get("text", ""))

                elif msg_type == "playback_state":
                    # The client is the only thing that knows whether sound is
                    # actually leaving the machine. Barge-in depends on it.
                    if data.get("playing"):
                        barge_gate.note_playback_start()
                    else:
                        barge_gate.note_playback_stop()

                elif msg_type == "sleep":
                    await ipc_server.set_screen_glow(False)
                    await ws.send_json({"type": "status", "state": "idle"})

                elif msg_type == "wake":
                    await ipc_server.set_screen_glow(True)
                    await ws.send_json({"type": "status", "state": "listening"})

    except WebSocketDisconnect:
        log.info("WebSocket /ws/voice client disconnected.")
    except Exception as e:
        log.warning(f"WebSocket session error: {e}")
    finally:
        if ear is not None:
            await ear.stop()
        gev_release_host(ws)
        await ipc_server.set_screen_glow(False)
