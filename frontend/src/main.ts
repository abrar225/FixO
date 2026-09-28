/**
 * J.A.R.V.I.S. — Main entry point & Tactical Command Orchestrator.
 *
 * Coordinates the 3D Arc Reactor gyroscopic visualizer, real-time audio oscilloscope,
 * tactical HUD telemetry overlay, synthesized acoustic feedback, and speech engine.
 */

import { createOrb, type OrbState } from "./orb";
import { createVoiceInput, createAudioPlayer, createMicStream } from "./voice";
import { createClapDetector } from "./clap";
import { createSocket } from "./ws";
import { openSettings, checkFirstTimeSetup } from "./settings";
import { initActivityManager, toggleActivityManager } from "./activity";
import { initChatPanel, toggleChatPanel, addChatMessage } from "./chat";
import { initTacticalHud } from "./hud";
import { createAudioVisualizer } from "./audioVisualizer";
import { soundFx } from "./soundFx";
import { initJarvisCursor } from "./cursor";
import { gevConnector, type GevSuggestion } from "./gevConnector";
import "./style.css";

// Initialize Custom Holographic J.A.R.V.I.S. Cursor
initJarvisCursor();

// ---------------------------------------------------------------------------
// State Machine & Telemetry
// ---------------------------------------------------------------------------

type State = "idle" | "listening" | "thinking" | "speaking" | "sleeping";
let currentState: State = "idle";
let isMuted = false;

const statusEl = document.getElementById("status-text")!;
const errorEl = document.getElementById("error-text")!;
const sysStatusEl = document.getElementById("hud-sys-status");
const clapSensorBadge = document.getElementById("clap-sensor-badge");
const clapDots = [
  document.getElementById("clap-dot-1"),
  document.getElementById("clap-dot-2"),
  document.getElementById("clap-dot-3"),
];

function showError(msg: string) {
  errorEl.textContent = `[SYSTEM ERROR] ${msg}`;
  errorEl.style.opacity = "1";
  setTimeout(() => {
    errorEl.style.opacity = "0";
  }, 5000);
}

function updateStatus(state: State) {
  const labels: Record<State, string> = {
    idle: "ONLINE // AWAITING COMMAND",
    listening: "LISTENING // AUDIO DETECTED",
    thinking: "PROCESSING // NEURAL SYNAPSE ACTIVE",
    speaking: "SYNTHESIZING // VOICE OUTPUT",
    sleeping: "STANDBY // SLEEP MODE ENGAGED",
  };
  statusEl.textContent = labels[state];

  if (sysStatusEl) {
    if (state === "sleeping") {
      sysStatusEl.textContent = "STANDBY";
      sysStatusEl.className = "diag-val text-dim";
    } else if (state === "thinking") {
      sysStatusEl.textContent = "SYNAPSE.BUSY";
      sysStatusEl.className = "diag-val text-gold";
    } else {
      sysStatusEl.textContent = "SYS.ONLINE";
      sysStatusEl.className = "diag-val text-cyan";
    }
  }
}

// ---------------------------------------------------------------------------
// 3D Arc Reactor & Real-Time Audio Visualizer Canvas
// ---------------------------------------------------------------------------

const canvas = document.getElementById("orb-canvas") as HTMLCanvasElement;
const orb = createOrb(canvas);

const audioCanvas = document.getElementById("audio-visualizer-canvas") as HTMLCanvasElement;
const visualizer = createAudioVisualizer(audioCanvas);
visualizer.start();

const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
const WS_URL = `${wsProto}//${window.location.host}/ws/voice`;
const socket = createSocket(WS_URL);

const audioPlayer = createAudioPlayer();
const audioCtx = audioPlayer.getAnalyser().context as AudioContext;
orb.setAnalyser(audioPlayer.getAnalyser());
visualizer.setAnalyser(audioPlayer.getAnalyser());

// ---------------------------------------------------------------------------
// Native STT Stream & Acoustic Clap Detector
// ---------------------------------------------------------------------------

let sttMode: "webspeech" | "native" = "webspeech";
// Phase 1.5: mic PCM streams in every state (barge-in needs the mic hot while
// FixO speaks; the server handles echo-grace and sustain logic).
const micStream = createMicStream(
  (buf) => {
    if (sttMode === "native" && socket.isConnected()) {
      socket.sendBinary(buf);
    }
  },
  (msg: string) => showError(msg)
);

const clapDetector = createClapDetector(
  audioCtx,
  () => {
    console.log("[J.A.R.V.I.S.] Acoustic triple clap confirmed. Disengaging standby...");
    if (clapSensorBadge) clapSensorBadge.classList.add("armed");
    clapDots.forEach((dot) => {
      if (dot) dot.style.background = "var(--fixo-cyan)";
    });
    setTimeout(() => {
      clapDots.forEach((dot) => {
        if (dot) dot.style.background = "";
      });
    }, 1500);
    wakeUp("clap");
  },
  (count) => {
    if (currentState === "sleeping") {
      statusEl.textContent = `ACOUSTIC CLAP DETECTED (${count}/3)...`;
      clapDots.forEach((dot, idx) => {
        if (dot) {
          dot.style.background = idx < count ? "var(--fixo-cyan)" : "";
        }
      });
      setTimeout(() => {
        if (currentState === "sleeping") {
          statusEl.textContent = "STANDBY // SAY 'HEY FIXO' OR CLAP 3x";
          clapDots.forEach((dot) => {
            if (dot) dot.style.background = "";
          });
        }
      }, 1200);
    }
  }
);

// ---------------------------------------------------------------------------
// Subsystems: Chat & Activity HUD
// ---------------------------------------------------------------------------

initActivityManager();
initChatPanel((text: string) => {
  if (currentState === "sleeping") {
    wakeUp("chat");
  }
  audioPlayer.stop();
  socket.send({ type: "transcript", text, isFinal: true });
  transition("thinking");
});

// ---------------------------------------------------------------------------
// State Transitions & Lifecycle
// ---------------------------------------------------------------------------

function transition(newState: State) {
  if (newState === currentState) return;
  currentState = newState;
  orb.setState(newState as OrbState);
  updateStatus(newState);

  switch (newState) {
    case "sleeping":
      soundFx.playSleep();
      voiceInput.setSleeping(true);
      clapDetector.start();
      break;
    case "idle":
      if (!isMuted) voiceInput.resume();
      break;
    case "listening":
      voiceInput.setSleeping(false);
      if (!isMuted) voiceInput.resume();
      break;
    case "thinking":
      soundFx.playThinking();
      voiceInput.pause();
      break;
    case "speaking":
      voiceInput.pause();
      break;
  }
}

function wakeUp(source: string = "voice", notifyServer: boolean = true) {
  if (currentState !== "sleeping" && !isMuted) return;
  console.log(`[J.A.R.V.I.S.] Waking up from ${source}`);
  soundFx.playWake();
  isMuted = false;
  btnMute.classList.remove("muted");
  voiceInput.setSleeping(false);
  if (sttMode === "native") micStream.start();
  transition("listening");
  if (notifyServer) {
    socket.send({ type: "wake", source });
  }
}

function goToSleep(notifyServer: boolean = true) {
  if (currentState === "sleeping" && isMuted) return;
  console.log("[J.A.R.V.I.S.] Switching to low-power standby");
  audioPlayer.stop();
  voiceInput.setSleeping(true);
  isMuted = true;
  btnMute.classList.add("muted");
  transition("sleeping");
  if (notifyServer) {
    socket.send({ type: "sleep" });
  }
}

// ---------------------------------------------------------------------------
// Voice Input Setup
// ---------------------------------------------------------------------------

const voiceInput = createVoiceInput(
  (text: string) => {
    audioPlayer.stop();
    socket.send({ type: "transcript", text, isFinal: true });
    transition("thinking");
    addChatMessage({
      id: `usr_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      role: "user",
      text,
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
    });
  },
  (msg: string) => {
    showError(msg);
  },
  {
    onWakeWord: (wakePhrase: string) => {
      console.log(`[J.A.R.V.I.S.] Wake word triggered: "${wakePhrase}"`);
      wakeUp("voice", true);
    },
    onSleepCommand: (sleepPhrase: string) => {
      console.log(`[J.A.R.V.I.S.] Sleep command confirmed: "${sleepPhrase}"`);
      audioPlayer.stop();
      goToSleep(true);
    },
  }
);

// Phase 1.5: report playback state so the server can arm barge-in detection
let playbackReported = false;
// Phase 2.2: sentence-streaming playback — stay "speaking" between chunks
let streamActive = false;
let streamEndReceived = false;
audioPlayer.onFinished(() => {
  if (playbackReported) {
    playbackReported = false;
    socket.send({ type: "playback_state", playing: false });
  }
  if (streamActive && !streamEndReceived) {
    return; // mid-stream gap: next sentence is still synthesizing
  }
  if (streamEndReceived) {
    streamEndReceived = false;
    streamActive = false;
  }
  if (currentState !== "sleeping") {
    transition("listening");
  }
});

// ---------------------------------------------------------------------------
// WebSocket Message Processing
// ---------------------------------------------------------------------------

socket.onMessage((msg) => {
  const type = msg.type as string;

  if (type === "audio") {
    const audioData = msg.data as string;
    if (msg.stream) {
      streamActive = true;
    } else {
      // non-streaming audio resets any stale stream state
      streamActive = false;
      streamEndReceived = false;
    }
    if (audioData) {
      if (currentState !== "speaking" && currentState !== "sleeping") {
        transition("speaking");
      }
      if (!playbackReported) {
        playbackReported = true;
        socket.send({ type: "playback_state", playing: true });
      }
      audioPlayer.enqueue(audioData);
    } else {
      if (playbackReported) {
        playbackReported = false;
        socket.send({ type: "playback_state", playing: false });
      }
      if (currentState !== "sleeping") {
        transition("idle");
      }
    }
    if (msg.text) {
      console.log("[J.A.R.V.I.S.]", msg.text);
      addChatMessage({
        id: `fixo_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        role: "fixo",
        text: msg.text as string,
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
      });
    }
  } else if (type === "stream_end") {
    // Last sentence of a streamed response enqueued — playback end flips state
    streamEndReceived = true;
    if (msg.text) {
      console.log("[J.A.R.V.I.S.]", msg.text);
      addChatMessage({
        id: `fixo_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        role: "fixo",
        text: msg.text as string,
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
      });
    }
  } else if (type === "barge_in") {
    console.log("[J.A.R.V.I.S.] Barge-in — standing down, sir.");
    audioPlayer.stop();
    streamActive = false;
    streamEndReceived = false;
    if (playbackReported) {
      playbackReported = false;
      socket.send({ type: "playback_state", playing: false });
    }
    if (currentState !== "sleeping") {
      transition("listening");
      statusEl.textContent = "listening...";
    }
  } else if (type === "chat_event") {
    if (msg.message) {
      addChatMessage(msg.message as any);
    }
  } else if (type === "sleep") {
    goToSleep(false);
  } else if (type === "wake") {
    wakeUp("server", false);
  } else if (type === "stt_mode") {
    sttMode = (msg.mode as string) === "native" ? "native" : "webspeech";
    console.log(`[J.A.R.V.I.S.] STT mode: ${sttMode}${msg.reason ? ` (${msg.reason})` : ""}`);
    const sttLabel = document.getElementById("hud-stt-mode-label");
    if (sttLabel) sttLabel.textContent = sttMode.toUpperCase();

    if (sttMode === "native") {
      voiceInput.stop();
      micStream.start();
    } else {
      micStream.stop();
      if (currentState !== "sleeping" && !isMuted) voiceInput.start();
    }
  } else if (type === "stt_partial") {
    if ((currentState === "listening" || currentState === "idle") && msg.text) {
      statusEl.textContent = `INPUT // ${msg.text}`;
    }
  } else if (type === "status") {
    const state = msg.state as string;
    if (state === "thinking" && currentState !== "sleeping") {
      transition("thinking");
      if (msg.text) statusEl.textContent = (msg.text as string).toUpperCase();
    } else if (state === "working" && currentState !== "sleeping") {
      transition("thinking");
      statusEl.textContent = ((msg.text as string) || "EXECUTING SUBROUTINE...").toUpperCase();
    } else if (state === "idle" && currentState !== "sleeping") {
      transition("idle");
    } else if (state === "sleeping") {
      goToSleep(false);
    }
  } else if (type === "text") {
    console.log("[J.A.R.V.I.S.]", msg.text);
  } else if (type === "gev_command") {
    // FixO's Python bridge has already validated this against GEV's real
    // command contract. This side is a relay: run it, report the outcome back,
    // and let the bridge decide what FixO says. No verb mapping lives here.
    const commandId = msg.id as string;
    const action = msg.action as string;
    const args = (msg.args as Record<string, unknown>) || {};
    if (gevConnector.getViewportMode() === "core") {
      gevConnector.setViewportMode("globe");
    }
    gevConnector
      .sendCommand(action, args)
      .then((result) => {
        socket.send({ type: "gev_result", id: commandId, ok: true, result });
      })
      .catch((err: unknown) => {
        socket.send({
          type: "gev_result",
          id: commandId,
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
      });
  } else if (type === "gev_viewport") {
    // Viewport presentation is host chrome, not a geospatial command. A native
    // FixO window can claim the display, and then this tab must not mount a
    // second globe — two hosts would both answer every command.
    const mode = (msg.mode as "core" | "globe" | "pip") || "globe";
    if (msg.host === "native") {
      gevConnector.setViewportMode("core");
      socket.send({ type: "gev_host_release" });
    } else {
      gevConnector.setViewportMode(mode);
    }
    if (mode !== "core") socket.send({ type: "gev_suggest" });
  } else if (type === "gev_suggestions") {
    showGevSuggestions((msg.suggestions as GevSuggestion[]) || []);
  } else if (type === "task_spawned") {
    console.log("[task]", "spawned:", msg.task_id, msg.prompt);
  } else if (type === "task_complete") {
    console.log("[task]", "complete:", msg.task_id, msg.status, msg.summary);
  }
});

// ---------------------------------------------------------------------------
// Audio Context Activation
// ---------------------------------------------------------------------------

function ensureAudioAndVoice() {
  const ctx = audioPlayer.getAnalyser().context as AudioContext;
  if (ctx.state === "suspended") {
    ctx.resume().then(() => console.log("[audio] context resumed"));
  }
  if (currentState !== "sleeping" && !isMuted) {
    voiceInput.resume();
    transition("listening");
  }
}
document.addEventListener("click", ensureAudioAndVoice, { once: true });
document.addEventListener("keydown", ensureAudioAndVoice, { once: true });

// ---------------------------------------------------------------------------
// UI Controls & Tactical HUD Bindings
// ---------------------------------------------------------------------------

const btnChat = document.getElementById("btn-chat")!;
const btnActivity = document.getElementById("btn-activity")!;
const btnMute = document.getElementById("btn-mute")!;
const btnMenu = document.getElementById("btn-menu")!;
const btnSoundFx = document.getElementById("btn-sound-fx");
const btnPtt = document.getElementById("btn-ptt");
const menuDropdown = document.getElementById("menu-dropdown")!;
const btnRestart = document.getElementById("btn-restart")!;
const btnFixSelf = document.getElementById("btn-fix-self")!;
const btnSettings = document.getElementById("btn-settings")!;

// Tactical HUD Engine (Parallax, Clock, Keyboard Hotkeys)
initTacticalHud({
  onToggleChat: () => {
    soundFx.playClick();
    toggleChatPanel();
  },
  onToggleActivity: () => {
    soundFx.playClick();
    toggleActivityManager();
  },
  onToggleSettings: () => {
    soundFx.playClick();
    openSettings();
  },
  onToggleMute: () => {
    soundFx.playClick();
    if (currentState === "sleeping") {
      wakeUp("hotkey");
    } else {
      goToSleep();
    }
  },
  onToggleGlobe: () => {
    soundFx.playClick();
    gevConnector.toggleGlobeView();
  },
  onPushToTalkStart: () => {
    if (btnPtt) btnPtt.classList.add("ptt-active");
    wakeUp("ptt");
  },
  onPushToTalkEnd: () => {
    if (btnPtt) btnPtt.classList.remove("ptt-active");
  },
});

btnChat?.addEventListener("click", (e) => {
  e.stopPropagation();
  soundFx.playClick();
  toggleChatPanel();
});

btnActivity?.addEventListener("click", (e) => {
  e.stopPropagation();
  soundFx.playClick();
  toggleActivityManager();
});

btnMute.addEventListener("click", (e) => {
  e.stopPropagation();
  soundFx.playClick();
  if (currentState === "sleeping") {
    wakeUp("button");
  } else {
    goToSleep();
  }
});

btnSoundFx?.addEventListener("click", (e) => {
  e.stopPropagation();
  const enabled = soundFx.toggle();
  btnSoundFx.classList.toggle("active", enabled);
  btnSoundFx.title = enabled ? "Disable SFX Audio" : "Enable SFX Audio";
});

const btnToggleGlobe = document.getElementById("btn-toggle-globe");
btnToggleGlobe?.addEventListener("click", (e) => {
  e.stopPropagation();
  soundFx.playClick();
  gevConnector.toggleGlobeView();
});

// Push-to-Talk button press/release
if (btnPtt) {
  const startPtt = (e: Event) => {
    e.stopPropagation();
    btnPtt.classList.add("ptt-active");
    wakeUp("ptt");
  };
  const stopPtt = (e: Event) => {
    e.stopPropagation();
    btnPtt.classList.remove("ptt-active");
  };

  btnPtt.addEventListener("mousedown", startPtt);
  btnPtt.addEventListener("mouseup", stopPtt);
  btnPtt.addEventListener("touchstart", startPtt);
  btnPtt.addEventListener("touchend", stopPtt);
}

btnMenu.addEventListener("click", (e) => {
  e.stopPropagation();
  soundFx.playClick();
  menuDropdown.style.display = menuDropdown.style.display === "none" ? "block" : "none";
});

document.addEventListener("click", () => {
  menuDropdown.style.display = "none";
});

btnRestart.addEventListener("click", async (e) => {
  e.stopPropagation();
  soundFx.playClick();
  menuDropdown.style.display = "none";
  statusEl.textContent = "REBOOTING ASSISTANT ENGINE...";
  try {
    await fetch("/api/restart", { method: "POST" });
    setTimeout(() => window.location.reload(), 4000);
  } catch {
    statusEl.textContent = "RESTART FAILED";
  }
});

btnFixSelf.addEventListener("click", (e) => {
  e.stopPropagation();
  soundFx.playClick();
  menuDropdown.style.display = "none";
  socket.send({ type: "fix_self" });
  statusEl.textContent = "ENGAGING WORK MODE & SELF-REPAIR...";
});

btnSettings?.addEventListener("click", (e) => {
  e.stopPropagation();
  soundFx.playClick();
  menuDropdown.style.display = "none";
  openSettings();
});

// Initial bootup sequence
setTimeout(() => {
  if (sttMode !== "native") voiceInput.start();
  transition("listening");
}, 1000);

setTimeout(() => {
  checkFirstTimeSetup();
}, 2000);

// ---------------------------------------------------------------------------
// Initialize God's Eye View Planetary Tactical Engine
// ---------------------------------------------------------------------------

// Suggestions are generated server-side from live engine state and re-checked
// against GEV's command contract, so a chip can only ever be something the
// engine is able to do right now.
function showGevSuggestions(items: GevSuggestion[]) {
  let bar = document.getElementById("gev-suggestions");
  if (!bar) {
    bar = document.createElement("div");
    bar.id = "gev-suggestions";
    bar.className = "gev-suggestions";
    document.body.appendChild(bar);
  }
  bar.innerHTML = "";
  if (!items.length) {
    bar.classList.remove("visible");
    return;
  }
  for (const item of items) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "gev-chip";
    chip.textContent = item.label;
    chip.addEventListener("click", () => {
      socket.send({ type: "gev_invoke", action: item.action, args: item.args });
      chip.classList.add("invoked");
    });
    bar.appendChild(chip);
  }
  bar.classList.add("visible");
}

gevConnector.init("gev-viewport-container", {
  onTelemetry: (telemetry) => {
    const coordsEl = document.getElementById("hud-gev-coords");
    if (coordsEl && telemetry.camera) {
      const lat = telemetry.camera.lat;
      const lon = telemetry.camera.lon;
      const altKm = (telemetry.camera.altitude / 1000).toFixed(1);
      const latDir = lat >= 0 ? "N" : "S";
      const lonDir = lon >= 0 ? "E" : "W";
      coordsEl.textContent = `${Math.abs(lat).toFixed(2)}° ${latDir}, ${Math.abs(lon).toFixed(2)}° ${lonDir} // ${altKm}KM`;
    }
    // Forward the stream GEV already pushes so FixO knows what is on screen
    // without asking. This is what resolves "what's that?" and "zoom in on it".
    socket.send({
      type: "gev_telemetry",
      camera: telemetry.camera,
      tracked: telemetry.tracked ?? null,
    });
  },
  onTrackedChange: (tracked) => {
    if (tracked) {
      statusEl.textContent = `TARGET LOCKED // ${(tracked.name || tracked.id).toUpperCase()}`;
    }
    socket.send({ type: "gev_tracked_change", tracked: tracked ?? null });
  },
  onListen: (listening) => {
    // The globe's ear button. This tab already carries an always-on recognizer
    // waiting for a wake word; pressing the button means "skip the wait".
    if (listening) voiceInput.setSleeping(false);
  },
  onReady: () => {
    console.log("[J.A.R.V.I.S.] God's Eye View planetary engine synchronized.");
    // Asks the server to pull one authoritative snapshot (style, layers, counts);
    // everything after this arrives free via the telemetry stream above.
    socket.send({ type: "gev_ready" });
  },
  onModeChange: (mode) => {
    if (mode === "globe") {
      orb.pause();
    } else {
      orb.resume();
    }
  },
});

