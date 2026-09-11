/**
 * Voice input (Web Speech API) and audio output (AudioContext) for JARVIS.
 */

// ---------------------------------------------------------------------------
// Speech Recognition
// ---------------------------------------------------------------------------

export interface VoiceInput {
  start(): void;
  stop(): void;
  pause(): void;
  resume(): void;
  setSleeping(sleeping: boolean): void;
  isSleeping(): boolean;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
declare const webkitSpeechRecognition: any;

// Primary wake phrases
const WAKE_PHRASES = [
  "hey fixo",
  "fixo",
  "listen fixo",
  "wake up fixo",
  "are you there fixo",
  "hey jarvis",
  "jarvis",
  "listen jarvis",
  "wake up",
  "wake up jarvis",
  "start listening",
  "are you there jarvis",
];

// Phonetic variants Chrome's speech engine commonly produces for "FixO"
// (misrecognitions due to "FixO" being a made-up word)
const FIXO_PHONETIC_VARIANTS = [
  "fix o", "fix-o", "fixer", "fixed", "fixed o", "fisica", "fishy",
  "fisco", "fresco", "fixico", "vixo", "pixo", "six o", "flixo",
  "fikso", "fixture", "ficko", "fix you", "fix oh", "fix", "fig o",
  "fix ow", "fixer o", "fix au",
];

const SLEEP_PHRASES = [
  "shut up",
  "shut the fuck up",
  "stop listening",
  "go to sleep",
  "be quiet",
  "turn off mic",
  "turn off the mic",
  "turn your mic off",
  "stay idle",
  "mute",
  "sleep",
];

export function createVoiceInput(
  onTranscript: (text: string) => void,
  onError: (msg: string) => void,
  callbacks?: {
    onWakeWord?: (wakePhrase: string) => void;
    onSleepCommand?: (sleepPhrase: string) => void;
  }
): VoiceInput {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const SR = (window as any).SpeechRecognition || (typeof webkitSpeechRecognition !== "undefined" ? webkitSpeechRecognition : null);
  if (!SR) {
    onError("Speech recognition not supported in this browser");
    return {
      start() {},
      stop() {},
      pause() {},
      resume() {},
      setSleeping() {},
      isSleeping: () => false,
    };
  }

  const recognition = new SR();
  recognition.continuous = true;
  recognition.interimResults = true;
  recognition.lang = "en-US";

  let shouldListen = false;
  let paused = false;
  let sleeping = false;
  let restartTimeout: any = null;

  function safeStart() {
    if (!shouldListen || paused) return;
    try {
      recognition.start();
    } catch (err: any) {
      if (err.name !== "InvalidStateError") {
        console.debug("[voice] recognition start:", err.message || err);
      }
    }
  }

  function matchesWakeWord(text: string): string | null {
    const t = text.toLowerCase().trim();
    // Exact phrase match
    for (const phrase of WAKE_PHRASES) {
      if (t === phrase || t.startsWith(phrase + " ") || t.endsWith(" " + phrase) || t.includes(" " + phrase + " ")) {
        return phrase;
      }
    }
    // Phonetic fuzzy match for "FixO" misrecognitions
    for (const variant of FIXO_PHONETIC_VARIANTS) {
      if (t === variant || t.startsWith(variant + " ") || t.includes(" " + variant + " ") || t.endsWith(" " + variant)) {
        return "fixo";
      }
    }
    return null;
  }

  function matchesSleepCommand(text: string): string | null {
    const t = text.toLowerCase().trim();
    for (const phrase of SLEEP_PHRASES) {
      if (t === phrase || t.startsWith(phrase + " ") || t.endsWith(" " + phrase) || t.includes(" " + phrase + " ")) {
        return phrase;
      }
    }
    return null;
  }

  recognition.onresult = (event: any) => {
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const isFinal = Boolean(event.results[i].isFinal);
      const text = event.results[i][0].transcript.trim();
      if (!text) continue;

      console.log(`[voice] heard: "${text}" (final: ${isFinal}, sleeping: ${sleeping})`);

      if (sleeping) {
        // Check both interim and final results for wake word — faster response
        const wakeMatch = matchesWakeWord(text);
        if (wakeMatch) {
          console.log(`[voice] Wake word detected: "${wakeMatch}"`);
          sleeping = false;
          callbacks?.onWakeWord?.(wakeMatch);
        }
      } else {
        // In active mode: check for sleep commands on final transcript only
        if (isFinal) {
          const sleepMatch = matchesSleepCommand(text);
          if (sleepMatch) {
            console.log(`[voice] Sleep command detected: "${sleepMatch}"`);
            sleeping = true;
            callbacks?.onSleepCommand?.(sleepMatch);
            return;
          }
          onTranscript(text);
        }
      }
    }
  };

  recognition.onend = () => {
    if (shouldListen && !paused) {
      clearTimeout(restartTimeout);
      restartTimeout = setTimeout(safeStart, 200);
    }
  };

  recognition.onerror = (event: any) => {
    console.warn("[voice] recognition error:", event.error);
    if (event.error === "not-allowed" || event.error === "service-not-allowed") {
      onError("Microphone access denied. Please click the mic icon in Chrome address bar to allow.");
      shouldListen = false;
    } else if (event.error === "network") {
      clearTimeout(restartTimeout);
      restartTimeout = setTimeout(safeStart, 1000);
    } else if (event.error === "aborted" || event.error === "no-speech") {
      // Expected during silence or pause
    } else {
      clearTimeout(restartTimeout);
      restartTimeout = setTimeout(safeStart, 400);
    }
  };

  return {
    start() {
      shouldListen = true;
      paused = false;
      safeStart();
    },
    stop() {
      shouldListen = false;
      paused = false;
      clearTimeout(restartTimeout);
      try {
        recognition.stop();
      } catch {}
    },
    pause() {
      paused = true;
      clearTimeout(restartTimeout);
      try {
        recognition.stop();
      } catch {}
    },
    resume() {
      paused = false;
      if (shouldListen) {
        safeStart();
      }
    },
    setSleeping(val: boolean) {
      sleeping = val;
    },
    isSleeping: () => sleeping,
  };
}

// ---------------------------------------------------------------------------
// Mic PCM stream (native STT transport — Phase 1.2)
// ---------------------------------------------------------------------------

export interface MicStream {
  start(): Promise<void>;
  stop(): void;
  isActive(): boolean;
}

// Worklet: linear-interpolation resampler to 16 kHz, float32 -> Int16 LE,
// flushed in 640-sample (40 ms) frames.
const PCM_SLICER_WORKLET = `
class PCMSlicer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.phase = this.ratio;
    this.prev = 0;
    this.out = new Int16Array(640);
    this.outLen = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      const cur = ch[i];
      this.phase += 1;
      while (this.phase >= this.ratio) {
        this.phase -= this.ratio;
        const t = 1 - this.phase / this.ratio;
        const v = this.prev + (cur - this.prev) * t;
        const s = v < -1 ? -1 : v > 1 ? 1 : v;
        this.out[this.outLen++] = (s < 0 ? s * 32768 : s * 32767) | 0;
        if (this.outLen >= 640) {
          const buf = this.out.buffer;
          this.port.postMessage(buf, [buf]);
          this.out = new Int16Array(640);
          this.outLen = 0;
        }
      }
      this.prev = cur;
    }
    return true;
  }
}
registerProcessor('pcm-slicer', PCMSlicer);
`;

export function createMicStream(
  onChunk: (pcm: ArrayBuffer) => void,
  onError: (msg: string) => void
): MicStream {
  let ctx: AudioContext | null = null;
  let stream: MediaStream | null = null;
  let node: AudioWorkletNode | null = null;
  let source: MediaStreamAudioSourceNode | null = null;
  let active = false;

  async function start() {
    if (active) return;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      ctx = new AudioContext();
      if (ctx.state === "suspended") await ctx.resume();
      const url = URL.createObjectURL(new Blob([PCM_SLICER_WORKLET], { type: "application/javascript" }));
      await ctx.audioWorklet.addModule(url);
      URL.revokeObjectURL(url);
      source = ctx.createMediaStreamSource(stream);
      node = new AudioWorkletNode(ctx, "pcm-slicer");
      node.port.onmessage = (e: MessageEvent) => {
        if (active && e.data instanceof ArrayBuffer) onChunk(e.data);
      };
      source.connect(node);
      node.connect(ctx.destination);
      active = true;
      console.log(`[mic] PCM stream active @ ${ctx.sampleRate} Hz -> 16 kHz s16le`);
    } catch (err: any) {
      onError("Mic stream unavailable: " + (err?.message || err));
      stop();
    }
  }

  function stop() {
    active = false;
    try { node?.port.close(); } catch {}
    try { node?.disconnect(); } catch {}
    try { source?.disconnect(); } catch {}
    try { stream?.getTracks().forEach((t) => t.stop()); } catch {}
    try { if (ctx && ctx.state !== "closed") ctx.close(); } catch {}
    node = null;
    source = null;
    stream = null;
    ctx = null;
  }

  return { start, stop, isActive: () => active };
}

// ---------------------------------------------------------------------------
// Audio Player
// ---------------------------------------------------------------------------

export interface AudioPlayer {
  enqueue(base64: string): Promise<void>;
  stop(): void;
  getAnalyser(): AnalyserNode;
  onFinished(cb: () => void): void;
}

export function createAudioPlayer(): AudioPlayer {
  const audioCtx = new AudioContext();
  const analyser = audioCtx.createAnalyser();
  analyser.fftSize = 256;
  analyser.smoothingTimeConstant = 0.8;
  analyser.connect(audioCtx.destination);

  const queue: AudioBuffer[] = [];
  let isPlaying = false;
  let currentSource: AudioBufferSourceNode | null = null;
  let finishedCallback: (() => void) | null = null;

  function playNext() {
    if (queue.length === 0) {
      isPlaying = false;
      currentSource = null;
      finishedCallback?.();
      return;
    }

    isPlaying = true;
    const buffer = queue.shift()!;
    const source = audioCtx.createBufferSource();
    source.buffer = buffer;
    source.connect(analyser);
    currentSource = source;

    source.onended = () => {
      if (currentSource === source) {
        playNext();
      }
    };

    source.start();
  }

  return {
    async enqueue(base64: string) {
      if (audioCtx.state === "suspended") {
        audioCtx.resume().catch(() => {});
      }

      try {
        const binary = atob(base64);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) {
          bytes[i] = binary.charCodeAt(i);
        }
        const audioBuffer = await audioCtx.decodeAudioData(bytes.buffer.slice(0));
        queue.push(audioBuffer);
        if (!isPlaying) playNext();
      } catch (err) {
        console.error("[audio] decode error:", err);
        if (!isPlaying) {
          if (queue.length > 0) {
            playNext();
          } else {
            finishedCallback?.();
          }
        }
      }
    },

    stop() {
      queue.length = 0;
      if (currentSource) {
        try {
          currentSource.stop();
        } catch {
          // Already stopped
        }
        currentSource = null;
      }
      isPlaying = false;
    },

    getAnalyser() {
      return analyser;
    },

    onFinished(cb: () => void) {
      finishedCallback = cb;
    },
  };
}
