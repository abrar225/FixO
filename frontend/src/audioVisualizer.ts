/**
 * JARVIS Tactical Audio Oscilloscope & Spectrum Visualizer
 *
 * Renders real-time bilateral oscilloscope waves, acoustic frequency bars,
 * and reticle indicators using Canvas 2D with additive glow effects.
 */

export interface AudioVisualizer {
  setAnalyser(analyser: AnalyserNode | null): void;
  start(): void;
  stop(): void;
  destroy(): void;
}

export function createAudioVisualizer(canvas: HTMLCanvasElement): AudioVisualizer {
  const ctx = canvas.getContext("2d");
  let animationId: number | null = null;
  let currentAnalyser: AnalyserNode | null = null;
  let isRunning = false;

  // Buffer data
  const FFT_SIZE = 256;
  const timeData = new Uint8Array(FFT_SIZE);
  const freqData = new Uint8Array(FFT_SIZE / 2);

  // Resize canvas according to device pixel ratio
  function resize() {
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
  }

  window.addEventListener("resize", resize);
  resize();

  let phase = 0;

  function render() {
    if (!isRunning || !ctx) return;
    animationId = requestAnimationFrame(render);

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    phase += 0.04;

    let hasAudio = false;
    let avgVolume = 0;

    if (currentAnalyser) {
      currentAnalyser.fftSize = FFT_SIZE;
      currentAnalyser.getByteTimeDomainData(timeData);
      currentAnalyser.getByteFrequencyData(freqData);

      let sum = 0;
      for (let i = 0; i < freqData.length; i++) {
        sum += freqData[i];
      }
      avgVolume = sum / (freqData.length * 255);
      if (avgVolume > 0.02) {
        hasAudio = true;
      }
    }

    const midY = h / 2;

    // Draw background subtle grid lines
    ctx.strokeStyle = "rgba(0, 240, 255, 0.06)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(w, midY);
    ctx.moveTo(w * 0.25, 0);
    ctx.lineTo(w * 0.25, h);
    ctx.moveTo(w * 0.5, 0);
    ctx.lineTo(w * 0.5, h);
    ctx.moveTo(w * 0.75, 0);
    ctx.lineTo(w * 0.75, h);
    ctx.stroke();

    // 1. Draw bilateral frequency bars in background
    const barCount = 32;
    const barWidth = (w / barCount) * 0.6;
    const spacing = w / barCount;

    for (let i = 0; i < barCount; i++) {
      const freqIdx = Math.floor((i / barCount) * (freqData.length * 0.7));
      let val = (freqData[freqIdx] || 0) / 255;

      if (!hasAudio) {
        // Idle gentle breathing sine wave
        val = 0.08 + 0.04 * Math.sin(phase * 1.5 + i * 0.3);
      }

      const barH = Math.max(2, val * (h * 0.42));
      const x = i * spacing + (spacing - barWidth) / 2;

      // Outer glow
      ctx.fillStyle = hasAudio
        ? "rgba(0, 240, 255, 0.25)"
        : "rgba(14, 165, 233, 0.12)";
      ctx.fillRect(x, midY - barH, barWidth, barH * 2);

      // Core bright bar
      ctx.fillStyle = hasAudio
        ? "rgba(0, 240, 255, 0.6)"
        : "rgba(14, 165, 233, 0.3)";
      ctx.fillRect(x + 1, midY - barH + 2, Math.max(1, barWidth - 2), Math.max(1, (barH - 2) * 2));
    }

    // 2. Draw sharp central oscilloscope waveform line
    ctx.beginPath();
    ctx.lineWidth = 2;
    ctx.strokeStyle = hasAudio ? "#00f0ff" : "rgba(14, 165, 233, 0.45)";
    ctx.shadowColor = hasAudio ? "#00f0ff" : "rgba(14, 165, 233, 0.3)";
    ctx.shadowBlur = hasAudio ? 10 : 4;

    const sliceWidth = w / (timeData.length - 1);
    let x = 0;

    for (let i = 0; i < timeData.length; i++) {
      let v = (timeData[i] - 128) / 128; // -1 to 1

      if (!hasAudio) {
        // Subtle simulated cybernetic carrier wave
        v = 0.06 * Math.sin(i * 0.15 + phase * 2) * Math.sin(phase * 0.7);
      }

      const y = midY + v * (h * 0.45);

      if (i === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
      x += sliceWidth;
    }

    ctx.stroke();
    ctx.shadowBlur = 0; // reset shadow
  }

  return {
    setAnalyser(analyser: AnalyserNode | null) {
      currentAnalyser = analyser;
    },
    start() {
      if (!isRunning) {
        isRunning = true;
        render();
      }
    },
    stop() {
      isRunning = false;
      if (animationId !== null) {
        cancelAnimationFrame(animationId);
        animationId = null;
      }
    },
    destroy() {
      this.stop();
      window.removeEventListener("resize", resize);
    },
  };
}
