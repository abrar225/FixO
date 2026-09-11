/**
 * JARVIS Tactical Holographic HUD Engine
 *
 * Implements movie-grade Stark Industries FUI (Futuristic User Interface)
 * overlays, precision telemetry clocks, interactive 3D mouse parallax,
 * and tactical status widgets.
 */

export interface HudOptions {
  onToggleChat: () => void;
  onToggleActivity: () => void;
  onToggleSettings: () => void;
  onToggleMute: () => void;
  onToggleGlobe?: () => void;
  onPushToTalkStart?: () => void;
  onPushToTalkEnd?: () => void;
}

export function initTacticalHud(options: HudOptions) {
  const hudContainer = document.getElementById("tactical-hud");
  if (!hudContainer) return;

  // 1. Clock Telemetry Engine (Precision UTC + Local with milliseconds)
  const timeUtcEl = document.getElementById("hud-time-utc");
  const timeLocalEl = document.getElementById("hud-time-local");
  const msEl = document.getElementById("hud-time-ms");

  function updateClock() {
    const now = new Date();
    if (timeLocalEl) {
      timeLocalEl.textContent = now.toLocaleTimeString("en-US", {
        hour12: false,
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
    }
    if (timeUtcEl) {
      const utcHrs = String(now.getUTCHours()).padStart(2, "0");
      const utcMins = String(now.getUTCMinutes()).padStart(2, "0");
      const utcSecs = String(now.getUTCSeconds()).padStart(2, "0");
      timeUtcEl.textContent = `UTC ${utcHrs}:${utcMins}:${utcSecs}`;
    }
    if (msEl) {
      msEl.textContent = String(Math.floor(now.getMilliseconds() / 10)).padStart(2, "0");
    }
    requestAnimationFrame(updateClock);
  }
  requestAnimationFrame(updateClock);

  // 2. HUD Visibility & Mode Toggle
  let isHudVisible = true;
  const toggleBtn = document.getElementById("btn-toggle-hud");

  function setHudVisible(visible: boolean) {
    isHudVisible = visible;
    if (hudContainer) {
      hudContainer.classList.toggle("hud-hidden", !isHudVisible);
    }
    if (toggleBtn) {
      toggleBtn.classList.toggle("active", isHudVisible);
      toggleBtn.title = isHudVisible ? "Hide Tactical HUD (H)" : "Show Tactical HUD (H)";
    }
  }

  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      setHudVisible(!isHudVisible);
    });
  }

  // 4. Keyboard Shortcuts for Pro Tactical Operation
  window.addEventListener("keydown", (e) => {
    // Ignore keystrokes when typing in inputs or textareas
    if (
      e.target instanceof HTMLInputElement ||
      e.target instanceof HTMLTextAreaElement ||
      (e.target as HTMLElement).isContentEditable
    ) {
      return;
    }

    const key = e.key.toLowerCase();

    if (key === "h") {
      setHudVisible(!isHudVisible);
    } else if (key === "c") {
      options.onToggleChat();
    } else if (key === "a") {
      options.onToggleActivity();
    } else if (key === "s") {
      options.onToggleSettings();
    } else if (key === "m") {
      options.onToggleMute();
    } else if (key === "g") {
      options.onToggleGlobe?.();
    } else if (e.code === "Space" && !e.repeat) {
      if (options.onPushToTalkStart) {
        e.preventDefault();
        options.onPushToTalkStart();
      }
    }
  });

  window.addEventListener("keyup", (e) => {
    if (e.code === "Space") {
      if (options.onPushToTalkEnd) {
        options.onPushToTalkEnd();
      }
    }
  });

  return {
    setHudVisible,
    isHudVisible: () => isHudVisible,
  };
}
