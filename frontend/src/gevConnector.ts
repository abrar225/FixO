/**
 * J.A.R.V.I.S. & God's Eye View Tactical Bridge Connector
 *
 * Manages the embedded God's Eye View 3D planetary engine,
 * bidirectional postMessage command routing, telemetry streams,
 * and HUD viewport state management.
 */

export interface GevTelemetry {
  camera: {
    lat: number;
    lon: number;
    altitude: number;
    heading: number;
    pitch: number;
  };
  tracked: {
    id: string;
    name?: string;
  } | null;
}

export type ViewportMode = "core" | "globe" | "pip";

export interface GevConnectorOptions {
  onTelemetry?: (telemetry: GevTelemetry) => void;
  onTrackedChange?: (tracked: { id: string; name?: string } | null) => void;
  onReady?: () => void;
  onListen?: (listening: boolean) => void;
  onModeChange?: (mode: ViewportMode) => void;
  gevUrl?: string;
}

export interface GevSuggestion {
  label: string;
  action: string;
  args: Record<string, unknown>;
}

class GevConnector {
  private iframe: HTMLIFrameElement | null = null;
  private container: HTMLElement | null = null;
  private isReady: boolean = false;
  private currentMode: ViewportMode = "core";
  private options: GevConnectorOptions = {};
  private pendingCommands = new Map<
    string,
    { resolve: (val: any) => void; reject: (err: any) => void; timer: number }
  >();

  public init(containerId: string = "gev-viewport-container", options: GevConnectorOptions = {}) {
    this.options = options;
    this.container = document.getElementById(containerId);
    if (!this.container) {
      console.warn(`[GEV Connector] Container #${containerId} not found in DOM`);
      return;
    }

    // Lazy load: do not attach the heavy 3D Cesium iframe until the user explicitly requests it.
    // Listen for postMessage from God's Eye View
    window.addEventListener("message", this.handleMessage.bind(this));
  }

  public getGevUrl(): string {
    if (this.options.gevUrl) return this.options.gevUrl;
    const protocol = window.location.protocol === "https:" ? "http:" : window.location.protocol;
    const hostname = window.location.hostname || "localhost";
    return `${protocol}//${hostname}:4173`;
  }

  public ensureIframeAttached(): HTMLIFrameElement | null {
    if (this.iframe) return this.iframe;
    if (!this.container) return null;

    const gevUrl = this.getGevUrl();

    // Create and attach iframe lazily on demand
    this.iframe = document.createElement("iframe");
    this.iframe.id = "gev-iframe";
    this.iframe.className = "gev-viewport-iframe";
    this.iframe.src = gevUrl;
    this.iframe.allow = "autoplay; fullscreen; geolocation";
    this.iframe.tabIndex = -1;

    this.iframe.onerror = () => {
      console.warn("[GEV Connector] Planetary uplink glitch detected, retrying...");
      setTimeout(() => {
        if (this.iframe && !this.isReady) {
          this.iframe.src = this.getGevUrl();
        }
      }, 1500);
    };

    this.container.appendChild(this.iframe);
    return this.iframe;
  }

  private handleMessage(event: MessageEvent) {
    const data = event.data;
    if (!data || data.source !== "gods_eye_view") return;

    if (data.type === "gev_ready") {
      console.log("[GEV Connector] Tactical Planetary Engine linked and ready");
      this.isReady = true;
      if (this.options.onReady) this.options.onReady();
    } else if (data.type === "gev_telemetry") {
      if (this.options.onTelemetry) {
        this.options.onTelemetry(data as GevTelemetry);
      }
    } else if (data.type === "gev_tracked_change") {
      if (this.options.onTrackedChange) {
        this.options.onTrackedChange(data.tracked);
      }
    } else if (data.type === "fixo_listen") {
      // The globe's ear button. The tab cannot hand its own microphone to the
      // daemon as PCM, but "listen now" is exactly what waking the always-on
      // recognizer does.
      if (this.options.onListen) this.options.onListen(!data.off);
    } else if (data.type === "gev_response") {
      const pending = this.pendingCommands.get(data.id);
      if (pending) {
        window.clearTimeout(pending.timer);
        this.pendingCommands.delete(data.id);
        if (data.ok) {
          pending.resolve(data.result);
        } else {
          pending.reject(new Error(data.error || "GEV command failed"));
        }
      }
    }
  }

  /**
   * Send command to GEV via postMessage
   */
  public async sendCommand(action: string, args: Record<string, any> = {}): Promise<any> {
    this.ensureIframeAttached();

    // If not ready yet, wait for handshake with timeout
    if (!this.isReady) {
      await new Promise<void>((resolve, reject) => {
        const timer = window.setTimeout(() => reject(new Error("GEV planetary engine startup timeout")), 12000);
        const check = () => {
          if (this.isReady) {
            window.clearTimeout(timer);
            resolve();
          } else {
            setTimeout(check, 80);
          }
        };
        check();
      });
    }

    if (!this.iframe || !this.iframe.contentWindow) {
      throw new Error("GEV iframe is not initialized");
    }

    const id = `cmd_${Date.now()}_${Math.random().toString(36).substr(2, 6)}`;

    return new Promise((resolve, reject) => {
      const timer = window.setTimeout(() => {
        this.pendingCommands.delete(id);
        reject(new Error(`GEV command timeout: ${action}`));
      }, 15000);

      this.pendingCommands.set(id, { resolve, reject, timer });

      this.iframe!.contentWindow!.postMessage(
        {
          source: "fixo_jarvis",
          type: "gev_command",
          id,
          action,
          args,
        },
        "*"
      );
    });
  }

  /**
   * Switch Viewport presentation mode
   */
  public setViewportMode(mode: ViewportMode) {
    this.currentMode = mode;
    const orbCanvas = document.getElementById("orb-canvas");
    const container = this.container;
    const globeBtn = document.getElementById("btn-toggle-globe");

    if (mode === "globe" || mode === "pip") {
      this.ensureIframeAttached();
      if (this.isReady && this.iframe?.contentWindow) {
        this.iframe.contentWindow.postMessage(
          { source: "fixo_jarvis", type: "gev_resume" },
          "*"
        );
      }
    } else if (mode === "core") {
      if (this.isReady && this.iframe?.contentWindow) {
        this.iframe.contentWindow.postMessage(
          { source: "fixo_jarvis", type: "gev_pause" },
          "*"
        );
      }
    }

    if (container) {
      container.classList.remove("mode-core", "mode-globe", "mode-pip");
      container.classList.add(`mode-${mode}`);
    }

    if (orbCanvas) {
      orbCanvas.classList.remove("orb-hidden", "orb-pip");
      if (mode === "globe") {
        orbCanvas.classList.add("orb-hidden");
      } else if (mode === "pip") {
        orbCanvas.classList.add("orb-pip");
      }
    }

    if (globeBtn) {
      globeBtn.classList.toggle("active", mode === "globe" || mode === "pip");
    }

    const telemetryEl = document.getElementById("hud-gev-telemetry");
    if (telemetryEl) {
      telemetryEl.style.display = mode === "core" ? "none" : "flex";
    }

    if (this.options.onModeChange) {
      this.options.onModeChange(mode);
    }
  }

  public getViewportMode(): ViewportMode {
    return this.currentMode;
  }

  public toggleGlobeView() {
    if (this.currentMode === "core") {
      this.setViewportMode("globe");
    } else if (this.currentMode === "globe") {
      this.setViewportMode("pip");
    } else {
      this.setViewportMode("core");
    }
    return this.currentMode;
  }

  /**
   * Pause rendering without dropping the viewport, so the engine keeps its
   * camera and layer state when FixO returns to the core display.
   */
  public isAttached(): boolean {
    return !!this.iframe;
  }
}

export const gevConnector = new GevConnector();
