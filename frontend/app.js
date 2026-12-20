import { BACKEND_URL, WS_URL, POLICY_MODES, GRAVITY_PRESETS } from "./config.js";
import { LunarRenderer } from "./renderer.js";
import { HudController } from "./hud.js";

class AudioEngine {
  constructor() {
    this.enabled = false;
    this.ctx = null;
    this.noiseBuffer = null;
    this.mainGain = null;
    this.subGain = null;
    this.rcsGain = null;
    this.lastRcsBurstTime = 0;
  }

  _init() {
    if (this.ctx) return;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;

    const ctx = new AudioCtx();
    this.ctx = ctx;

    // 2-second white noise buffer
    const len = ctx.sampleRate * 2;
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    this.noiseBuffer = buf;

    // Main engine low-pass filtered rumble
    const mainNoise = ctx.createBufferSource();
    mainNoise.buffer = buf;
    mainNoise.loop = true;

    const mainFilter = ctx.createBiquadFilter();
    mainFilter.type = "lowpass";
    mainFilter.frequency.value = 130;
    mainFilter.Q.value = 1.4;

    this.mainGain = ctx.createGain();
    this.mainGain.gain.value = 0;

    mainNoise.connect(mainFilter);
    mainFilter.connect(this.mainGain);
    this.mainGain.connect(ctx.destination);
    mainNoise.start();

    // Sub-bass turbine rumble
    const subOsc = ctx.createOscillator();
    subOsc.type = "triangle";
    subOsc.frequency.value = 54;
    this.subGain = ctx.createGain();
    this.subGain.gain.value = 0;
    subOsc.connect(this.subGain);
    this.subGain.connect(ctx.destination);
    subOsc.start();

    // Cold-gas RCS high-frequency hiss channel
    const rcsNoise = ctx.createBufferSource();
    rcsNoise.buffer = buf;
    rcsNoise.loop = true;
    const rcsFilter = ctx.createBiquadFilter();
    rcsFilter.type = "bandpass";
    rcsFilter.frequency.value = 2100;
    rcsFilter.Q.value = 1.1;

    this.rcsGain = ctx.createGain();
    this.rcsGain.gain.value = 0;
    rcsNoise.connect(rcsFilter);
    rcsFilter.connect(this.rcsGain);
    this.rcsGain.connect(ctx.destination);
    rcsNoise.start();
  }

  setEnabled(enabled) {
    this.enabled = Boolean(enabled);
    if (this.enabled) {
      this._init();
      if (this.ctx && this.ctx.state === "suspended") {
        this.ctx.resume();
      }
    } else {
      this.silenceThrusters();
    }
  }

  silenceThrusters() {
    if (!this.ctx) return;
    const t = this.ctx.currentTime;
    this.mainGain?.gain.setTargetAtTime(0, t, 0.03);
    this.subGain?.gain.setTargetAtTime(0, t, 0.03);
    this.rcsGain?.gain.setTargetAtTime(0, t, 0.02);
  }

  updateThrusters(action, isActiveFlight) {
    if (!this.enabled || !this.ctx) return;
    const t = this.ctx.currentTime;

    if (!isActiveFlight) {
      this.silenceThrusters();
      return;
    }

    const firingMain = action === 2;
    this.mainGain.gain.setTargetAtTime(firingMain ? 0.24 : 0, t, 0.025);
    this.subGain.gain.setTargetAtTime(firingMain ? 0.07 : 0, t, 0.03);

    const firingRcs = action === 1 || action === 3;
    if (firingRcs) {
      if (t - this.lastRcsBurstTime > 0.08) {
        this.lastRcsBurstTime = t;
        this.rcsGain.gain.cancelScheduledValues(t);
        this.rcsGain.gain.setValueAtTime(0.085, t);
        this.rcsGain.gain.exponentialRampToValueAtTime(0.015, t + 0.07);
      }
    } else {
      this.rcsGain.gain.setTargetAtTime(0, t, 0.015);
    }
  }

  playTouchdown() {
    if (!this.enabled || !this.ctx) return;
    const t = this.ctx.currentTime;
    const notes = [523.25, 783.99];
    notes.forEach((freq, idx) => {
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, t + idx * 0.09);
      gain.gain.setValueAtTime(0.001, t + idx * 0.09);
      gain.gain.exponentialRampToValueAtTime(0.11, t + idx * 0.09 + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + idx * 0.09 + 0.35);
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start(t + idx * 0.09);
      osc.stop(t + idx * 0.09 + 0.38);
    });
  }

  playCrash() {
    if (!this.enabled || !this.ctx || !this.noiseBuffer) return;
    const t = this.ctx.currentTime;

    // Muffled impact thud
    const thud = this.ctx.createOscillator();
    const thudGain = this.ctx.createGain();
    thud.type = "sine";
    thud.frequency.setValueAtTime(115, t);
    thud.frequency.exponentialRampToValueAtTime(30, t + 0.35);
    thudGain.gain.setValueAtTime(0.28, t);
    thudGain.gain.exponentialRampToValueAtTime(0.0001, t + 0.38);
    thud.connect(thudGain);
    thudGain.connect(this.ctx.destination);
    thud.start(t);
    thud.stop(t + 0.4);

    // Filtered debris rumble
    const noise = this.ctx.createBufferSource();
    noise.buffer = this.noiseBuffer;
    const lp = this.ctx.createBiquadFilter();
    lp.type = "lowpass";
    lp.frequency.setValueAtTime(320, t);
    lp.frequency.exponentialRampToValueAtTime(80, t + 0.45);
    const nGain = this.ctx.createGain();
    nGain.gain.setValueAtTime(0.22, t);
    nGain.gain.exponentialRampToValueAtTime(0.0001, t + 0.45);
    noise.connect(lp);
    lp.connect(nGain);
    nGain.connect(this.ctx.destination);
    noise.start(t);
    noise.stop(t + 0.48);
  }
}

class MissionControlWeb {
  constructor() {
    this.ws = null;
    this.trainedModels = new Set(["shaped"]);
    this.lastFrame = null;
    this.lastOutcomeKey = null;
    this.lastCommandSentAt = null;
    this.manualKeys = new Set();
    this.lastManualAction = 0;
    this.isConnecting = false;
    this.audio = new AudioEngine();

    this._cacheElements();
    this.renderer = new LunarRenderer(this.els.viewportCanvas).start();
    this.hud = new HudController(this.els);

    this._buildPolicyPills();
    this._buildGravityPresets();
    this._bindEvents();
    this.connectWithColdStartCheck();
  }

  _cacheElements() {
    const byId = (id) => document.getElementById(id);
    this.els = {
      viewportCanvas: byId("viewport-canvas"),
      horizonCanvas: byId("horizon-canvas"),
      nnCanvas: byId("nn-canvas"),
      rewardCanvas: byId("reward-chart-canvas"),
      uplinkOverlay: byId("uplink-overlay"),
      uplinkTimer: byId("uplink-timer"),
      uplinkSub: byId("uplink-sub"),
      connDot: byId("conn-dot"),
      connLabel: byId("conn-label"),
      modeTag: byId("header-mode-tag"),
      manualBanner: byId("manual-hint-bar"),
      policyGroup: byId("policy-pills"),
      gravityGroup: byId("gravity-presets"),
      btnWind: byId("btn-wind"),
      btnSlowMo: byId("btn-slowmo"),
      btnPause: byId("btn-pause"),
      btnReset: byId("btn-reset"),
      btnAudio: byId("btn-audio"),
      statLanded: byId("stat-landed"),
      statCrashed: byId("stat-crashed"),
      statSuccess: byId("stat-success"),
      statScore: byId("stat-score"),
      statFuel: byId("stat-fuel"),
      telAlt: byId("tel-alt"),
      telPadX: byId("tel-padx"),
      telVy: byId("tel-vy"),
      telSpeed: byId("tel-speed"),
      telLegs: byId("tel-legs"),
      barShaping: byId("bar-shaping"),
      valShaping: byId("val-shaping"),
      barFuel: byId("bar-fuel"),
      valFuel: byId("val-fuel"),
      barTime: byId("bar-time"),
      valTime: byId("val-time"),
      barTilt: byId("bar-tilt"),
      valTilt: byId("val-tilt"),
    };
  }

  _buildPolicyPills() {
    this.els.policyGroup.innerHTML = "";
    for (const m of POLICY_MODES) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ctrl-pill";
      btn.dataset.mode = m.id;
      btn.textContent = m.label;
      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        this.sendCommand({ mode: m.id });
      });
      this.els.policyGroup.appendChild(btn);
    }
  }

  _buildGravityPresets() {
    this.els.gravityGroup.innerHTML = "";
    for (const g of GRAVITY_PRESETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ctrl-btn gravity-btn";
      btn.dataset.gravity = String(g.value);
      btn.textContent = g.label;
      btn.addEventListener("click", () => {
        this.sendCommand({ gravity: g.value });
      });
      this.els.gravityGroup.appendChild(btn);
    }
  }

  _bindEvents() {
    this.els.btnWind.addEventListener("click", () => {
      const next = !(this.lastFrame?.wind_enabled ?? false);
      this.sendCommand({ wind: next });
    });

    this.els.btnSlowMo.addEventListener("click", () => {
      const next = !(this.lastFrame?.slow_mo ?? false);
      this.sendCommand({ slow_mo: next });
    });

    this.els.btnPause.addEventListener("click", () => {
      const next = !(this.lastFrame?.paused ?? false);
      this.sendCommand({ pause: next });
    });

    this.els.btnReset.addEventListener("click", () => {
      this.hud.resetHistory();
      this.sendCommand({ reset: true });
    });

    this.els.btnAudio.addEventListener("click", () => {
      const next = !this.audio.enabled;
      this.audio.setEnabled(next);
      this.els.btnAudio.classList.toggle("active", next);
      this.els.btnAudio.textContent = next ? "AUDIO ON" : "AUDIO OFF";
    });

    window.addEventListener("keydown", (e) => this._onKeyDown(e));
    window.addEventListener("keyup", (e) => this._onKeyUp(e));
    window.addEventListener("blur", () => {
      this.manualKeys.clear();
      this._syncManualAction();
    });
  }

  _onKeyDown(e) {
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) {
      return;
    }

    const code = e.code;
    const isManual = this.lastFrame?.mode === "manual";

    if (isManual && ["KeyW", "KeyA", "KeyD", "ArrowUp", "ArrowLeft", "ArrowRight"].includes(code)) {
      e.preventDefault();
      this.manualKeys.add(code);
      this._syncManualAction();
      return;
    }

    if (e.repeat) return;

    if (code === "Space") {
      e.preventDefault();
      const next = !(this.lastFrame?.paused ?? false);
      this.sendCommand({ pause: next });
    } else if (code === "KeyR") {
      this.hud.resetHistory();
      this.sendCommand({ reset: true });
    } else if (code === "KeyW" && !isManual) {
      const next = !(this.lastFrame?.wind_enabled ?? false);
      this.sendCommand({ wind: next });
    } else if (code === "Digit1") {
      if (this.trainedModels.has("shaped")) this.sendCommand({ mode: "shaped" });
    } else if (code === "Digit2") {
      if (this.trainedModels.has("naive_hover")) this.sendCommand({ mode: "naive_hover" });
    } else if (code === "Digit3") {
      if (this.trainedModels.has("sparse")) this.sendCommand({ mode: "sparse" });
    }
  }

  _onKeyUp(e) {
    if (this.manualKeys.delete(e.code)) {
      this._syncManualAction();
    }
  }

  _syncManualAction() {
    let act = 0;
    if (this.manualKeys.has("KeyW") || this.manualKeys.has("ArrowUp")) {
      act = 2; // Main bottom engine
    } else if (this.manualKeys.has("KeyA") || this.manualKeys.has("ArrowLeft")) {
      act = 3; // Right RCS pushes rocket left
    } else if (this.manualKeys.has("KeyD") || this.manualKeys.has("ArrowRight")) {
      act = 1; // Left RCS pushes rocket right
    }
    if (act !== this.lastManualAction) {
      this.lastManualAction = act;
      if (this.lastFrame?.mode === "manual") {
        this.sendCommand({ manual_action: act });
      }
    }
  }

  sendCommand(obj) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.lastCommandSentAt = performance.now();
      this.ws.send(JSON.stringify(obj));
    }
  }

  _setConnectionUi(state, label) {
    this.els.connDot.className = `conn-dot ${state}`;
    this.els.connLabel.textContent = label;
  }

  _showUplinkOverlay(visible, elapsedSec = 0, subText = "") {
    this.els.uplinkOverlay.classList.toggle("hidden", !visible);
    if (visible) {
      const s = Math.floor(elapsedSec);
      const mm = String(Math.floor(s / 60)).padStart(2, "0");
      const ss = String(s % 60).padStart(2, "0");
      this.els.uplinkTimer.textContent = `ELAPSED ${mm}:${ss}`;
      if (subText) this.els.uplinkSub.textContent = subText;
    }
  }

  async connectWithColdStartCheck() {
    if (this.isConnecting) return;
    this.isConnecting = true;
    this._setConnectionUi("waking", "CONNECTING");

    const startedAt = performance.now();
    let overlayTimer = setTimeout(() => {
      this._showUplinkOverlay(
        true,
        (performance.now() - startedAt) / 1000,
        "Waking Render Simulation Server (~30-50s on free tier)..."
      );
    }, 2000);

    const timerTick = setInterval(() => {
      const elapsed = (performance.now() - startedAt) / 1000;
      if (elapsed >= 2.0) {
        this._showUplinkOverlay(true, elapsed);
      }
    }, 500);

    let healthData = null;
    while (!healthData) {
      try {
        const reqStart = performance.now();
        const ctrl = new AbortController();
        const abortId = setTimeout(() => ctrl.abort(), 5000);
        const res = await fetch(`${BACKEND_URL}/health`, { signal: ctrl.signal, cache: "no-store" });
        clearTimeout(abortId);

        if (res.ok) {
          const rtt = performance.now() - reqStart;
          this.renderer.setConfig({ latencyMs: rtt });
          healthData = await res.json();
          break;
        }
      } catch {
        // Server still cold-starting or offline; wait and retry
      }
      await new Promise((r) => setTimeout(r, 2200));
    }

    clearTimeout(overlayTimer);
    clearInterval(timerTick);
    this._showUplinkOverlay(false);

    if (Array.isArray(healthData.models)) {
      this.trainedModels = new Set(healthData.models);
      this._refreshPolicyAvailability();
    }

    this._openWebSocket();
    this.isConnecting = false;
  }

  _refreshPolicyAvailability() {
    const buttons = this.els.policyGroup.querySelectorAll(".ctrl-pill");
    for (const btn of buttons) {
      const modeId = btn.dataset.mode;
      const spec = POLICY_MODES.find((m) => m.id === modeId);
      const disabled = Boolean(spec?.trained && !this.trainedModels.has(modeId));
      btn.disabled = disabled;
      btn.title = disabled
        ? `Checkpoint for '${modeId}' has not been exported yet`
        : spec?.hotkey
        ? `Hotkey [${spec.hotkey}]`
        : "";
    }
  }

  _openWebSocket() {
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // ignore
      }
    }

    this._setConnectionUi("waking", "HANDSHAKING");
    const ws = new WebSocket(WS_URL);
    this.ws = ws;

    ws.onopen = () => {
      this._setConnectionUi("online", "UPLINK LIVE");
    };

    ws.onmessage = (event) => {
      let frame;
      try {
        frame = JSON.parse(event.data);
      } catch {
        return;
      }

      if (this.lastCommandSentAt !== null) {
        const rtt = performance.now() - this.lastCommandSentAt;
        this.renderer.setConfig({ latencyMs: rtt });
        this.lastCommandSentAt = null;
      }

      this.lastFrame = frame;
      this.renderer.pushFrame(frame);
      this.hud.update(frame);
      this._syncControlsFromFrame(frame);
      this._syncAudio(frame);
    };

    ws.onclose = () => {
      this.audio.silenceThrusters();
      this._setConnectionUi("offline", "RECONNECTING");
      setTimeout(() => this.connectWithColdStartCheck(), 1500);
    };

    ws.onerror = () => {
      // onclose handles reconnect cleanly
    };
  }

  _syncControlsFromFrame(frame) {
    if (Array.isArray(frame.available_modes)) {
      for (const m of frame.available_modes) {
        if (m !== "random" && m !== "manual") this.trainedModels.add(m);
      }
      this._refreshPolicyAvailability();
    }

    this.els.modeTag.textContent = `MODE: ${(frame.mode || "shaped").toUpperCase()}`;
    this.els.manualBanner.classList.toggle("hidden", frame.mode !== "manual");

    for (const btn of this.els.policyGroup.querySelectorAll(".ctrl-pill")) {
      btn.classList.toggle("active", btn.dataset.mode === frame.mode);
    }

    for (const btn of this.els.gravityGroup.querySelectorAll(".gravity-btn")) {
      const val = Number(btn.dataset.gravity);
      btn.classList.toggle("active", Math.abs((frame.gravity ?? -10.0) - val) < 0.15);
    }

    this.els.btnWind.classList.toggle("active", Boolean(frame.wind_enabled));
    this.els.btnSlowMo.classList.toggle("active", Boolean(frame.slow_mo));
    this.els.btnPause.classList.toggle("active", Boolean(frame.paused));
    this.els.btnPause.textContent = frame.paused ? "RESUME" : "PAUSE";
  }

  _syncAudio(frame) {
    const activeFlight = !frame.paused && frame.status === "IN FLIGHT";
    this.audio.updateThrusters(frame.action ?? 0, activeFlight);

    const outcomeKey = `${frame.episode}:${frame.status}`;
    if (frame.status !== "IN FLIGHT" && outcomeKey !== this.lastOutcomeKey) {
      this.lastOutcomeKey = outcomeKey;
      if (frame.status === "TOUCHDOWN") {
        this.audio.playTouchdown();
      } else if (frame.status === "CRASHED") {
        this.audio.playCrash();
      }
    }
  }
}

window.addEventListener("DOMContentLoaded", () => {
  new MissionControlWeb();
});
