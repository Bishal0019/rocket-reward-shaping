/**
 * LunarRenderer — High-fidelity 60 FPS HTML5 Canvas flight viewport
 * interpolating 50 Hz Box2D LunarLander-v3 WebSocket telemetry frames.
 */

const DEFAULT_WORLD_W = 20.0;
const DEFAULT_WORLD_H = 400.0 / 30.0; // 13.3333 m
const SAFE_TOUCHDOWN_VY = -0.5;

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const lerp = (a, b, t) => a + (b - a) * t;

function lerpAngle(a, b, t) {
  let diff = (b - a) % (Math.PI * 2);
  if (diff > Math.PI) diff -= Math.PI * 2;
  if (diff < -Math.PI) diff += Math.PI * 2;
  return a + diff * t;
}

function makeRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

export class LunarRenderer {
  constructor(canvas, config = {}) {
    if (!canvas) {
      throw new Error("LunarRenderer requires a valid <canvas> element.");
    }
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");

    this.worldW = DEFAULT_WORLD_W;
    this.worldH = DEFAULT_WORLD_H;
    this.cssW = 900;
    this.cssH = 600;
    this.dpr = 1;
    this.scale = 45;
    this.offsetX = 0;
    this.offsetY = 0;

    this.config = {
      gravity: -10.0,
      wind_enabled: false,
      slow_mo: false,
      latencyMs: null,
      showTrajectory: true,
      showHud: true,
      mode: "shaped",
      ...config,
    };

    // Terrain & helipad state
    this.terrain = {
      ridge: this._defaultRidge(),
      helipad_x1: 8.0,
      helipad_x2: 12.0,
      helipad_y: DEFAULT_WORLD_H / 4,
    };
    this._rebuildCraterCache();

    // Interpolation state
    this.prevFrame = null;
    this.currFrame = null;
    this.frameTime = 0;
    this.expectedFrameMs = 20;

    // FX state
    this.particles = [];
    this.windStreaks = [];
    this.flashFx = null;
    this.touchdownPulse = null;
    this.shakeAmp = 0;
    this.lastOutcomeEpisode = -1;

    // Precomputed static celestial assets
    this._buildSkyAssets();
    this._buildWindStreaks();

    // Animation loop handle & resize observer
    this._rafId = null;
    this._lastRafTime = performance.now();
    this._resizeObserver = null;
    this._handleResize();

    if (typeof ResizeObserver !== "undefined") {
      this._resizeObserver = new ResizeObserver(() => this._handleResize());
      this._resizeObserver.observe(this.canvas.parentElement || this.canvas);
    } else if (typeof window !== "undefined") {
      this._onWinResize = () => this._handleResize();
      window.addEventListener("resize", this._onWinResize);
    }
  }

  _defaultRidge() {
    const pts = [];
    const h = DEFAULT_WORLD_H / 4;
    for (let i = 0; i <= 10; i++) {
      const x = (DEFAULT_WORLD_W / 10) * i;
      const y = i >= 4 && i <= 6 ? h : h + Math.sin(i * 1.3) * 0.45 + 0.3;
      pts.push([x, y]);
    }
    return pts;
  }

  _buildSkyAssets() {
    const rng = makeRng(4207);
    this.stars = Array.from({ length: 145 }, () => ({
      nx: rng(),
      ny: rng() * 0.72,
      r: rng() < 0.14 ? 1.55 : rng() < 0.45 ? 1.05 : 0.68,
      baseAlpha: 0.25 + rng() * 0.72,
      twinkleSpeed: 0.6 + rng() * 2.2,
      twinklePhase: rng() * Math.PI * 2,
      tint: rng() < 0.18 ? "#bae6fd" : rng() < 0.3 ? "#fde68a" : "#e2e8f0",
    }));

    // Two distant lunar parallax ridge silhouettes (normalized 0..1 coords)
    this.farRidge = [];
    this.midRidge = [];
    for (let i = 0; i <= 24; i++) {
      const t = i / 24;
      const fy =
        0.54 +
        Math.sin(t * 7.2 + 0.5) * 0.055 +
        Math.cos(t * 17.5) * 0.02 +
        (rng() - 0.5) * 0.015;
      const my =
        0.63 +
        Math.sin(t * 5.8 + 2.1) * 0.045 +
        Math.cos(t * 13.0 + 1.0) * 0.022 +
        (rng() - 0.5) * 0.012;
      this.farRidge.push([t, fy]);
      this.midRidge.push([t, my]);
    }
  }

  _buildWindStreaks() {
    const rng = makeRng(9101);
    this.windStreaks = Array.from({ length: 28 }, () => ({
      wx: rng() * this.worldW,
      wy: 2.0 + rng() * (this.worldH - 2.5),
      len: 0.45 + rng() * 1.1,
      speed: 2.4 + rng() * 3.8,
      alpha: 0.08 + rng() * 0.18,
    }));
  }

  _rebuildCraterCache() {
    const rng = makeRng(1337);
    this.strataLines = Array.from({ length: 26 }, () => ({
      wx: rng() * this.worldW,
      depth: 0.35 + rng() * 2.8,
      len: 0.8 + rng() * 2.4,
      tilt: (rng() - 0.5) * 0.25,
      alpha: 0.05 + rng() * 0.08,
    }));
    this.craters = Array.from({ length: 16 }, () => ({
      wx: rng() * this.worldW,
      depth: 0.25 + rng() * 2.2,
      rx: 0.22 + rng() * 0.55,
      ry: 0.08 + rng() * 0.18,
      alpha: 0.09 + rng() * 0.12,
    }));
  }

  _handleResize() {
    const rect = (this.canvas.parentElement || this.canvas).getBoundingClientRect();
    const w = Math.max(320, rect.width || this.canvas.clientWidth || 900);
    const h = Math.max(220, rect.height || this.canvas.clientHeight || 600);
    const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2.5) : 1;

    this.cssW = w;
    this.cssH = h;
    this.dpr = dpr;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);

    // Uniform scale preserving Box2D 20 : 13.333 aspect ratio cleanly
    this.scale = Math.min(w / this.worldW, h / this.worldH);
    this.offsetX = (w - this.worldW * this.scale) * 0.5;
    this.offsetY = (h - this.worldH * this.scale) * 0.5;
  }

  w2s(wx, wy) {
    return [
      this.offsetX + wx * this.scale,
      this.offsetY + (this.worldH - wy) * this.scale,
    ];
  }

  terrainYAt(wx) {
    const ridge = this.terrain.ridge;
    if (!ridge || ridge.length === 0) return this.terrain.helipad_y;
    if (wx <= ridge[0][0]) return ridge[0][1];
    if (wx >= ridge[ridge.length - 1][0]) return ridge[ridge.length - 1][1];
    for (let i = 0; i < ridge.length - 1; i++) {
      const [x1, y1] = ridge[i];
      const [x2, y2] = ridge[i + 1];
      if (wx >= x1 && wx <= x2) {
        const span = x2 - x1 || 1e-6;
        return y1 + ((wx - x1) / span) * (y2 - y1);
      }
    }
    return this.terrain.helipad_y;
  }

  setTerrain(terrain) {
    if (!terrain) return;
    if (Array.isArray(terrain)) {
      this.terrain.ridge = terrain;
      this._rebuildCraterCache();
      return;
    }

    const ridge = Array.isArray(terrain.ridge) ? terrain.ridge : this.terrain.ridge;
    const pad = terrain.helipad || {};
    const world = terrain.world || {};

    this.worldW = world.w ?? terrain.world_w ?? this.worldW;
    this.worldH = world.h ?? terrain.world_h ?? this.worldH;

    this.terrain = {
      ridge,
      helipad_x1: terrain.helipad_x1 ?? pad.x1 ?? this.terrain.helipad_x1,
      helipad_x2: terrain.helipad_x2 ?? pad.x2 ?? this.terrain.helipad_x2,
      helipad_y: terrain.helipad_y ?? pad.y ?? this.terrain.helipad_y,
    };
    this._handleResize();
    this._rebuildCraterCache();
  }

  setConfig(cfg = {}) {
    Object.assign(this.config, cfg);
  }

  pushFrame(frame) {
    if (!frame) return;
    const now = performance.now();

    if (frame.terrain) {
      const newRidge = Array.isArray(frame.terrain) ? frame.terrain : frame.terrain.ridge;
      const oldFirst = this.terrain.ridge?.[1]?.[1];
      const newFirst = newRidge?.[1]?.[1];
      if (!this.currFrame || frame.episode !== this.currFrame.episode || oldFirst !== newFirst) {
        this.setTerrain({
          ...(Array.isArray(frame.terrain) ? { ridge: frame.terrain } : frame.terrain),
          helipad: frame.helipad,
          world: frame.world,
        });
      }
    }

    if (typeof frame.gravity === "number") this.config.gravity = frame.gravity;
    if (typeof frame.wind_enabled === "boolean") this.config.wind_enabled = frame.wind_enabled;
    if (typeof frame.slow_mo === "boolean") this.config.slow_mo = frame.slow_mo;
    if (typeof frame.mode === "string") this.config.mode = frame.mode;

    const isReset =
      !this.currFrame ||
      frame.episode !== this.currFrame.episode ||
      (typeof frame.step === "number" &&
        typeof this.currFrame.step === "number" &&
        frame.step < this.currFrame.step);

    if (isReset) {
      this.prevFrame = frame;
      this.currFrame = frame;
      this.particles.length = 0;
      this.flashFx = null;
      this.touchdownPulse = null;
      this.shakeAmp = 0;
      this.lastOutcomeEpisode = -1;
    } else {
      const dtMs = now - this.frameTime;
      if (dtMs > 5 && dtMs < 120) {
        this.expectedFrameMs = lerp(this.expectedFrameMs, dtMs, 0.2);
      }
      this.prevFrame = this.currFrame;
      this.currFrame = frame;
    }

    this.frameTime = now;

    // Trigger one-shot outcome FX
    if (
      frame.status &&
      frame.status !== "IN FLIGHT" &&
      this.lastOutcomeEpisode !== frame.episode
    ) {
      this.lastOutcomeEpisode = frame.episode;
      if (frame.status === "CRASHED") {
        this._spawnCrashFx(frame.x, frame.y);
      } else if (frame.status === "TOUCHDOWN") {
        this._spawnTouchdownFx(frame.x, frame.y);
      }
    }
  }

  start() {
    if (this._rafId !== null) return this;
    this._lastRafTime = performance.now();
    const loop = (now) => {
      const dt = clamp((now - this._lastRafTime) / 1000, 0.001, 0.05);
      this._lastRafTime = now;
      this._update(dt, now);
      this._render(now);
      this._rafId = requestAnimationFrame(loop);
    };
    this._rafId = requestAnimationFrame(loop);
    return this;
  }

  stop() {
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }

  destroy() {
    this.stop();
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }
    if (this._onWinResize && typeof window !== "undefined") {
      window.removeEventListener("resize", this._onWinResize);
    }
  }

  _getInterpolatedState(now) {
    if (!this.currFrame) return null;
    const prev = this.prevFrame || this.currFrame;
    const curr = this.currFrame;
    const targetMs = curr.slow_mo ? Math.max(36, this.expectedFrameMs) : Math.max(16, this.expectedFrameMs);
    const alpha = curr.paused ? 1.0 : clamp((now - this.frameTime) / targetMs, 0, 1);

    const legs = (curr.legs || []).map((cLeg, idx) => {
      const pLeg = prev.legs?.[idx];
      if (!pLeg || !pLeg.vertices || pLeg.vertices.length !== cLeg.vertices.length) {
        return cLeg;
      }
      return {
        contact: cLeg.contact,
        vertices: cLeg.vertices.map((cv, vIdx) => [
          lerp(pLeg.vertices[vIdx][0], cv[0], alpha),
          lerp(pLeg.vertices[vIdx][1], cv[1], alpha),
        ]),
      };
    });

    const obs = curr.obs || [0, 1, 0, 0, 0, 0, 0, 0];
    const pObs = prev.obs || obs;

    return {
      ...curr,
      x: lerp(prev.x, curr.x, alpha),
      y: lerp(prev.y, curr.y, alpha),
      vx: lerp(prev.vx, curr.vx, alpha),
      vy: lerp(prev.vy, curr.vy, alpha),
      angle: lerpAngle(prev.angle, curr.angle, alpha),
      ang_vel: lerp(prev.ang_vel, curr.ang_vel, alpha),
      obs: obs.map((v, i) => lerp(pObs[i] ?? v, v, alpha)),
      legs,
    };
  }

  _spawnExhaustParticles(state, dt) {
    if (state.paused || state.status !== "IN FLIGHT") return;
    const { x, y, vx, vy, angle, action, obs } = state;
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);

    const localToWorld = (lx, ly) => [
      x + lx * cosA - ly * sinA,
      y + lx * sinA + ly * cosA,
    ];

    if (action === 2) {
      // Main thruster plasma embers + warm smoke
      const [nozzleX, nozzleY] = localToWorld(0, -0.45);
      const dirX = Math.sin(angle);
      const dirY = -Math.cos(angle);
      const count = Math.max(1, Math.round(dt * 260));
      for (let i = 0; i < count; i++) {
        const spread = (Math.random() - 0.5) * 0.42;
        const speed = 3.8 + Math.random() * 3.4;
        const isSmoke = Math.random() < 0.28;
        this.particles.push({
          kind: isSmoke ? "smoke" : "ember",
          wx: nozzleX + (Math.random() - 0.5) * 0.08,
          wy: nozzleY + (Math.random() - 0.5) * 0.08,
          vx: vx * 0.35 + (dirX + spread) * speed,
          vy: vy * 0.35 + (dirY + Math.abs(spread) * 0.25) * speed,
          size: isSmoke ? 3.5 + Math.random() * 4.5 : 1.6 + Math.random() * 2.6,
          life: isSmoke ? 0.34 + Math.random() * 0.24 : 0.14 + Math.random() * 0.18,
          maxLife: isSmoke ? 0.55 : 0.32,
          color: isSmoke
            ? [148, 163, 184]
            : Math.random() < 0.45
            ? [255, 224, 130]
            : [251, 146, 60],
          gravityFactor: isSmoke ? -0.1 : 0.15,
        });
      }

      // Ground-effect regolith dust when low (obs[1] < 0.45)
      const normAlt = obs?.[1] ?? 1.0;
      if (normAlt < 0.45) {
        const gy = this.terrainYAt(x);
        const intensity = clamp((0.45 - normAlt) / 0.45, 0.1, 1.0);
        const dustCount = Math.max(1, Math.round(dt * 180 * intensity));
        for (let i = 0; i < dustCount; i++) {
          const side = Math.random() < 0.5 ? -1 : 1;
          const lateralSpeed = side * (1.8 + Math.random() * 3.8 * intensity);
          this.particles.push({
            kind: "regolith",
            wx: x + (Math.random() - 0.5) * 0.45,
            wy: gy + 0.03 + Math.random() * 0.06,
            vx: lateralSpeed,
            vy: 0.25 + Math.random() * 0.9 * intensity,
            size: 1.8 + Math.random() * 3.4,
            life: 0.32 + Math.random() * 0.35,
            maxLife: 0.67,
            color: Math.random() < 0.35 ? [196, 168, 138] : [148, 156, 170],
            gravityFactor: 0.35,
            drag: 2.2,
          });
        }
      }
    } else if (action === 1 || action === 3) {
      // Cold-gas RCS vapor puffs
      const side = action === 1 ? -1 : 1;
      const [podX, podY] = localToWorld(side * 0.44, 0.26);
      const dirX = side * cosA;
      const dirY = side * sinA;
      const count = Math.max(1, Math.round(dt * 120));
      for (let i = 0; i < count; i++) {
        const speed = 2.0 + Math.random() * 1.8;
        this.particles.push({
          kind: "rcs",
          wx: podX,
          wy: podY,
          vx: vx * 0.3 + dirX * speed + (Math.random() - 0.5) * 0.5,
          vy: vy * 0.3 + dirY * speed + (Math.random() - 0.5) * 0.5,
          size: 1.8 + Math.random() * 2.4,
          life: 0.12 + Math.random() * 0.14,
          maxLife: 0.26,
          color: [186, 230, 253],
          gravityFactor: 0,
        });
      }
    }
  }

  _spawnCrashFx(wx, wy) {
    this.shakeAmp = 12.0;
    this.flashFx = { wx, wy, life: 0.42, maxLife: 0.42 };
    for (let i = 0; i < 65; i++) {
      const a = Math.random() * Math.PI * 2;
      const spd = 1.2 + Math.random() * 6.5;
      const isDebris = i < 24;
      this.particles.push({
        kind: isDebris ? "debris" : "ember",
        wx,
        wy,
        vx: Math.cos(a) * spd,
        vy: Math.abs(Math.sin(a)) * spd * 0.85 + 0.6,
        size: isDebris ? 2.2 + Math.random() * 3.0 : 2.5 + Math.random() * 4.0,
        life: 0.5 + Math.random() * 0.65,
        maxLife: 1.15,
        color: isDebris
          ? [203, 213, 225]
          : Math.random() < 0.4
          ? [254, 240, 138]
          : [248, 113, 113],
        gravityFactor: isDebris ? 0.9 : 0.35,
      });
    }
  }

  _spawnTouchdownFx(wx, wy) {
    this.touchdownPulse = { wx, wy, life: 1.2, maxLife: 1.2 };
    for (let i = 0; i < 26; i++) {
      const a = Math.random() * Math.PI;
      const spd = 0.8 + Math.random() * 2.8;
      this.particles.push({
        kind: "ember",
        wx,
        wy: this.terrain.helipad_y + 0.08,
        vx: Math.cos(a) * spd,
        vy: Math.sin(a) * spd,
        size: 1.8 + Math.random() * 2.4,
        life: 0.45 + Math.random() * 0.45,
        maxLife: 0.9,
        color: Math.random() < 0.6 ? [52, 211, 153] : [56, 189, 248],
        gravityFactor: 0.25,
      });
    }
  }

  _update(dt, now) {
    const state = this._getInterpolatedState(now);
    if (state) {
      this._spawnExhaustParticles(state, dt);
    }

    const g = this.config.gravity ?? -10.0;
    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      p.life -= dt;
      if (p.life <= 0) {
        this.particles.splice(i, 1);
        continue;
      }
      if (p.drag) {
        const damp = Math.exp(-p.drag * dt);
        p.vx *= damp;
      }
      p.vy += g * 0.25 * (p.gravityFactor || 0) * dt;
      p.wx += p.vx * dt;
      p.wy += p.vy * dt;
      const gy = this.terrainYAt(p.wx);
      if (p.wy < gy + 0.02 && p.vy < 0) {
        p.wy = gy + 0.02;
        p.vy *= -0.25;
        p.vx *= 0.72;
      }
    }

    if (this.particles.length > 350) {
      this.particles.splice(0, this.particles.length - 350);
    }

    if (this.flashFx) {
      this.flashFx.life -= dt;
      if (this.flashFx.life <= 0) this.flashFx = null;
    }
    if (this.touchdownPulse) {
      this.touchdownPulse.life -= dt;
      if (this.touchdownPulse.life <= 0) this.touchdownPulse = null;
    }
    if (this.shakeAmp > 0.05) {
      this.shakeAmp *= Math.exp(-6.5 * dt);
    } else {
      this.shakeAmp = 0;
    }

    if (this.config.wind_enabled && !(state && state.paused)) {
      for (const s of this.windStreaks) {
        s.wx += s.speed * dt;
        if (s.wx > this.worldW + 1.5) {
          s.wx = -1.5;
          s.wy = 2.0 + Math.random() * (this.worldH - 2.5);
        }
      }
    }
  }

  _render(now) {
    const ctx = this.ctx;
    const state = this._getInterpolatedState(now);
    ctx.save();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    // Damped camera shake on impact
    if (this.shakeAmp > 0) {
      const sx = (Math.random() - 0.5) * 2 * this.shakeAmp;
      const sy = (Math.random() - 0.5) * 2 * this.shakeAmp;
      ctx.translate(sx, sy);
    }

    const rocketNormX = state ? clamp(state.x / this.worldW - 0.5, -0.5, 0.5) : 0;

    // Layer 1: Deep Space & Layered Lunar Parallax
    this._drawSpaceAndParallax(ctx, now, rocketNormX);

    // Layer 5 (background wind streaks behind terrain/HUD)
    if (this.config.wind_enabled) {
      this._drawWindStreaks(ctx);
    }

    // Layer 2: Shaded Cratered Lunar Surface & Landing Pad
    this._drawLunarSurfaceAndPad(ctx, now, state);

    // Layer 3: Dynamic Real-Time Plume Ground Lighting
    if (state && state.action === 2 && state.status === "IN FLIGHT") {
      this._drawPlumeGroundGlow(ctx, state);
    }

    // Trajectory prediction & velocity vector (under rocket so rocket stays crisp)
    if (state && this.config.showTrajectory && state.status === "IN FLIGHT") {
      this._drawBallisticTrajectory(ctx, state);
      this._drawVelocityVector(ctx, state);
    }

    // Particles (regolith dust, embers, smoke, RCS vapor)
    this._drawParticles(ctx);

    // Layer 4: Detailed Simulated Rocket Lander & FX
    if (state) {
      this._drawRocketLander(ctx, now, state);
    }
    this._drawImpactAndTouchdownFx(ctx);

    // Layer 5: In-Viewport Flight Director HUD Overlay
    if (this.config.showHud) {
      this._drawHudOverlay(ctx, now, state);
    }

    ctx.restore();
  }

  _drawSpaceAndParallax(ctx, now, rocketNormX) {
    const w = this.cssW;
    const h = this.cssH;

    // Vertical space-to-horizon gradient
    const sky = ctx.createLinearGradient(0, 0, 0, h);
    sky.addColorStop(0.0, "#02050d");
    sky.addColorStop(0.55, "#081020");
    sky.addColorStop(0.88, "#101b32");
    sky.addColorStop(1.0, "#15223c");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, w, h);

    // Multi-brightness starfield with gentle twinkle
    const tSec = now * 0.001;
    for (const s of this.stars) {
      const twinkle = 0.78 + 0.22 * Math.sin(tSec * s.twinkleSpeed + s.twinklePhase);
      ctx.globalAlpha = s.baseAlpha * twinkle;
      ctx.fillStyle = s.tint;
      ctx.beginPath();
      ctx.arc(s.nx * w, s.ny * h, s.r, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    // Subtle shaded crescent Earth high in upper-left sky
    const px = w * 0.14 - rocketNormX * 8;
    const py = h * 0.17;
    const pr = Math.min(w, h) * 0.052;

    const halo = ctx.createRadialGradient(px, py, pr * 0.8, px, py, pr * 1.9);
    halo.addColorStop(0, "rgba(56, 189, 248, 0.18)");
    halo.addColorStop(1, "rgba(56, 189, 248, 0)");
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(px, py, pr * 1.9, 0, Math.PI * 2);
    ctx.fill();

    ctx.save();
    ctx.beginPath();
    ctx.arc(px, py, pr, 0, Math.PI * 2);
    ctx.clip();

    const planetGrad = ctx.createLinearGradient(px - pr, py - pr, px + pr, py + pr);
    planetGrad.addColorStop(0, "#7dd3fc");
    planetGrad.addColorStop(0.45, "#1d4ed8");
    planetGrad.addColorStop(1, "#0b1730");
    ctx.fillStyle = planetGrad;
    ctx.fillRect(px - pr, py - pr, pr * 2, pr * 2);

    // Subtle atmospheric cloud swirls
    ctx.fillStyle = "rgba(224, 242, 254, 0.22)";
    ctx.beginPath();
    ctx.ellipse(px - pr * 0.25, py - pr * 0.2, pr * 0.55, pr * 0.14, -0.3, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.ellipse(px - pr * 0.1, py + pr * 0.25, pr * 0.45, pr * 0.1, -0.2, 0, Math.PI * 2);
    ctx.fill();

    // Dark night-side terminator mask creating crescent
    ctx.fillStyle = "rgba(3, 7, 17, 0.92)";
    ctx.beginPath();
    ctx.arc(px + pr * 0.46, py + pr * 0.18, pr * 0.98, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Distant lunar parallax mountain silhouettes
    const drawRidge = (pts, parallaxShift, fillStyle, strokeStyle) => {
      ctx.save();
      ctx.beginPath();
      pts.forEach(([nx, ny], idx) => {
        const sx = nx * w - rocketNormX * parallaxShift;
        const sy = ny * h;
        if (idx === 0) ctx.moveTo(-40, sy);
        ctx.lineTo(sx, sy);
      });
      ctx.lineTo(w + 40, h);
      ctx.lineTo(-40, h);
      ctx.closePath();
      ctx.fillStyle = fillStyle;
      ctx.fill();
      if (strokeStyle) {
        ctx.strokeStyle = strokeStyle;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      ctx.restore();
    };

    drawRidge(this.farRidge, 12, "rgba(12, 20, 36, 0.72)", "rgba(71, 85, 105, 0.2)");
    drawRidge(this.midRidge, 24, "rgba(16, 26, 46, 0.84)", "rgba(100, 116, 139, 0.22)");
  }

  _drawLunarSurfaceAndPad(ctx, now, state) {
    const ridge = this.terrain.ridge;
    if (!ridge || ridge.length < 2) return;

    const screenPts = ridge.map(([wx, wy]) => this.w2s(wx, wy));

    // Clip subsurface basalt fill, striations, and craters
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(0, screenPts[0][1]);
    for (const [sx, sy] of screenPts) {
      ctx.lineTo(sx, sy);
    }
    ctx.lineTo(this.cssW, screenPts[screenPts.length - 1][1]);
    ctx.lineTo(this.cssW, this.cssH);
    ctx.lineTo(0, this.cssH);
    ctx.closePath();

    const regolithGrad = ctx.createLinearGradient(0, this.offsetY + this.worldH * 0.45 * this.scale, 0, this.cssH);
    regolithGrad.addColorStop(0.0, "#2c384e");
    regolithGrad.addColorStop(0.28, "#1c2536");
    regolithGrad.addColorStop(0.75, "#111826");
    regolithGrad.addColorStop(1.0, "#090d16");
    ctx.fillStyle = regolithGrad;
    ctx.fill();

    ctx.clip();

    // Subtle subsurface rocky striations
    ctx.lineWidth = 1.2;
    for (const st of this.strataLines) {
      const gy = this.terrainYAt(st.wx);
      const [sx1, sy1] = this.w2s(st.wx, gy - st.depth);
      const [sx2, sy2] = this.w2s(st.wx + st.len, gy - st.depth + st.tilt);
      ctx.strokeStyle = `rgba(148, 163, 184, ${st.alpha})`;
      ctx.beginPath();
      ctx.moveTo(sx1, sy1);
      ctx.lineTo(sx2, sy2);
      ctx.stroke();
    }

    // Subsurface crater arcs
    for (const cr of this.craters) {
      const gy = this.terrainYAt(cr.wx);
      const [cx, cy] = this.w2s(cr.wx, gy - cr.depth);
      ctx.fillStyle = `rgba(8, 12, 22, ${cr.alpha})`;
      ctx.beginPath();
      ctx.ellipse(cx, cy, cr.rx * this.scale, cr.ry * this.scale, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = `rgba(148, 163, 184, ${cr.alpha * 0.65})`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.ellipse(cx, cy + 1, cr.rx * this.scale, cr.ry * this.scale, 0, 0.15, Math.PI - 0.15);
      ctx.stroke();
    }
    ctx.restore();

    // Rim-lit top lunar ridge line
    ctx.save();
    ctx.strokeStyle = "#7d95b8";
    ctx.lineWidth = 2;
    ctx.shadowColor = "rgba(148, 163, 184, 0.35)";
    ctx.shadowBlur = 6;
    ctx.beginPath();
    screenPts.forEach(([sx, sy], idx) => {
      if (idx === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
    ctx.stroke();
    ctx.restore();

    // Landing Pad + Vertical Approach Corridor
    const [px1, py] = this.w2s(this.terrain.helipad_x1, this.terrain.helipad_y);
    const [px2] = this.w2s(this.terrain.helipad_x2, this.terrain.helipad_y);
    const padCx = (px1 + px2) * 0.5;
    const padW = px2 - px1;
    const isTouchdown = state?.status === "TOUCHDOWN";
    const accent = isTouchdown ? "#34d399" : "#38bdf8";

    // Faint vertical approach corridor
    const corrGrad = ctx.createLinearGradient(0, this.offsetY, 0, py);
    corrGrad.addColorStop(0, "rgba(56, 189, 248, 0.0)");
    corrGrad.addColorStop(1, isTouchdown ? "rgba(52, 211, 153, 0.10)" : "rgba(56, 189, 248, 0.07)");
    ctx.fillStyle = corrGrad;
    ctx.fillRect(px1, this.offsetY, padW, py - this.offsetY);

    ctx.save();
    ctx.strokeStyle = isTouchdown ? "rgba(52, 211, 153, 0.25)" : "rgba(56, 189, 248, 0.16)";
    ctx.setLineDash([6, 8]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padCx, this.offsetY + 24);
    ctx.lineTo(padCx, py - 4);
    ctx.stroke();
    ctx.restore();

    // Metallic landing pad platform & truss
    const deckH = 7;
    const deckGrad = ctx.createLinearGradient(px1, py - 2, px1, py + deckH);
    deckGrad.addColorStop(0, "#94a3b8");
    deckGrad.addColorStop(0.45, "#475569");
    deckGrad.addColorStop(1, "#1e293b");
    ctx.fillStyle = deckGrad;
    ctx.fillRect(px1 - 4, py - 2, padW + 8, deckH);
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px1 - 4, py - 2);
    ctx.lineTo(px2 + 4, py - 2);
    ctx.stroke();

    // Glowing animated chevron guide lights pointing inward
    const phase = (now * 0.004) % 1;
    for (let i = 0; i < 4; i++) {
      const t = (i / 4 + phase) % 1;
      const alpha = Math.sin(t * Math.PI);
      const offset = (padW * 0.42) * (1 - t);
      ctx.strokeStyle = isTouchdown
        ? `rgba(52, 211, 153, ${0.4 + 0.55 * alpha})`
        : `rgba(56, 189, 248, ${0.25 + 0.65 * alpha})`;
      ctx.lineWidth = 1.6;
      // Left chevron
      ctx.beginPath();
      ctx.moveTo(padCx - offset - 4, py - 0.5);
      ctx.lineTo(padCx - offset + 1, py + 2);
      ctx.lineTo(padCx - offset - 4, py + 4.5);
      ctx.stroke();
      // Right chevron
      ctx.beginPath();
      ctx.moveTo(padCx + offset + 4, py - 0.5);
      ctx.lineTo(padCx + offset - 1, py + 2);
      ctx.lineTo(padCx + offset + 4, py + 4.5);
      ctx.stroke();
    }

    // Centerline & edge beacon poles with pulsing lights
    const strobeOn = Math.floor(now / 360) % 2 === 0;
    for (const bx of [px1, px2]) {
      ctx.strokeStyle = "#94a3b8";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(bx, py - 2);
      ctx.lineTo(bx, py - 28);
      ctx.stroke();

      const bulbColor = isTouchdown ? "#34d399" : strobeOn ? "#fbbf24" : "#78350f";
      ctx.save();
      ctx.fillStyle = bulbColor;
      if (strobeOn || isTouchdown) {
        ctx.shadowColor = bulbColor;
        ctx.shadowBlur = 12;
      }
      ctx.beginPath();
      ctx.arc(bx, py - 30, 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  _drawPlumeGroundGlow(ctx, state) {
    const gy = this.terrainYAt(state.x);
    const altWorld = Math.max(0, state.y - gy);
    const intensity = clamp(1.0 - altWorld / 6.5, 0.08, 1.0);
    const [gx, sy] = this.w2s(state.x, gy);
    const rx = (1.4 + (1 - intensity) * 1.8) * this.scale;
    const ry = rx * 0.34;

    ctx.save();
    ctx.translate(gx, sy);
    ctx.scale(1, ry / rx);
    const grad = ctx.createRadialGradient(0, 0, 2, 0, 0, rx);
    grad.addColorStop(0, `rgba(255, 196, 100, ${0.55 * intensity})`);
    grad.addColorStop(0.45, `rgba(249, 115, 22, ${0.30 * intensity})`);
    grad.addColorStop(1, "rgba(249, 115, 22, 0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(0, 0, rx, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  _drawParticles(ctx) {
    for (const p of this.particles) {
      const ratio = clamp(p.life / p.maxLife, 0, 1);
      const [sx, sy] = this.w2s(p.wx, p.wy);
      const [r, g, b] = p.color;
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${ratio * (p.kind === "smoke" ? 0.38 : 0.88)})`;
      ctx.beginPath();
      const rad = p.kind === "smoke" ? p.size * (1.4 - ratio * 0.4) : Math.max(0.8, p.size * ratio);
      ctx.arc(sx, sy, rad, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  _drawRocketLander(ctx, now, state) {
    const s = this.scale;
    const [cx, cy] = this.w2s(state.x, state.y);

    // 1. Box2D Articulated Landing Legs with hydraulic struts & contact sensors
    for (const leg of state.legs || []) {
      const verts = leg.vertices;
      if (!verts || verts.length < 3) continue;

      const sVerts = verts.map(([vx, vy]) => this.w2s(vx, vy));
      // Sort vertices by distance from lander center to find hip vs footpad ends
      const withDist = verts.map(([vx, vy], idx) => ({
        s: sVerts[idx],
        d2: (vx - state.x) ** 2 + (vy - state.y) ** 2,
      }));
      withDist.sort((a, b) => a.d2 - b.d2);
      const hip = [
        (withDist[0].s[0] + withDist[1].s[0]) * 0.5,
        (withDist[0].s[1] + withDist[1].s[1]) * 0.5,
      ];
      const foot = [
        (withDist[withDist.length - 1].s[0] + withDist[withDist.length - 2].s[0]) * 0.5,
        (withDist[withDist.length - 1].s[1] + withDist[withDist.length - 2].s[1]) * 0.5,
      ];

      // Outer structural polygon
      ctx.save();
      ctx.beginPath();
      sVerts.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
      ctx.closePath();
      const strutGrad = ctx.createLinearGradient(hip[0], hip[1], foot[0], foot[1]);
      strutGrad.addColorStop(0, "#64748b");
      strutGrad.addColorStop(0.55, "#cbd5e1");
      strutGrad.addColorStop(1, leg.contact ? "#34d399" : "#475569");
      ctx.fillStyle = strutGrad;
      ctx.fill();
      ctx.strokeStyle = leg.contact ? "#6ee7b7" : "#94a3b8";
      ctx.lineWidth = 1.2;
      ctx.stroke();

      // Inner hydraulic shock piston line
      const midX = lerp(hip[0], foot[0], 0.58);
      const midY = lerp(hip[1], foot[1], 0.58);
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(midX, midY);
      ctx.lineTo(foot[0], foot[1]);
      ctx.stroke();

      // Footpad & glowing emerald contact sensor
      if (leg.contact) {
        ctx.shadowColor = "#34d399";
        ctx.shadowBlur = 12;
        ctx.fillStyle = "#34d399";
        ctx.beginPath();
        ctx.arc(foot[0], foot[1], 4.2, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.fillStyle = "#94a3b8";
        ctx.beginPath();
        ctx.arc(foot[0], foot[1], 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // 2. Multi-part Metallic Rocket Lander Body
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-state.angle);

    // Gimbaled engine bell
    const gimbal = clamp(
      -state.ang_vel * 0.1 + (state.action === 1 ? -0.13 : state.action === 3 ? 0.13 : 0),
      -0.22,
      0.22
    );

    ctx.save();
    ctx.translate(0, 0.33 * s);
    ctx.rotate(gimbal);

    // Main thruster plasma flame + Mach diamonds (drawn behind engine bell lip)
    if (state.action === 2 && state.status === "IN FLIGHT") {
      this._drawMainEnginePlume(ctx, now, s);
    }

    // Engine bell geometry
    const bellGrad = ctx.createLinearGradient(-0.26 * s, 0, 0.26 * s, 0);
    bellGrad.addColorStop(0, "#1e293b");
    bellGrad.addColorStop(0.35, "#64748b");
    bellGrad.addColorStop(0.65, "#475569");
    bellGrad.addColorStop(1, "#0f172a");
    ctx.fillStyle = bellGrad;
    ctx.beginPath();
    ctx.moveTo(-0.15 * s, -0.02 * s);
    ctx.lineTo(0.15 * s, -0.02 * s);
    ctx.lineTo(0.26 * s, 0.16 * s);
    ctx.lineTo(-0.26 * s, 0.16 * s);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1;
    ctx.stroke();

    if (state.action === 2 && state.status === "IN FLIGHT") {
      ctx.fillStyle = "rgba(253, 224, 71, 0.9)";
      ctx.beginPath();
      ctx.ellipse(0, 0.16 * s, 0.2 * s, 0.045 * s, 0, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    // Side RCS thruster pods + cold-gas jets
    for (const side of [-1, 1]) {
      ctx.fillStyle = "#334155";
      ctx.strokeStyle = "#94a3b8";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(side * 0.34 * s - (side === 1 ? 0 : 0.11 * s), -0.32 * s, 0.11 * s, 0.14 * s, 2);
      ctx.fill();
      ctx.stroke();
    }

    if ((state.action === 1 || state.action === 3) && state.status === "IN FLIGHT") {
      const side = state.action === 1 ? -1 : 1;
      this._drawRcsJet(ctx, now, s, side);
    }

    // Main fuselage + nosecone with left-to-right cylindrical metallic shading
    const hullGrad = ctx.createLinearGradient(-0.42 * s, 0, 0.42 * s, 0);
    hullGrad.addColorStop(0.0, "#64748b");
    hullGrad.addColorStop(0.25, "#e2e8f0");
    hullGrad.addColorStop(0.55, "#f8fafc");
    hullGrad.addColorStop(0.82, "#94a3b8");
    hullGrad.addColorStop(1.0, "#475569");

    ctx.fillStyle = hullGrad;
    ctx.beginPath();
    ctx.moveTo(0, -0.74 * s);
    ctx.lineTo(0.28 * s, -0.44 * s);
    ctx.lineTo(0.40 * s, 0.24 * s);
    ctx.lineTo(0.29 * s, 0.34 * s);
    ctx.lineTo(-0.29 * s, 0.34 * s);
    ctx.lineTo(-0.40 * s, 0.24 * s);
    ctx.lineTo(-0.28 * s, -0.44 * s);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1.4;
    ctx.stroke();

    // Thermal black heatshield band at aft section
    ctx.fillStyle = "#182132";
    ctx.beginPath();
    ctx.moveTo(-0.37 * s, 0.08 * s);
    ctx.lineTo(0.37 * s, 0.08 * s);
    ctx.lineTo(0.40 * s, 0.24 * s);
    ctx.lineTo(0.29 * s, 0.34 * s);
    ctx.lineTo(-0.29 * s, 0.34 * s);
    ctx.lineTo(-0.40 * s, 0.24 * s);
    ctx.closePath();
    ctx.fill();

    // Panel seam lines & interstage ring
    ctx.strokeStyle = "rgba(51, 65, 85, 0.55)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(-0.28 * s, -0.44 * s);
    ctx.lineTo(0.28 * s, -0.44 * s);
    ctx.moveTo(0, -0.44 * s);
    ctx.lineTo(0, 0.08 * s);
    ctx.stroke();

    // Cockpit / avionics sensor window with specular reflection
    const winY = -0.22 * s;
    const winR = Math.max(3.5, 0.11 * s);
    const winGrad = ctx.createRadialGradient(-winR * 0.3, winY - winR * 0.3, 1, 0, winY, winR);
    winGrad.addColorStop(0, "#e0f2fe");
    winGrad.addColorStop(0.45, "#38bdf8");
    winGrad.addColorStop(1, "#0369a1");
    ctx.fillStyle = winGrad;
    ctx.beginPath();
    ctx.arc(0, winY, winR, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 1.4;
    ctx.stroke();

    ctx.restore();
  }

  _drawMainEnginePlume(ctx, now, s) {
    const flicker = 0.92 + 0.16 * Math.sin(now * 0.055) + (Math.random() - 0.5) * 0.08;
    const plumeLen = 1.25 * s * flicker;

    ctx.save();
    // Outer orange-red plasma plume
    const outerGrad = ctx.createLinearGradient(0, 0.14 * s, 0, 0.14 * s + plumeLen);
    outerGrad.addColorStop(0.0, "rgba(255, 237, 213, 0.95)");
    outerGrad.addColorStop(0.25, "rgba(251, 146, 60, 0.85)");
    outerGrad.addColorStop(0.68, "rgba(239, 68, 68, 0.45)");
    outerGrad.addColorStop(1.0, "rgba(239, 68, 68, 0.0)");
    ctx.fillStyle = outerGrad;
    ctx.beginPath();
    ctx.moveTo(-0.22 * s, 0.15 * s);
    ctx.quadraticCurveTo(-0.28 * s, 0.5 * plumeLen, 0, 0.15 * s + plumeLen);
    ctx.quadraticCurveTo(0.28 * s, 0.5 * plumeLen, 0.22 * s, 0.15 * s);
    ctx.closePath();
    ctx.fill();

    // Bright white-blue core
    const coreLen = plumeLen * 0.62;
    const coreGrad = ctx.createLinearGradient(0, 0.14 * s, 0, 0.14 * s + coreLen);
    coreGrad.addColorStop(0.0, "rgba(255, 255, 255, 0.98)");
    coreGrad.addColorStop(0.5, "rgba(186, 230, 253, 0.88)");
    coreGrad.addColorStop(1.0, "rgba(56, 189, 248, 0.0)");
    ctx.fillStyle = coreGrad;
    ctx.beginPath();
    ctx.moveTo(-0.12 * s, 0.15 * s);
    ctx.quadraticCurveTo(0, 0.15 * s + coreLen * 1.1, 0.12 * s, 0.15 * s);
    ctx.closePath();
    ctx.fill();

    // Animated Mach-diamond shock cones inside core
    for (let i = 0; i < 3; i++) {
      const dy = 0.24 * s + i * (coreLen * 0.24) + Math.sin(now * 0.04 + i) * 1.5;
      const dw = (0.09 - i * 0.018) * s;
      const dh = 0.075 * s;
      ctx.fillStyle = `rgba(255, 255, 255, ${0.85 - i * 0.18})`;
      ctx.beginPath();
      ctx.moveTo(0, dy - dh);
      ctx.lineTo(dw, dy);
      ctx.lineTo(0, dy + dh);
      ctx.lineTo(-dw, dy);
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();
  }

  _drawRcsJet(ctx, now, s, side) {
    const pulse = 0.85 + 0.2 * Math.sin(now * 0.07);
    const ox = side * 0.43 * s;
    const oy = -0.25 * s;
    const jetLen = 0.55 * s * pulse;

    ctx.save();
    const grad = ctx.createLinearGradient(ox, oy, ox + side * jetLen, oy);
    grad.addColorStop(0, "rgba(255, 255, 255, 0.92)");
    grad.addColorStop(0.4, "rgba(186, 230, 253, 0.65)");
    grad.addColorStop(1, "rgba(56, 189, 248, 0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(ox, oy - 0.03 * s);
    ctx.lineTo(ox + side * jetLen, oy - 0.11 * s);
    ctx.lineTo(ox + side * jetLen, oy + 0.11 * s);
    ctx.lineTo(ox, oy + 0.03 * s);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  _drawImpactAndTouchdownFx(ctx) {
    if (this.flashFx) {
      const t = 1 - this.flashFx.life / this.flashFx.maxLife;
      const [fx, fy] = this.w2s(this.flashFx.wx, this.flashFx.wy);
      const r = (0.4 + t * 2.4) * this.scale;
      const grad = ctx.createRadialGradient(fx, fy, 2, fx, fy, r);
      grad.addColorStop(0, `rgba(254, 249, 195, ${(1 - t) * 0.95})`);
      grad.addColorStop(0.45, `rgba(249, 115, 22, ${(1 - t) * 0.65})`);
      grad.addColorStop(1, "rgba(239, 68, 68, 0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(fx, fy, r, 0, Math.PI * 2);
      ctx.fill();
    }

    if (this.touchdownPulse) {
      const t = 1 - this.touchdownPulse.life / this.touchdownPulse.maxLife;
      const padCx = (this.terrain.helipad_x1 + this.terrain.helipad_x2) * 0.5;
      const [px, py] = this.w2s(padCx, this.terrain.helipad_y);
      const r = (0.5 + t * 3.0) * this.scale;
      ctx.save();
      ctx.strokeStyle = `rgba(52, 211, 153, ${(1 - t) * 0.85})`;
      ctx.lineWidth = 2.5 * (1 - t * 0.5);
      ctx.beginPath();
      ctx.ellipse(px, py, r, r * 0.25, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }

  _drawBallisticTrajectory(ctx, state) {
    const g = this.config.gravity ?? -10.0;
    let px = state.x;
    let py = state.y;
    let pvx = state.vx;
    let pvy = state.vy;
    const stepDt = 0.06;

    const pts = [this.w2s(px, py)];
    let impactPt = null;

    for (let i = 0; i < 65; i++) {
      pvy += g * stepDt;
      px += pvx * stepDt;
      py += pvy * stepDt;
      const gy = this.terrainYAt(px);
      if (py <= gy) {
        impactPt = this.w2s(px, gy);
        pts.push(impactPt);
        break;
      }
      pts.push(this.w2s(px, py));
      if (px < 0 || px > this.worldW || py < 0) break;
    }

    if (pts.length < 2) return;
    ctx.save();
    ctx.strokeStyle = "rgba(251, 191, 36, 0.42)";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    pts.forEach(([sx, sy], idx) => (idx === 0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy)));
    ctx.stroke();
    ctx.setLineDash([]);

    if (impactPt) {
      ctx.strokeStyle = "rgba(251, 191, 36, 0.72)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(impactPt[0], impactPt[1], 5, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  _drawVelocityVector(ctx, state) {
    const speed = Math.hypot(state.vx, state.vy);
    if (speed < 0.08) return;

    const [sx, sy] = this.w2s(state.x, state.y);
    const vecScale = this.scale * 0.28;
    const ex = sx + state.vx * vecScale;
    const ey = sy - state.vy * vecScale;

    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
    ctx.fillStyle = "rgba(56, 189, 248, 0.85)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(ex, ey);
    ctx.stroke();

    const ang = Math.atan2(ey - sy, ex - sx);
    const head = 6;
    ctx.beginPath();
    ctx.moveTo(ex, ey);
    ctx.lineTo(ex - head * Math.cos(ang - 0.45), ey - head * Math.sin(ang - 0.45));
    ctx.lineTo(ex - head * Math.cos(ang + 0.45), ey - head * Math.sin(ang + 0.45));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  _drawWindStreaks(ctx) {
    ctx.save();
    ctx.lineWidth = 1;
    for (const s of this.windStreaks) {
      const [sx, sy] = this.w2s(s.wx, s.wy);
      ctx.strokeStyle = `rgba(186, 230, 253, ${s.alpha})`;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(sx + s.len * this.scale, sy);
      ctx.stroke();
    }
    ctx.restore();
  }

  _drawHudOverlay(ctx, now, state) {
    const w = this.cssW;
    const h = this.cssH;

    // 1. Top-left Mission Badge
    const ep = state?.episode ?? 0;
    const metSec = ((state?.step ?? 0) / 50).toFixed(1);
    const grav = (this.config.gravity ?? -10.0).toFixed(2);
    const windStr = this.config.wind_enabled ? "ON" : "OFF";
    const latStr =
      typeof this.config.latencyMs === "number" ? `${Math.round(this.config.latencyMs)}ms` : "--ms";
    const badgeText = `EP #${ep}  |  T+ ${metSec}s  |  G ${grav} m/s²  |  WIND ${windStr}  |  LAT ${latStr}`;

    ctx.save();
    ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
    const padX = 10;
    const bw = ctx.measureText(badgeText).width + padX * 2;
    ctx.fillStyle = "rgba(9, 14, 26, 0.72)";
    ctx.strokeStyle = "rgba(56, 189, 248, 0.30)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(12, 12, bw, 24, 5);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText(badgeText, 12 + padX, 28);

    // 2. Right-edge Simulated Radar Altitude & Vertical Speed Tapes
    if (state) {
      const altNorm = clamp(state.obs?.[1] ?? 0, -0.2, 1.4);
      const tapeTop = 52;
      const tapeH = Math.min(220, h * 0.45);
      const altX = w - 34;

      // Altitude tape
      ctx.fillStyle = "rgba(9, 14, 26, 0.65)";
      ctx.strokeStyle = "rgba(71, 85, 105, 0.5)";
      ctx.beginPath();
      ctx.roundRect(altX - 18, tapeTop, 40, tapeH, 4);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#94a3b8";
      ctx.font = "600 9px ui-monospace, SFMono-Regular, Consolas, monospace";
      ctx.fillText("ALT", altX - 11, tapeTop - 5);

      for (let i = 0; i <= 5; i++) {
        const ty = tapeTop + tapeH - (i / 5) * (tapeH - 16) - 8;
        ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
        ctx.beginPath();
        ctx.moveTo(altX - 14, ty);
        ctx.lineTo(altX - 6, ty);
        ctx.stroke();
      }
      const altRatio = clamp(altNorm / 1.2, 0, 1);
      const altPy = tapeTop + tapeH - 8 - altRatio * (tapeH - 16);
      ctx.fillStyle = altNorm < 0.15 ? "#34d399" : "#38bdf8";
      ctx.beginPath();
      ctx.moveTo(altX - 4, altPy);
      ctx.lineTo(altX + 4, altPy - 4);
      ctx.lineTo(altX + 4, altPy + 4);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = "#e2e8f0";
      ctx.fillText(altNorm.toFixed(2), altX - 15, altPy + 12);

      // Vertical Speed (Vy) tape with safe-touchdown green zone
      const vyX = w - 82;
      ctx.fillStyle = "rgba(9, 14, 26, 0.65)";
      ctx.strokeStyle = "rgba(71, 85, 105, 0.5)";
      ctx.beginPath();
      ctx.roundRect(vyX - 14, tapeTop, 30, tapeH, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#94a3b8";
      ctx.fillText("VY", vyX - 5, tapeTop - 5);

      const vyMin = -4.0;
      const vyMax = 2.0;
      const vyToY = (v) =>
        tapeTop + tapeH - 8 - clamp((v - vyMin) / (vyMax - vyMin), 0, 1) * (tapeH - 16);

      // Safe touchdown zone [SAFE_TOUCHDOWN_VY, 0.2]
      const zTop = vyToY(0.2);
      const zBot = vyToY(SAFE_TOUCHDOWN_VY);
      ctx.fillStyle = "rgba(52, 211, 153, 0.26)";
      ctx.fillRect(vyX - 12, zTop, 26, Math.max(4, zBot - zTop));

      const vyPy = vyToY(state.vy);
      const vySafe = state.vy >= SAFE_TOUCHDOWN_VY;
      ctx.fillStyle = vySafe ? "#34d399" : state.vy < -1.8 ? "#f87171" : "#fbbf24";
      ctx.fillRect(vyX - 11, vyPy - 2, 24, 4);
    }

    // 3. Center Status Banner
    if (state && (state.paused || state.status !== "IN FLIGHT")) {
      let label = "SIMULATION PAUSED";
      let col = "#fbbf24";
      if (!state.paused) {
        const score = (state.ep_reward ?? 0).toFixed(1);
        if (state.status === "TOUCHDOWN") {
          label = `TOUCHDOWN  |  SCORE ${Number(score) >= 0 ? "+" : ""}${score}`;
          col = "#34d399";
        } else if (state.status === "CRASHED") {
          label = `IMPACT DETECTED  |  SCORE ${Number(score) >= 0 ? "+" : ""}${score}`;
          col = "#f87171";
        } else {
          label = "FLIGHT TIMEOUT";
          col = "#fbbf24";
        }
      }

      ctx.font = "700 18px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
      const tw = ctx.measureText(label).width;
      const bx = (w - tw) * 0.5 - 24;
      const by = 48;
      ctx.fillStyle = "rgba(8, 13, 24, 0.88)";
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.roundRect(bx, by, tw + 48, 42, 8);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = col;
      ctx.fillText(label, bx + 24, by + 27);
    }

    ctx.restore();
  }
}

export default LunarRenderer;
