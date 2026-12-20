/**
 * HUD visualizers for Lunar Lander Mission Control:
 * - Artificial Horizon (Attitude Indicator)
 * - Live Neural Network Policy Visualizer (8 -> 8 -> 4 + confidence bars)
 * - Multi-Track Live Reward Chart (cumulative curve + per-frame shaping/penalty bars)
 * - Scoreboard & Reward-Shaping live breakdown meters
 */

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

const INPUT_LABELS = ["X", "Y", "Vx", "Vy", "θ", "ω", "L", "R"];
const OUTPUT_LABELS = ["COAST", "L-RCS", "MAIN", "R-RCS"];
const OUTPUT_COLORS = ["#94a3b8", "#38bdf8", "#fb923c", "#38bdf8"];

function syncCanvasDpr(canvas) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(120, Math.round(rect.width || canvas.clientWidth || 300));
  const h = Math.max(80, Math.round(rect.height || canvas.clientHeight || 160));
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const targetW = Math.round(w * dpr);
  const targetH = Math.round(h * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

export class HudController {
  constructor(els) {
    this.els = els;
    this.rewardHistory = [];
    this.maxHistory = 240;
  }

  resetHistory() {
    this.rewardHistory.length = 0;
    this.drawRewardChart();
  }

  update(frame) {
    if (!frame) return;

    // 1. Scoreboard
    const landed = frame.landed ?? 0;
    const crashed = frame.crashed ?? 0;
    const finished = landed + crashed;
    const winRate = finished > 0 ? Math.round((100 * landed) / finished) : 0;
    const score = frame.ep_reward ?? 0;
    const fuel = frame.fuel ?? 0;

    if (this.els.statLanded) this.els.statLanded.textContent = String(landed);
    if (this.els.statCrashed) this.els.statCrashed.textContent = String(crashed);
    if (this.els.statSuccess) this.els.statSuccess.textContent = `${winRate}%`;
    if (this.els.statScore) {
      this.els.statScore.textContent = `${score >= 0 ? "+" : ""}${score.toFixed(0)}`;
      this.els.statScore.className = `stat-value ${score >= 0 ? "text-green" : "text-amber"}`;
    }
    if (this.els.statFuel) this.els.statFuel.textContent = fuel.toFixed(2);

    // 2. Attitude & Flight Telemetry readouts
    const obs = frame.obs || [0, 0, 0, 0, 0, 0, 0, 0];
    const [ox, oy, , , angle, , legL, legR] = obs;
    const speed = Math.hypot(frame.vx ?? 0, frame.vy ?? 0);

    if (this.els.telAlt) {
      this.els.telAlt.textContent = `${oy >= 0 ? "+" : ""}${oy.toFixed(3)}`;
      this.els.telAlt.className = `tele-val ${oy < 0.2 ? "text-green" : ""}`;
    }
    if (this.els.telPadX) {
      this.els.telPadX.textContent = `${ox >= 0 ? "+" : ""}${ox.toFixed(3)}`;
      this.els.telPadX.className = `tele-val ${Math.abs(ox) < 0.15 ? "text-green" : "text-amber"}`;
    }
    if (this.els.telVy) {
      const vy = frame.vy ?? 0;
      this.els.telVy.textContent = `${vy >= 0 ? "+" : ""}${vy.toFixed(3)}`;
      this.els.telVy.className = `tele-val ${vy < -1.5 ? "text-red" : vy >= -0.5 ? "text-green" : ""}`;
    }
    if (this.els.telSpeed) {
      this.els.telSpeed.textContent = speed.toFixed(3);
      this.els.telSpeed.className = `tele-val ${speed < 0.5 ? "text-green" : ""}`;
    }
    if (this.els.telLegs) {
      this.els.telLegs.textContent = `L:${Math.round(legL)} R:${Math.round(legR)}`;
      this.els.telLegs.className = `tele-val ${legL && legR ? "text-green" : "text-dim"}`;
    }

    // 3. Artificial Horizon
    if (this.els.horizonCanvas) {
      this.drawHorizon(angle);
    }

    // 4. Neural Network Visualizer
    if (this.els.nnCanvas) {
      this.drawNeuralNet(
        obs,
        frame.hidden_sample || [0, 0, 0, 0, 0, 0, 0, 0],
        frame.probs || [0.25, 0.25, 0.25, 0.25],
        frame.action ?? 0,
        frame.mode || "shaped"
      );
    }

    // 5. Reward Shaping Breakdown
    const parts = frame.reward_parts || { shaping: 0, fuel: 0, time: 0, tilt: 0, terminal: 0 };
    this._updateBreakdownMeters(parts);

    // 6. Multi-Track Reward Chart (push only active flight steps or terminal frame once)
    const last = this.rewardHistory[this.rewardHistory.length - 1];
    const isSameEndFrame =
      last &&
      last.episode === frame.episode &&
      last.step === frame.step &&
      frame.status !== "IN FLIGHT";

    if (!last || frame.episode !== last.episode || frame.step < last.step) {
      if (last && frame.episode !== last.episode) {
        this.rewardHistory.length = 0;
      }
      if (frame.step < (last?.step ?? 0)) {
        this.rewardHistory.length = 0;
      }
    }

    if (!isSameEndFrame) {
      this.rewardHistory.push({
        episode: frame.episode,
        step: frame.step ?? 0,
        epReward: score,
        shaping: parts.shaping ?? 0,
        penalty: (parts.fuel ?? 0) + (parts.time ?? 0) + (parts.tilt ?? 0),
      });
      if (this.rewardHistory.length > this.maxHistory) {
        this.rewardHistory.shift();
      }
    }
    if (this.els.rewardCanvas) {
      this.drawRewardChart();
    }
  }

  _updateBreakdownMeters(parts) {
    const specs = [
      { key: "shaping", elBar: this.els.barShaping, elVal: this.els.valShaping, scale: 3.0, posColor: "#38bdf8", negColor: "#fbbf24" },
      { key: "fuel", elBar: this.els.barFuel, elVal: this.els.valFuel, scale: 0.35, posColor: "#34d399", negColor: "#fb923c" },
      { key: "time", elBar: this.els.barTime, elVal: this.els.valTime, scale: 0.1, posColor: "#34d399", negColor: "#94a3b8" },
      { key: "tilt", elBar: this.els.barTilt, elVal: this.els.valTilt, scale: 0.25, posColor: "#34d399", negColor: "#f87171" },
    ];

    for (const s of specs) {
      const val = parts[s.key] ?? 0;
      if (s.elVal) {
        s.elVal.textContent = `${val >= 0 ? "+" : ""}${val.toFixed(3)}`;
        s.elVal.style.color = val > 0.0001 ? s.posColor : val < -0.0001 ? s.negColor : "#64748b";
      }
      if (s.elBar) {
        const pct = clamp((Math.abs(val) / s.scale) * 50, 0, 50);
        s.elBar.style.width = `${pct}%`;
        s.elBar.style.left = val >= 0 ? "50%" : `${50 - pct}%`;
        s.elBar.style.background = val >= 0 ? s.posColor : s.negColor;
      }
    }
  }

  drawHorizon(angleRad) {
    const { ctx, w, h } = syncCanvasDpr(this.els.horizonCanvas);
    const cx = w * 0.5;
    const cy = h * 0.48;
    const r = Math.min(w, h) * 0.40;
    const deg = (angleRad * 180) / Math.PI;
    const safeRad = (15 * Math.PI) / 180;

    ctx.clearRect(0, 0, w, h);

    // Clipped inner attitude sphere
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, r - 3, 0, Math.PI * 2);
    ctx.clip();

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-angleRad);

    // Sky hemisphere
    ctx.fillStyle = "#0e223d";
    ctx.fillRect(-r * 2, -r * 2, r * 4, r * 2);

    // Ground hemisphere
    ctx.fillStyle = "#261e1b";
    ctx.fillRect(-r * 2, 0, r * 4, r * 2);

    // Horizon line & pitch ladder
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(-r * 1.5, 0);
    ctx.lineTo(r * 1.5, 0);
    ctx.stroke();

    ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
    ctx.lineWidth = 1;
    for (const dy of [-r * 0.32, r * 0.32]) {
      ctx.beginPath();
      ctx.moveTo(-r * 0.28, dy);
      ctx.lineTo(r * 0.28, dy);
      ctx.stroke();
    }
    ctx.restore();
    ctx.restore();

    // Outer gimbal bezel
    ctx.strokeStyle = "#1e2d47";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();

    // Safe-tilt green arc (±15 deg at top)
    ctx.strokeStyle = "rgba(52, 211, 153, 0.85)";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(cx, cy, r - 1, -Math.PI / 2 - safeRad, -Math.PI / 2 + safeRad);
    ctx.stroke();

    // Bank angle tick marks
    for (const aDeg of [-45, -30, -15, 0, 15, 30, 45]) {
      const a = -Math.PI / 2 + (aDeg * Math.PI) / 180;
      const len = aDeg === 0 ? 7 : aDeg % 30 === 0 ? 5 : 3.5;
      ctx.strokeStyle = Math.abs(aDeg) <= 15 ? "#34d399" : "#64748b";
      ctx.lineWidth = aDeg === 0 ? 2 : 1;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(a) * (r - len), cy + Math.sin(a) * (r - len));
      ctx.lineTo(cx + Math.cos(a) * r, cy + Math.sin(a) * r);
      ctx.stroke();
    }

    // Rocket bank pointer + fixed gull-wing datum
    const statusCol = Math.abs(deg) <= 15 ? "#34d399" : Math.abs(deg) <= 28 ? "#fbbf24" : "#f87171";
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-angleRad);
    ctx.fillStyle = statusCol;
    ctx.beginPath();
    ctx.moveTo(0, -(r - 7));
    ctx.lineTo(-4.5, -(r - 14));
    ctx.lineTo(4.5, -(r - 14));
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // Fixed center aircraft/rocket datum
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx - 14, cy);
    ctx.lineTo(cx - 5, cy);
    ctx.lineTo(cx, cy + 4);
    ctx.lineTo(cx + 5, cy);
    ctx.lineTo(cx + 14, cy);
    ctx.stroke();
    ctx.fillStyle = "#38bdf8";
    ctx.beginPath();
    ctx.arc(cx, cy, 2.2, 0, Math.PI * 2);
    ctx.fill();

    // Degree readout below dial
    ctx.font = "700 11px 'JetBrains Mono', Consolas, monospace";
    ctx.fillStyle = statusCol;
    ctx.textAlign = "center";
    ctx.fillText(`${deg >= 0 ? "+" : ""}${deg.toFixed(1)}°`, cx, h - 3);
    ctx.textAlign = "left";
  }

  drawNeuralNet(obs, hiddenSample, probs, action, mode) {
    const { ctx, w, h } = syncCanvasDpr(this.els.nnCanvas);
    ctx.clearRect(0, 0, w, h);

    const xIn = 26;
    const xHid = w * 0.36;
    const xOut = w * 0.64;
    const barX = xOut + 46;
    const barW = Math.max(40, w - barX - 38);

    const topPad = 14;
    const botPad = 12;
    const usableH = h - topPad - botPad;

    const inNodes = Array.from({ length: 8 }, (_, i) => ({
      x: xIn,
      y: topPad + (i / 7) * usableH,
      val: clamp(obs[i] ?? 0, -1, 1),
      label: INPUT_LABELS[i],
    }));

    const hidNodes = Array.from({ length: 8 }, (_, i) => ({
      x: xHid,
      y: topPad + (i / 7) * usableH,
      val: clamp(hiddenSample[i] ?? 0, -1, 1),
    }));

    const outNodes = Array.from({ length: 4 }, (_, i) => ({
      x: xOut,
      y: topPad + ((i + 0.5) / 4) * usableH,
      prob: clamp(probs[i] ?? 0, 0, 1),
      active: i === action,
      label: OUTPUT_LABELS[i],
      color: OUTPUT_COLORS[i],
    }));

    const isNeural = mode !== "manual" && mode !== "random";

    // Input -> Hidden connections
    for (const src of inNodes) {
      for (const dst of hidNodes) {
        const strength = isNeural
          ? Math.abs(src.val) * Math.abs(dst.val)
          : Math.abs(src.val) * 0.2;
        if (strength < 0.08) {
          ctx.strokeStyle = "rgba(51, 65, 85, 0.22)";
          ctx.lineWidth = 0.55;
        } else {
          ctx.strokeStyle =
            dst.val >= 0
              ? `rgba(56, 189, 248, ${clamp(strength * 0.55, 0.1, 0.52)})`
              : `rgba(251, 191, 36, ${clamp(strength * 0.48, 0.1, 0.45)})`;
          ctx.lineWidth = 0.75 + strength * 0.95;
        }
        ctx.beginPath();
        ctx.moveTo(src.x, src.y);
        ctx.lineTo(dst.x, dst.y);
        ctx.stroke();
      }
    }

    // Hidden -> Output connections
    for (const src of hidNodes) {
      for (const dst of outNodes) {
        const weight = isNeural
          ? Math.abs(src.val) * (0.15 + dst.prob * 0.85)
          : dst.active
          ? 0.22
          : 0.04;
        if (weight < 0.07) {
          ctx.strokeStyle = "rgba(51, 65, 85, 0.18)";
          ctx.lineWidth = 0.5;
        } else {
          const alpha = dst.active ? clamp(weight * 0.7, 0.12, 0.65) : clamp(weight * 0.26, 0.05, 0.22);
          ctx.strokeStyle = dst.active
            ? dst.color === "#fb923c"
              ? `rgba(251, 146, 60, ${alpha})`
              : `rgba(56, 189, 248, ${alpha})`
            : `rgba(100, 116, 139, ${alpha})`;
          ctx.lineWidth = dst.active ? 0.95 + weight * 1.1 : 0.6;
        }
        ctx.beginPath();
        ctx.moveTo(src.x, src.y);
        ctx.lineTo(dst.x, dst.y);
        ctx.stroke();
      }
    }

    // Draw Input nodes + labels
    ctx.font = "600 9px 'JetBrains Mono', Consolas, monospace";
    ctx.textBaseline = "middle";
    for (const n of inNodes) {
      const mag = Math.abs(n.val);
      ctx.fillStyle = n.val >= 0 ? `rgba(56, 189, 248, ${0.25 + mag * 0.7})` : `rgba(251, 191, 36, ${0.25 + mag * 0.7})`;
      ctx.strokeStyle = "#1e2d47";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(n.x, n.y, 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#94a3b8";
      ctx.textAlign = "right";
      ctx.fillText(n.label, n.x - 7, n.y);
    }

    // Draw Hidden nodes
    for (const n of hidNodes) {
      const mag = Math.abs(n.val);
      ctx.save();
      if (isNeural && mag > 0.55) {
        ctx.shadowColor = n.val >= 0 ? "#38bdf8" : "#fbbf24";
        ctx.shadowBlur = 7;
      }
      ctx.fillStyle = isNeural
        ? n.val >= 0
          ? `rgba(56, 189, 248, ${0.18 + mag * 0.82})`
          : `rgba(251, 191, 36, ${0.18 + mag * 0.82})`
        : "rgba(51, 65, 85, 0.45)";
      ctx.strokeStyle = isNeural ? "rgba(148, 163, 184, 0.55)" : "#1e2d47";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(n.x, n.y, 4.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // Draw Output nodes + labels + confidence bars
    for (const n of outNodes) {
      ctx.save();
      if (n.active) {
        ctx.shadowColor = n.color;
        ctx.shadowBlur = 9;
      }
      ctx.fillStyle = n.active ? n.color : "#1e293b";
      ctx.strokeStyle = n.active ? "#f8fafc" : "#334155";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.active ? 5.6 : 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      ctx.textAlign = "left";
      ctx.fillStyle = n.active ? "#f1f5f9" : "#64748b";
      ctx.fillText(n.label, n.x + 9, n.y);

      // Confidence bar
      const bh = 8;
      const by = n.y - bh * 0.5;
      ctx.fillStyle = "rgba(11, 18, 32, 0.9)";
      ctx.beginPath();
      ctx.roundRect(barX, by, barW, bh, 3);
      ctx.fill();

      const fillW = Math.round(barW * n.prob);
      if (fillW > 0) {
        ctx.fillStyle = n.active ? n.color : "rgba(100, 116, 139, 0.5)";
        ctx.beginPath();
        ctx.roundRect(barX, by, fillW, bh, 3);
        ctx.fill();
      }

      ctx.fillStyle = n.active ? "#e2e8f0" : "#64748b";
      ctx.textAlign = "right";
      ctx.fillText(`${Math.round(n.prob * 100)}%`, w - 4, n.y);
    }

    if (!isNeural) {
      ctx.textAlign = "center";
      ctx.fillStyle = "rgba(148, 163, 184, 0.55)";
      ctx.font = "600 8px 'JetBrains Mono', Consolas, monospace";
      ctx.fillText(mode.toUpperCase(), xHid, h - 4);
    }
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
  }

  drawRewardChart() {
    if (!this.els.rewardCanvas) return;
    const { ctx, w, h } = syncCanvasDpr(this.els.rewardCanvas);
    ctx.clearRect(0, 0, w, h);

    const vals = this.rewardHistory;
    const padL = 8;
    const padR = 8;
    const padT = 16;
    const splitY = Math.round(h * 0.67);
    const topH = splitY - padT - 4;
    const botTop = splitY + 8;
    const botH = h - botTop - 6;
    const plotW = w - padL - padR;

    // Track separator
    ctx.strokeStyle = "#1e2d47";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, splitY);
    ctx.lineTo(w - padR, splitY);
    ctx.stroke();

    ctx.font = "600 9px 'JetBrains Mono', Consolas, monospace";
    ctx.fillStyle = "#64748b";
    ctx.fillText("CUMULATIVE REWARD", padL, 10);
    ctx.fillText("PER-FRAME SHAPING (+) VS PENALTIES (-)", padL, botTop - 1);

    if (vals.length < 2) return;

    // 1. Top track: Cumulative Episode Reward curve
    const epVals = vals.map((d) => d.epReward);
    const lo = Math.min(...epVals, -40);
    const hi = Math.max(...epVals, 60);
    const span = Math.max(1, hi - lo);
    const yFor = (v) => padT + topH - ((v - lo) / span) * topH;

    const zeroY = yFor(0);
    if (zeroY >= padT && zeroY <= padT + topH) {
      ctx.strokeStyle = "rgba(100, 116, 139, 0.35)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(padL, zeroY);
      ctx.lineTo(padL + plotW, zeroY);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    const latest = epVals[epVals.length - 1];
    const lineCol = latest >= 0 ? "#34d399" : "#f87171";

    ctx.beginPath();
    epVals.forEach((v, idx) => {
      const px = padL + (idx / (epVals.length - 1)) * plotW;
      const py = yFor(v);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = lineCol;
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Subtle shaded area under curve
    ctx.lineTo(padL + plotW, clamp(zeroY, padT, padT + topH));
    ctx.lineTo(padL, clamp(zeroY, padT, padT + topH));
    ctx.closePath();
    const fillGrad = ctx.createLinearGradient(0, padT, 0, padT + topH);
    fillGrad.addColorStop(0, latest >= 0 ? "rgba(52, 211, 153, 0.18)" : "rgba(248, 113, 113, 0.18)");
    fillGrad.addColorStop(1, "rgba(13, 20, 36, 0.0)");
    ctx.fillStyle = fillGrad;
    ctx.fill();

    // Min / Now / Max badge
    const minV = Math.min(...epVals).toFixed(0);
    const maxV = Math.max(...epVals).toFixed(0);
    const nowV = `${latest >= 0 ? "+" : ""}${latest.toFixed(1)}`;
    ctx.textAlign = "right";
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(`MIN ${minV}  |  NOW ${nowV}  |  MAX ${maxV}`, w - padR, 10);
    ctx.textAlign = "left";

    // 2. Bottom track: Per-frame Shaping vs Penalty mini bars
    const midY = botTop + botH * 0.5;
    ctx.strokeStyle = "rgba(100, 116, 139, 0.28)";
    ctx.beginPath();
    ctx.moveTo(padL, midY);
    ctx.lineTo(padL + plotW, midY);
    ctx.stroke();

    const barStep = plotW / Math.max(vals.length, 1);
    const bw = Math.max(1.2, barStep * 0.72);
    const maxMag = 2.5;

    vals.forEach((d, idx) => {
      const bx = padL + idx * barStep;
      // Shaping bar (positive cyan, negative amber)
      const sMag = clamp(Math.abs(d.shaping) / maxMag, 0, 1) * (botH * 0.46);
      if (sMag > 0.5) {
        ctx.fillStyle = d.shaping >= 0 ? "rgba(56, 189, 248, 0.82)" : "rgba(251, 191, 36, 0.82)";
        const sy = d.shaping >= 0 ? midY - sMag : midY;
        ctx.fillRect(bx, sy, bw, sMag);
      }
      // Fuel/time/tilt penalty bar downward in red-orange
      const pMag = clamp(Math.abs(d.penalty) / 0.5, 0, 1) * (botH * 0.42);
      if (pMag > 0.5) {
        ctx.fillStyle = "rgba(251, 146, 60, 0.72)";
        ctx.fillRect(bx, midY, bw, pMag);
      }
    });
  }
}
