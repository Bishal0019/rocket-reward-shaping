/**
 * Environment & backend endpoint configuration for Vercel static deployment.
 * Update RENDER_BACKEND_URL with your deployed Render service URL before deploying.
 */

export const RENDER_BACKEND_URL = "https://rocket-reward-shaping.onrender.com/";

function resolveBackendUrl() {
  if (typeof window !== "undefined") {
    const params = new URLSearchParams(window.location.search);
    const override = params.get("backend");
    if (override) {
      return override.replace(/\/+$/, "");
    }

    const host = window.location.hostname;
    if (host === "localhost" || host === "127.0.0.1" || host === "::1" || host === "") {
      return "http://127.0.0.1:8000";
    }
  }
  return RENDER_BACKEND_URL.replace(/\/+$/, "");
}

export const BACKEND_URL = resolveBackendUrl();
export const WS_URL = BACKEND_URL.replace(/^http/, "ws") + "/ws";

export const POLICY_MODES = [
  { id: "shaped", label: "SHAPED", trained: true, hotkey: "1" },
  { id: "naive_hover", label: "NAIVE HOVER", trained: true, hotkey: "2" },
  { id: "sparse", label: "SPARSE", trained: true, hotkey: "3" },
  { id: "manual", label: "MANUAL", trained: false, hotkey: null },
  { id: "random", label: "RANDOM", trained: false, hotkey: null },
];

export const GRAVITY_PRESETS = [
  { id: "moon", label: "MOON -10.0", value: -10.0 },
  { id: "low", label: "LOW -3.7", value: -3.7 },
  { id: "heavy", label: "HEAVY -11.5", value: -11.5 },
];
