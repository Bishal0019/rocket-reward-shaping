import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import gymnasium as gym
import numpy as np

try:
    from reward_wrapper import CustomRewardLander
except ImportError:  # pragma: no cover - supports running from repo root
    from backend.reward_wrapper import CustomRewardLander

WORLD_W = 600.0 / 30.0  # 20.0 m
WORLD_H = 400.0 / 30.0  # 13.3333 m
GRAVITY_MIN = -11.5
GRAVITY_MAX = -1.62
DEFAULT_GRAVITY = -10.0
TRAINED_MODES = ("shaped", "naive_hover", "sparse")
ALL_MODES = ("shaped", "naive_hover", "sparse", "random", "manual")
MODELS_DIR = Path(__file__).resolve().parent / "models_web"

POLICIES: dict[str, dict[str, np.ndarray]] = {}


def load_policies() -> dict[str, dict[str, np.ndarray]]:
    """Load exported NumPy policy weights from backend/models_web/*.npz."""
    loaded: dict[str, dict[str, np.ndarray]] = {}
    if not MODELS_DIR.exists():
        return loaded

    for npz_path in sorted(MODELS_DIR.glob("*.npz")):
        mode = npz_path.stem
        with np.load(npz_path) as data:
            loaded[mode] = {k: data[k] for k in data.files}
    return loaded


def numpy_policy_forward(
    obs: np.ndarray, weights: dict[str, np.ndarray]
) -> tuple[int, list[float], list[float]]:
    """Run pure-NumPy MLP forward pass and return (action, probs, hidden_sample)."""
    h = np.asarray(obs, dtype=np.float32)
    n_hidden = int(weights["n_hidden"])
    for idx in range(n_hidden):
        w = weights[f"hidden_w_{idx}"]
        b = weights[f"hidden_b_{idx}"]
        h = np.tanh(h @ w.T + b)

    logits = h @ weights["action_w"].T + weights["action_b"]
    logits = logits - np.max(logits)
    exp_logits = np.exp(logits)
    probs = exp_logits / np.sum(exp_logits)

    action = int(np.argmax(probs))

    # Summarize last hidden layer into 8 fixed buckets using signed max-abs activation
    if h.size >= 8:
        chunks = np.array_split(h, 8)
        hidden_sample = [float(c[int(np.argmax(np.abs(c)))]) for c in chunks]
    else:
        padded = np.zeros(8, dtype=np.float32)
        padded[: h.size] = h
        hidden_sample = [float(v) for v in padded]

    return action, [float(p) for p in probs], hidden_sample


class LanderSession:
    """Isolated LunarLander-v3 physics + policy session for a single WebSocket client."""

    def __init__(self, policies: dict[str, dict[str, np.ndarray]]):
        self.policies = policies
        self.available_modes = [
            m for m in TRAINED_MODES if m in self.policies
        ] + ["random", "manual"]
        self.mode = next((m for m in TRAINED_MODES if m in self.policies), "random")
        self.enable_wind = False
        self.gravity = DEFAULT_GRAVITY
        self.paused = False
        self.slow_mo = False
        self.manual_action = 0

        self.episode = 0
        self.landed_count = 0
        self.crashed_count = 0

        self.env: CustomRewardLander | None = None
        self.obs = np.zeros(8, dtype=np.float32)
        self.last_action = 0
        self.last_probs = [0.25, 0.25, 0.25, 0.25]
        self.last_hidden = [0.0] * 8
        self.last_reward = 0.0
        self.last_reward_parts = {
            "shaping": 0.0,
            "fuel": 0.0,
            "time": 0.0,
            "tilt": 0.0,
            "terminal": 0.0,
        }
        self.ep_reward = 0.0
        self.fuel_used = 0.0
        self.step_count = 0
        self.status = "IN FLIGHT"
        self.terrain_pts: list[list[float]] = []
        self.helipad: dict[str, float] = {"x1": 8.0, "x2": 12.0, "y": WORLD_H / 4.0}

        self._build_env()
        self.reset_episode()

    def _build_env(self) -> None:
        if self.env is not None:
            self.env.close()
        reward_mode = self.mode if self.mode in TRAINED_MODES else "shaped"
        base = gym.make(
            "LunarLander-v3",
            gravity=self.gravity,
            enable_wind=self.enable_wind,
            wind_power=14.0,
            turbulence_power=1.2,
        )
        self.env = CustomRewardLander(base, mode=reward_mode)

    def _cache_terrain(self) -> None:
        unwrapped = self.env.unwrapped
        if getattr(unwrapped, "sky_polys", None):
            pts = [[round(float(p[0][0]), 4), round(float(p[0][1]), 4)] for p in unwrapped.sky_polys]
            last = unwrapped.sky_polys[-1][1]
            pts.append([round(float(last[0]), 4), round(float(last[1]), 4)])
            self.terrain_pts = pts
        if hasattr(unwrapped, "helipad_x1"):
            self.helipad = {
                "x1": round(float(unwrapped.helipad_x1), 4),
                "x2": round(float(unwrapped.helipad_x2), 4),
                "y": round(float(unwrapped.helipad_y), 4),
            }

    def reset_episode(self) -> None:
        assert self.env is not None
        self.obs, _ = self.env.reset()
        self.episode += 1
        self.ep_reward = 0.0
        self.last_reward = 0.0
        self.last_reward_parts = {
            "shaping": 0.0,
            "fuel": 0.0,
            "time": 0.0,
            "tilt": 0.0,
            "terminal": 0.0,
        }
        self.last_action = 0
        self.last_probs = [0.25, 0.25, 0.25, 0.25]
        self.last_hidden = [0.0] * 8
        self.fuel_used = 0.0
        self.step_count = 0
        self.status = "IN FLIGHT"
        self._cache_terrain()

    def set_mode(self, new_mode: str) -> bool:
        if new_mode not in ALL_MODES:
            return False
        if new_mode in TRAINED_MODES and new_mode not in self.policies:
            return False
        self.mode = new_mode
        self.episode = 0
        self.landed_count = 0
        self.crashed_count = 0
        self._build_env()
        self.reset_episode()
        return True

    def set_wind(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self.enable_wind:
            return
        self.enable_wind = enabled
        self._build_env()
        self.reset_episode()

    def set_gravity(self, gravity: float) -> None:
        clamped = max(GRAVITY_MIN, min(GRAVITY_MAX, float(gravity)))
        self.gravity = clamped
        if self.env is not None:
            unwrapped = self.env.unwrapped
            unwrapped.gravity = clamped
            if getattr(unwrapped, "world", None) is not None:
                unwrapped.world.gravity = (0.0, clamped)

    def _select_action(self) -> tuple[int, list[float], list[float]]:
        if self.mode == "manual":
            act = self.manual_action if self.manual_action in (0, 1, 2, 3) else 0
            probs = [0.0, 0.0, 0.0, 0.0]
            probs[act] = 1.0
            return act, probs, [0.0] * 8

        if self.mode == "random" or self.mode not in self.policies:
            act = int(self.env.action_space.sample())
            return act, [0.25, 0.25, 0.25, 0.25], [0.0] * 8

        return numpy_policy_forward(self.obs, self.policies[self.mode])

    def step(self) -> dict[str, Any]:
        assert self.env is not None
        if self.status == "IN FLIGHT":
            action, probs, hidden_sample = self._select_action()
            self.last_action = action
            self.last_probs = probs
            self.last_hidden = hidden_sample

            self.obs, reward, terminated, truncated, info = self.env.step(action)
            self.last_reward = float(reward)
            self.last_reward_parts = info.get(
                "reward_parts",
                {"shaping": 0.0, "fuel": 0.0, "time": 0.0, "tilt": 0.0, "terminal": 0.0},
            )
            self.ep_reward += self.last_reward
            self.fuel_used = float(self.env.fuel_used)
            self.step_count += 1

            if terminated or truncated:
                outcome = info.get("outcome", "timeout")
                if outcome == "landed":
                    self.status = "TOUCHDOWN"
                    self.landed_count += 1
                elif outcome == "crashed":
                    self.status = "CRASHED"
                    self.crashed_count += 1
                else:
                    self.status = "TIMEOUT"

        return self.build_frame()

    def build_frame(self) -> dict[str, Any]:
        unwrapped = self.env.unwrapped
        lander = getattr(unwrapped, "lander", None)
        if lander is not None:
            wx = float(lander.position.x)
            wy = float(lander.position.y)
            wvx = float(lander.linearVelocity.x)
            wvy = float(lander.linearVelocity.y)
            angle = float(lander.angle)
            ang_vel = float(lander.angularVelocity)
        else:
            wx, wy, wvx, wvy, angle, ang_vel = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        legs_payload = []
        for leg in getattr(unwrapped, "legs", []) or []:
            verts = [
                [round(float(pt[0]), 4), round(float(pt[1]), 4)]
                for pt in (leg.transform * v for v in leg.fixtures[0].shape.vertices)
            ]
            legs_payload.append(
                {
                    "vertices": verts,
                    "contact": bool(getattr(leg, "ground_contact", False)),
                }
            )

        return {
            "x": round(wx, 4),
            "y": round(wy, 4),
            "vx": round(wvx, 4),
            "vy": round(wvy, 4),
            "angle": round(angle, 4),
            "ang_vel": round(ang_vel, 4),
            "legs": legs_payload,
            "obs": [round(float(v), 4) for v in self.obs],
            "action": int(self.last_action),
            "probs": [round(float(p), 4) for p in self.last_probs],
            "hidden_sample": [round(float(h), 4) for h in self.last_hidden],
            "reward": round(float(self.last_reward), 4),
            "reward_parts": {
                k: round(float(v), 4) for k, v in self.last_reward_parts.items()
            },
            "ep_reward": round(float(self.ep_reward), 4),
            "fuel": round(float(self.fuel_used), 4),
            "status": self.status,
            "episode": self.episode,
            "landed": self.landed_count,
            "crashed": self.crashed_count,
            "wind_enabled": self.enable_wind,
            "mode": self.mode,
            "available_modes": self.available_modes,
            "gravity": round(float(self.gravity), 3),
            "paused": self.paused,
            "slow_mo": self.slow_mo,
            "step": self.step_count,
            "terrain": {
                "ridge": self.terrain_pts,
                "helipad_x1": self.helipad["x1"],
                "helipad_x2": self.helipad["x2"],
                "helipad_y": self.helipad["y"],
            },
            "helipad": self.helipad,
            "world": {"w": round(WORLD_W, 4), "h": round(WORLD_H, 4)},
        }

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    POLICIES.clear()
    POLICIES.update(load_policies())
    yield
    POLICIES.clear()


app = FastAPI(title="LunarLander Reward Shaping Telemetry API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, Any]:
    """Health check endpoint for Render and frontend readiness probes."""
    if not POLICIES:
        POLICIES.update(load_policies())
    models = sorted(POLICIES.keys())
    default_mode = next((m for m in TRAINED_MODES if m in POLICIES), "random")
    return {
        "status": "ok",
        "models": models,
        "default_mode": default_mode,
    }


def _apply_command(session: LanderSession, msg: dict[str, Any]) -> bool:
    """Apply client JSON command to session; return True if a state frame should emit immediately."""
    emit_now = False

    cmd_type = msg.get("type") or msg.get("command")
    if cmd_type == "reset" or msg.get("reset"):
        session.reset_episode()
        emit_now = True

    if cmd_type and "value" in msg and cmd_type not in msg:
        msg = {**msg, cmd_type: msg["value"]}

    if "mode" in msg and isinstance(msg["mode"], str):
        if session.set_mode(msg["mode"]):
            emit_now = True

    if "wind" in msg:
        session.set_wind(bool(msg["wind"]))
        emit_now = True

    if "gravity" in msg:
        try:
            session.set_gravity(float(msg["gravity"]))
            emit_now = True
        except (TypeError, ValueError):
            pass

    if "pause" in msg:
        session.paused = bool(msg["pause"])
        emit_now = True

    if "slow_mo" in msg:
        session.slow_mo = bool(msg["slow_mo"])
        emit_now = True

    if "manual_action" in msg:
        try:
            act = int(msg["manual_action"])
            if act in (0, 1, 2, 3):
                session.manual_action = act
        except (TypeError, ValueError):
            pass

    return emit_now


@app.websocket("/ws")
async def telemetry_ws(websocket: WebSocket) -> None:
    """Stream 50 Hz LunarLander telemetry frames and process live control commands."""
    await websocket.accept()
    if not POLICIES:
        POLICIES.update(load_policies())

    session = LanderSession(POLICIES)
    state_changed = asyncio.Event()
    stop_event = asyncio.Event()

    async def receiver() -> None:
        try:
            while not stop_event.is_set():
                raw = await websocket.receive_text()
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict) and _apply_command(session, payload):
                    state_changed.set()
        except WebSocketDisconnect:
            stop_event.set()
        except Exception:
            stop_event.set()

    recv_task = asyncio.create_task(receiver())
    end_hold_until: float | None = None

    try:
        # Emit initial frame right on connection
        await websocket.send_json(session.build_frame())

        while not stop_event.is_set():
            tick_dt = 0.04 if session.slow_mo else 0.02
            loop_start = time.monotonic()

            if state_changed.is_set():
                state_changed.clear()
                if session.status == "IN FLIGHT":
                    end_hold_until = None
                await websocket.send_json(session.build_frame())

            if session.paused:
                await asyncio.sleep(0.05)
                continue

            if session.status != "IN FLIGHT":
                if end_hold_until is None:
                    end_hold_until = loop_start + 1.4
                if loop_start >= end_hold_until:
                    end_hold_until = None
                    session.reset_episode()
                    await websocket.send_json(session.build_frame())
                else:
                    await asyncio.sleep(0.05)
                continue

            frame = session.step()
            await websocket.send_json(frame)
            if session.status != "IN FLIGHT":
                end_hold_until = time.monotonic() + 1.4

            elapsed = time.monotonic() - loop_start
            sleep_for = max(0.001, tick_dt - elapsed)
            await asyncio.sleep(sleep_for)
    except WebSocketDisconnect:
        pass
    finally:
        stop_event.set()
        recv_task.cancel()
        try:
            await recv_task
        except asyncio.CancelledError:
            pass
        session.close()
