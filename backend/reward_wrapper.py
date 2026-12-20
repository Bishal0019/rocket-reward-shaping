import math
import gymnasium as gym


class CustomRewardLander(gym.Wrapper):
    """Overrides LunarLander-v3 rewards and exposes per-frame reward component breakdowns."""

    def __init__(self, env: gym.Env, mode: str = "shaped"):
        super().__init__(env)
        if mode not in {"sparse", "naive_hover", "shaped"}:
            raise ValueError("mode must be 'sparse', 'naive_hover', or 'shaped'")
        self.mode = mode
        self.prev_potential = None
        self.fuel_used = 0.0

    @staticmethod
    def _potential(obs) -> float:
        x, y, vx, vy, angle, ang_vel, leg_l, leg_r = obs
        dist_from_pad = math.hypot(x, y)
        speed = math.hypot(vx, vy)
        # Higher (less negative) = closer to pad, slower, upright, legs touching
        return (
            -100.0 * dist_from_pad
            - 100.0 * speed
            - 100.0 * abs(angle)
            - 20.0 * abs(ang_vel)
            + 10.0 * leg_l
            + 10.0 * leg_r
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_potential = self._potential(obs)
        self.fuel_used = 0.0
        return obs, info

    def step(self, action):
        obs, base_reward, terminated, truncated, info = self.env.step(action)
        x, y, vx, vy, angle, ang_vel, leg_l, leg_r = obs

        # Fuel penalty (main bottom thruster = 2, side thrusters = 1 or 3)
        if action == 2:
            step_fuel = 0.30
        elif action in (1, 3):
            step_fuel = 0.03
        else:
            step_fuel = 0.0
        self.fuel_used += step_fuel

        # Terminal scoring: safe landing vs. crash
        if terminated:
            if base_reward >= 100.0:
                reward = 100.0
                if abs(x) < 0.15 and leg_l == 1.0 and leg_r == 1.0:
                    reward += 50.0  # Bullseye bonus
                info["outcome"] = "landed"
            else:
                reward = -100.0
                info["outcome"] = "crashed"
            info["fuel_used"] = self.fuel_used
            info["reward_parts"] = {
                "shaping": 0.0,
                "fuel": 0.0,
                "time": 0.0,
                "tilt": 0.0,
                "terminal": float(reward),
            }
            return obs, float(reward), terminated, truncated, info

        # Frame-by-frame shaping modes
        if self.mode == "sparse":
            shaping = 0.0
            fuel_part = 0.0
            time_part = 0.0
            tilt_part = 0.0
        elif self.mode == "naive_hover":
            dist = math.hypot(x, y)
            shaping = max(0.0, 1.0 - dist)
            fuel_part = -0.5 * step_fuel
            time_part = -0.05
            tilt_part = 0.0
        else:  # "shaped"
            curr_potential = self._potential(obs)
            shaping = curr_potential - self.prev_potential
            self.prev_potential = curr_potential
            fuel_part = -step_fuel
            time_part = -0.05
            tilt_part = -0.2 if abs(angle) > 0.4 else 0.0

        reward = shaping + fuel_part + time_part + tilt_part
        info["reward_parts"] = {
            "shaping": float(shaping),
            "fuel": float(fuel_part),
            "time": float(time_part),
            "tilt": float(tilt_part),
            "terminal": 0.0,
        }
        info["fuel_used"] = self.fuel_used

        if truncated:
            info["outcome"] = "timeout"

        return obs, float(reward), terminated, truncated, info
