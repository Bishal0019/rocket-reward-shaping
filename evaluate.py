import argparse
import gymnasium as gym
from stable_baselines3 import PPO

from reward_wrapper import CustomRewardLander


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="shaped", choices=["sparse", "naive_hover", "shaped"])
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--headless", action="store_true", help="Disable rendering for fast benchmarking")
    args = parser.parse_args()

    render_mode = None if args.headless else "human"
    env = CustomRewardLander(gym.make("LunarLander-v3", render_mode=render_mode), mode=args.mode)

    model_path = f"models/{args.mode}/best_model.zip"
    model = PPO.load(model_path, env=env)

    stats = {"landed": 0, "crashed": 0, "timeout": 0}
    total_fuel = 0.0
    total_reward = 0.0

    for ep in range(1, args.episodes + 1):
        obs, _ = env.reset()
        done = False
        ep_reward = 0.0
        info = {}

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            ep_reward += reward
            done = terminated or truncated

        outcome = info.get("outcome", "timeout")
        fuel = info.get("fuel_used", 0.0)
        stats[outcome] += 1
        total_fuel += fuel
        total_reward += ep_reward
        print(f"Episode {ep:02d} | Outcome: {outcome:<7} | Reward: {ep_reward:7.2f} | Fuel: {fuel:5.2f}")

    env.close()
    print("\n--- Benchmark Summary ---")
    print(f"Landed : {stats['landed']}/{args.episodes} ({100 * stats['landed'] / args.episodes:.1f}%)")
    print(f"Crashed: {stats['crashed']}/{args.episodes}")
    print(f"Timeout: {stats['timeout']}/{args.episodes}")
    print(f"Avg Fuel Burned: {total_fuel / args.episodes:.2f}")
    print(f"Avg Reward     : {total_reward / args.episodes:.2f}")


if __name__ == "__main__":
    main()