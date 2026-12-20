import argparse
import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

from reward_wrapper import CustomRewardLander


def make_env(mode: str):
    def _init():
        base_env = gym.make("LunarLander-v3")
        return CustomRewardLander(base_env, mode=mode)
    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="shaped", choices=["sparse", "naive_hover", "shaped"])
    parser.add_argument("--timesteps", type=int, default=400_000)
    parser.add_argument("--envs", type=int, default=8)
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)
    save_dir = f"models/{args.mode}"

    train_env = make_vec_env(make_env(args.mode), n_envs=args.envs, seed=42)
    eval_env = make_vec_env(make_env(args.mode), n_envs=1, seed=99)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=save_dir,
        log_path=f"logs/{args.mode}",
        eval_freq=max(10_000 // args.envs, 1),
        deterministic=True,
        render=False,
    )

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        policy_kwargs=dict(net_arch=[128, 128]),
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=4,
        gamma=0.999,
        gae_lambda=0.98,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log="./tb_logs/",
    )

    print(f"Training PPO agent with reward mode='{args.mode}' for {args.timesteps:,} steps...")
    model.learn(
        total_timesteps=args.timesteps,
        callback=eval_callback,
        tb_log_name=f"ppo_{args.mode}",
    )

    final_path = os.path.join(save_dir, "final_model")
    model.save(final_path)
    print(f"Saved model to {final_path}.zip")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()