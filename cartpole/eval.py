import sys
import gymnasium as gym
from stable_baselines3 import PPO, DQN
from sb3_contrib import RecurrentPPO
from cartpole.env import CartPoleCustomEnv

ALGO_MAP = {
    "ppo":       PPO,
    "recurrent": RecurrentPPO,
    "dqn":       DQN,
}

ENV_OPTIONS = {
    "cartpole": lambda: gym.make("CartPole-v1", render_mode="human"),
    "custom":   lambda: CartPoleCustomEnv(render_mode="human"),
}


def evaluate(model_path: str = "ppo_cartpole",
             episodes: int = 5,
             env_id: str = "cartpole",
             algo: str = "ppo") -> None:

    if env_id not in ENV_OPTIONS:
        raise ValueError(f"Unknown env_id '{env_id}'.")
    if algo not in ALGO_MAP:
        raise ValueError(f"Unknown algo '{algo}'.")

    AlgoClass = ALGO_MAP[algo]
    env = ENV_OPTIONS[env_id]()
    model = AlgoClass.load(model_path)

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        waypoints = 0

        # RecurrentPPO requires lstm_states
        lstm_states = None
        episode_start = True

        while not done:
            if algo == "recurrent":
                action, lstm_states = model.predict(
                    obs, state=lstm_states,
                    episode_start=episode_start,
                    deterministic=True
                )
                episode_start = False
            else:
                action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            waypoints = info.get("waypoints_reached", 0)

        print(f"Episode {ep + 1}: reward={total_reward:.0f}  "
              f"waypoints={waypoints}")

    env.close()


if __name__ == "__main__":
    env_id = sys.argv[1] if len(sys.argv) > 1 else "cartpole"
    algo   = next((a.split("=")[1] for a in sys.argv
                   if a.startswith("--algo=")), "ppo")
    model_path = f"ppo_{env_id}_{algo}"
    evaluate(model_path=model_path, env_id=env_id, algo=algo)
