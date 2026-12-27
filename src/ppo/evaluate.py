import argparse

import jax
import jax.numpy as jnp
from flax import serialization

from src.ppo.ppo import ActorCritic
from src.ppo.woodoku_env import Woodoku, legal_action_mask


def load_actor_critic(checkpoint_dir, action_dim, obs_shape, rng=jax.random.key(0)):
    network = ActorCritic(action_dim)
    variables = network.init(rng, jnp.zeros(obs_shape))
    model_params = variables["params"]

    for branch in ("actor", "critic"):
        template = {
            name: value
            for name, value in model_params.items()
            if name.startswith(f"{branch}_")
        }
        checkpoint_path = checkpoint_dir / f"{branch}.msgpack"
        if not checkpoint_path.exists():
            if branch == "critic":
                continue
            raise FileNotFoundError(checkpoint_path)
        restored = serialization.from_bytes(
            template,
            checkpoint_path.read_bytes(),
        )
        model_params.update(restored)

    return network, {"params": model_params}


def normalize_step_result(step_result):
    if len(step_result) == 6:
        obs, state, reward, terminated, truncated, info = step_result
        done = terminated | truncated
    else:
        obs, state, reward, done, info = step_result
    return obs, state, reward, done, info


def evaluate(checkpoint_dir, episodes=10, seed=0, greedy=True):
    env = Woodoku()
    params = env.default_params
    obs_shape = env.observation_space(params).shape
    action_dim = env.action_space(params).n
    network, model_params = load_actor_critic(
        checkpoint_dir, action_dim, obs_shape
    )

    key = jax.random.key(seed)
    episode_returns = []
    episode_lengths = []
    illegal_action_counts = []
    initial_critics = []
    entropies = []

    for episode in range(episodes):
        key, reset_key = jax.random.split(key)
        obs, state = env.reset(reset_key, params)
        policy, initial_value = network.apply(model_params, obs)
        episode_return = jnp.float32(0.0)
        episode_length = 0
        illegal_actions = 0
        initial_critics.append(float(initial_value))

        for _ in range(10_000):
            policy, value = network.apply(model_params, obs)
            entropies.append(float(policy.entropy()))
            legal = obs[-action_dim:] > 0.5
            if greedy:
                action = jnp.argmax(policy.logits).astype(jnp.int32)
            else:
                key, action_key = jax.random.split(key)
                action = policy.sample(seed=action_key)

            if not bool(legal[action]):
                illegal_actions += 1

            key, step_key = jax.random.split(key)
            step_result = env.step(step_key, state, action, params)
            obs, state, reward, done, _ = normalize_step_result(step_result)
            episode_return = episode_return + reward
            episode_length += 1

            if bool(done):
                break

        episode_returns.append(float(episode_return))
        episode_lengths.append(episode_length)
        illegal_action_counts.append(illegal_actions)
        print(
            f"episode={episode + 1} return={episode_returns[-1]:.2f} "
            f"length={episode_length} illegal={illegal_actions} "
            f"initial_critic={initial_critics[-1]:.3f} "
            f"final_critic={float(value):.3f}"
        )

    print(
        f"mean_return={sum(episode_returns) / len(episode_returns):.2f} "
        f"mean_length={sum(episode_lengths) / episodes:.2f} "
        f"illegal_actions={sum(illegal_action_counts)} "
        f"mean_entropy={sum(entropies) / len(entropies):.3f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stochastic", action="store_true")
    args = parser.parse_args()

    evaluate(
        __import__("pathlib").Path(args.checkpoint_dir),
        episodes=args.episodes,
        seed=args.seed,
        greedy=not args.stochastic,
    )
