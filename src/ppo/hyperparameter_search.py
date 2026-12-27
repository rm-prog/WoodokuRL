import argparse
import csv
import itertools
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.ppo.ppo import make_train


def episode_score(metrics):
    returns = metrics["returned_episode_returns"]
    completed = metrics["returned_episode"]
    completed_count = completed.sum(axis=(-3, -2, -1))
    completed_return = (
        (returns * completed).sum(axis=(-3, -2, -1))
        / jnp.maximum(completed_count, 1)
    )
    fallback = returns.mean(axis=(-3, -2, -1))
    return jnp.where(completed_count > 0, completed_return, fallback)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("hyperparameter_search.csv"))
    args = parser.parse_args()

    search_values = {
        "LR": [1e-4, 2.5e-4],
        "ENT_COEF": [0.001, 0.01],
        "CLIP_EPS": [0.1, 0.2],
        "GAE_LAMBDA": [0.95, 0.98],
        "VF_COEF": [0.25, 0.5],
    }
    names = list(search_values)
    combinations = list(itertools.product(*(search_values[name] for name in names)))

    hyperparams = {
        name: jnp.asarray([combination[i] for combination in combinations])
        for i, name in enumerate(names)
    }
    rngs = jax.random.split(jax.random.PRNGKey(42), args.seeds)
    config = {
        "NUM_ENVS": 4,
        "NUM_STEPS": 128,
        "TOTAL_TIMESTEPS": args.timesteps,
        "UPDATE_EPOCHS": 4,
        "NUM_MINIBATCHES": 4,
        "GAMMA": 0.99,
        "MAX_GRAD_NORM": 0.5,
        "ACTIVATION": "tanh",
        "ANNEAL_LR": True,
    }

    train = make_train(config)
    vectorized = jax.jit(
        jax.vmap(
            jax.vmap(train, in_axes=(None, 0)),
            in_axes=(0, None),
        )
    )
    start = time.time()
    outputs = jax.block_until_ready(vectorized(hyperparams, rngs))
    elapsed = time.time() - start

    scores = episode_score(outputs["metrics"]).mean(axis=-1)
    scores = np.asarray(scores)
    rows = []
    for combination, score in zip(combinations, scores):
        rows.append(
            dict(
                zip(names, combination),
                mean_episode_return=float(score),
            )
        )
    rows.sort(key=lambda row: row["mean_episode_return"], reverse=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=[*names, "mean_episode_return"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Evaluated {len(combinations)} configurations x {args.seeds} seeds in {elapsed:.1f}s")
    print(f"Results: {args.output}")
    for row in rows[:10]:
        values = ", ".join(f"{name}={row[name]:.6g}" for name in names)
        print(f"{values}, mean_episode_return={row['mean_episode_return']:.3f}")


if __name__ == "__main__":
    main()
