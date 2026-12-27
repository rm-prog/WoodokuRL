import argparse
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

from src.ppo.woodoku_env import NUM_ACTIONS, Woodoku


class LegalityActor(nn.Module):
    action_dim: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        activation = nn.relu if self.activation == "relu" else nn.tanh
        actor = nn.Dense(
            64,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="actor_hidden_0",
        )(x)
        actor = activation(actor)
        actor = nn.Dense(
            64,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="actor_hidden_1",
        )(actor)
        actor = activation(actor)
        return nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
            name="actor_logits",
        )(actor)


def generate_observations(
    episodes: int, seed: int, max_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    env = Woodoku()
    params = env.default_params
    rng = np.random.default_rng(seed)
    key = jax.random.key(seed)
    observations = []
    masks = []

    for _ in range(episodes):
        key, reset_key = jax.random.split(key)
        obs, state = env.reset(reset_key, params)

        for _ in range(max_steps):
            obs_np = np.asarray(obs)
            mask = np.asarray(obs_np[-NUM_ACTIONS:] > 0.5, dtype=np.float32)
            observations.append(obs_np.astype(np.float32))
            masks.append(mask)

            legal_actions = np.flatnonzero(mask)
            if legal_actions.size == 0:
                break
            action = int(rng.choice(legal_actions))
            key, step_key = jax.random.split(key)
            step_result = env.step(step_key, state, action, params)
            if len(step_result) == 6:
                obs, state, _, terminated, truncated, _ = step_result
                done = terminated | truncated
            elif len(step_result) == 5:
                obs, state, _, done, _ = step_result
            else:
                raise ValueError(
                    f"Unexpected env.step() result length: {len(step_result)}"
                )
            if bool(done):
                break

    return np.stack(observations), np.stack(masks)


def load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as dataset:
        if "observations" not in dataset:
            raise ValueError("Dataset must contain an 'observations' array")
        observations = dataset["observations"].astype(np.float32)

        target_names = ("legal_action_masks", "legal_action_mask", "targets", "masks")
        target_name = next((name for name in target_names if name in dataset), None)
        if target_name is None:
            raise ValueError(
                "Dataset must contain legal_action_masks (or targets/masks)"
            )
        masks = dataset[target_name].astype(np.float32)

    if observations.shape[0] != masks.shape[0]:
        raise ValueError("Observations and masks have different batch sizes")
    if masks.shape[1:] != (NUM_ACTIONS,):
        raise ValueError(f"Masks must have shape (N, {NUM_ACTIONS})")
    return observations, masks


def save_actor(params, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_params = params["params"]
    actor_params = {
        key: value
        for key, value in model_params.items()
        if key.startswith("actor_")
    }
    if not actor_params:
        raise ValueError("No actor parameters found")
    (output_dir / "actor.msgpack").write_bytes(
        serialization.to_bytes(actor_params)
    )


def train(
    observations: np.ndarray,
    masks: np.ndarray,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    activation: str,
    validation_fraction: float,
) -> tuple[dict, dict[str, float]]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(observations.shape[0])
    validation_size = max(1, int(observations.shape[0] * validation_fraction))
    validation_indices = indices[:validation_size]
    train_indices = indices[validation_size:]
    if train_indices.size == 0:
        raise ValueError("Dataset is too small for a training/validation split")

    network = LegalityActor(NUM_ACTIONS, activation=activation)
    params = network.init(jax.random.key(seed), jnp.zeros(observations.shape[1]))
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(learning_rate),
    )
    train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)

    @jax.jit
    def update(state, batch_observations, batch_masks):
        def loss_fn(params):
            logits = state.apply_fn(params, batch_observations)
            return optax.sigmoid_binary_cross_entropy(logits, batch_masks).mean()

        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        return state.apply_gradients(grads=grads), loss

    for epoch in range(epochs):
        epoch_indices = rng.permutation(train_indices)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, epoch_indices.size, batch_size):
            batch_indices = epoch_indices[start:start + batch_size]
            train_state, loss = update(
                train_state,
                jnp.asarray(observations[batch_indices]),
                jnp.asarray(masks[batch_indices]),
            )
            epoch_loss += float(loss)
            batches += 1
        print(
            f"epoch={epoch + 1}/{epochs} "
            f"train_bce={epoch_loss / max(batches, 1):.6f}"
        )

    logits = np.asarray(
        network.apply(train_state.params, jnp.asarray(observations[validation_indices]))
    )
    targets = masks[validation_indices]
    probabilities = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
    predictions = probabilities >= 0.5
    metrics = {
        "validation_bce": float(
            np.mean(
                np.logaddexp(0, logits)
                - targets * logits
            )
        ),
        "validation_action_accuracy": float(
            np.mean(predictions == (targets > 0.5))
        ),
        "validation_exact_mask_accuracy": float(
            np.mean(np.all(predictions == (targets > 0.5), axis=1))
        ),
        "validation_positive_accuracy": float(
            np.mean(predictions[targets > 0.5] == 1)
        ),
        "validation_negative_accuracy": float(
            np.mean(predictions[targets <= 0.5] == 0)
        ),
    }
    return train_state.params, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--save-data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/legality"))
    parser.add_argument("--episodes", type=int, default=2_000)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--activation", choices=("tanh", "relu"), default="tanh")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    args = parser.parse_args()

    if args.dataset is not None:
        observations, masks = load_dataset(args.dataset)
    else:
        observations, masks = generate_observations(
            args.episodes, args.seed, args.max_steps
        )
        print(
            f"Generated {observations.shape[0]} observations "
            f"from {args.episodes} episodes"
        )
        if args.save_data is not None:
            args.save_data.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                args.save_data,
                observations=observations,
                legal_action_masks=masks,
            )

    params, metrics = train(
        observations,
        masks,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        activation=args.activation,
        validation_fraction=args.validation_fraction,
    )
    save_actor(params, args.output)
    for name, value in metrics.items():
        print(f"{name}={value:.6f}")
    print(f"saved_actor={args.output / 'actor.msgpack'}")


if __name__ == "__main__":
    main()
