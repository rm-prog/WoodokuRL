import argparse

import jax
import jax.numpy as jnp
from flax import serialization
from jax import lax

from src.env.actions import step
from src.env.tiles import TILES
from src.ppo.ppo import ActorCritic
from src.ppo.woodoku_env import NUM_ACTIONS, OBSERVATION_SIZE, legal_action_mask
from src.sim.simulation import simulate_games


def load_params(checkpoint_dir, rng=jax.random.key(0)):
    network = ActorCritic(NUM_ACTIONS)
    variables = network.init(rng, jnp.zeros((OBSERVATION_SIZE,)))
    model_params = variables["params"]
    for branch in ("actor", "critic"):
        template = {
            name: value
            for name, value in model_params.items()
            if name.startswith(f"{branch}_")
        }
        restored = serialization.from_bytes(
            template,
            (checkpoint_dir / f"{branch}.msgpack").read_bytes(),
        )
        model_params.update(restored)
    return network, {"params": model_params}


def make_ppo_policy(checkpoint_dir):
    network, params = load_params(checkpoint_dir)

    @jax.jit
    def ppo_policy(grid, tiles, key):
        del key

        def choose_one(carry, _):
            current_grid, available, slots, positions = carry

            mask = legal_action_mask(current_grid, tiles, available)
            tile_matrices = TILES[tiles]
            tile_matrices = jnp.where(
                available[:, None, None],
                tile_matrices,
                jnp.zeros_like(tile_matrices),
            )
            obs = jnp.concatenate(
                (
                    current_grid.reshape(-1).astype(jnp.float32),
                    tile_matrices.reshape(-1).astype(jnp.float32),
                    available.astype(jnp.float32),
                    mask.astype(jnp.float32),
                )
            )
            policy, _ = network.apply(params, obs)
            safe_logits = jnp.where(mask, policy.logits, -jnp.inf)
            action = jnp.argmax(safe_logits)
            is_legal = jnp.any(mask) & mask[action]
            slot = jnp.where(is_legal, action // 81, jnp.int32(0))
            position = jnp.where(is_legal, action % 81, jnp.int32(-1))

            def apply_move(grid):
                next_grid, _, _ = step(grid, tiles[slot], position)
                return next_grid

            next_grid = lax.cond(
                is_legal,
                apply_move,
                lambda grid: grid,
                current_grid,
            )
            next_available = jnp.where(is_legal, available.at[slot].set(False), available)
            return (
                next_grid,
                next_available,
                slots,
                positions,
            ), (slot, position)

        (_, _, _, _), (slots, positions) = lax.scan(
            choose_one,
            (grid, jnp.ones((3,), dtype=jnp.bool_), jnp.zeros((3,), dtype=jnp.int32), jnp.full((3,), -1, dtype=jnp.int32)),
            None,
            length=3,
        )
        return 0, slots, positions[0], positions[1], positions[2]

    return ppo_policy


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    policy = make_ppo_policy(__import__("pathlib").Path(args.checkpoint_dir))
    scores = simulate_games(jax.random.key(args.seed), args.games, policy)
    scores.block_until_ready()
    print(scores)
    print(f"mean={float(jnp.mean(scores)):.2f}")
