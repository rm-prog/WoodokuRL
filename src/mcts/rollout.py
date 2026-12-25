from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

from src.config import MCTS_ROLLOUT_EPSILON
from src.env.actions import step
from src.greedy.score_func import empty_lines_score
from src.greedy.greedy_agent import greedy_action
from src.sim.simulation import generate_tiles
from src.env.tiles import SHIFTED_TILES, SHIFTED_TILES_VALID

@partial(jax.jit, static_argnames=("depth",))
def rollout(
    grid,
    root_tiles,
    available_tiles,
    key,
    previous_reward,
    depth=10,
    epsilon=MCTS_ROLLOUT_EPSILON,
):
    def rollout_from_available(current_grid, tiles, available_tiles, key):
        next_key, sample_key = jax.random.split(key)
        tile_slot, position, has_legal_move = sample_legal_move(
            current_grid, tiles, available_tiles, sample_key, epsilon
        )

        def no_legal_move(_):
            return (
                current_grid,
                available_tiles,
                next_key,
                jnp.bool_(False),
                jnp.float32(0.0),
            )

        def legal_move(_):
            new_grid, valid, reward = step(
                current_grid, tiles[tile_slot], position
            )
            new_available_tiles = available_tiles.at[tile_slot].set(False)
            return (
                jnp.where(valid, new_grid, current_grid),
                new_available_tiles,
                next_key,
                valid,
                reward.astype(jnp.float32) * valid,
            )

        return lax.cond(
            has_legal_move, legal_move, no_legal_move, operand=None
        )

    def rollout_from_random(current_grid, key):
        next_key, tiles_key = jax.random.split(key)
        tiles = generate_tiles(tiles_key, current_grid)
        available = jnp.ones(3, dtype=jnp.bool_)
        return rollout_from_available(current_grid, tiles, available, next_key)

    def body(carry, _):
        grid, available, key, active, score = carry

        def do_move(_):
            def use_root_tiles(_):
                return rollout_from_available(grid, root_tiles, available, key)

            def draw_new_tiles(_):
                return rollout_from_random(grid, key)

            new_grid, new_available, new_key, has_move, reward = lax.cond(
                jnp.any(available),
                use_root_tiles,
                draw_new_tiles,
                operand=None,
            )
            return (
                new_grid,
                new_available,
                new_key,
                has_move,
                score + reward,
            )

        def stay_inactive(_):
            return carry

        new_carry = lax.cond(active, do_move, stay_inactive, operand=None)
        return new_carry, None

    (final_grid, _, _, completed, rollout_score), _ = lax.scan(
        body,
        (grid, available_tiles, key, jnp.bool_(True), jnp.float32(0.0)),
        xs=None,
        length=depth,
    )

    total_score = previous_reward + rollout_score + empty_lines_score(final_grid)
    return jnp.where(completed, total_score, 0).astype(jnp.float32)


def sample_legal_move(
    grid, tiles, available_tiles, key, epsilon=MCTS_ROLLOUT_EPSILON
):
    # tiles: three tile IDs; available_tiles: bool mask of shape (3,)
    shifted = SHIFTED_TILES[tiles]  # (3, 9, 9, 9, 9)

    overlaps = jnp.einsum(
        "trcij,ij->trc",
        shifted,
        grid,
    )  # (3, 9, 9)

    legal = (
        (overlaps == 0)
        & SHIFTED_TILES_VALID[tiles]
        & available_tiles[:, None, None]
    ).reshape(-1)  # (3 * 81,)

    legal_count = jnp.sum(legal)
    legal_indices = jnp.nonzero(legal, size=243, fill_value=0)[0]

    choice_key, mode_key = jax.random.split(key)

    def random_move(_):
        choice = jax.random.randint(choice_key, (), 0, legal_count)
        flat_index = legal_indices[choice]
        tile_slot = flat_index // 81
        position = flat_index % 81
        return tile_slot, position, jnp.bool_(True)

    def guided_move(_):
        return greedy_action(grid, tiles, available_tiles)

    def choose_move(_):
        use_random = jax.random.uniform(mode_key) < jnp.clip(epsilon, 0.0, 1.0)
        return lax.cond(use_random, random_move, guided_move, operand=None)

    def no_legal_move(_):
        return (
            jnp.int32(-1),
            jnp.int32(-1),
            jnp.bool_(False),
        )

    return lax.cond(
        legal_count > 0, choose_move, no_legal_move, operand=None
    )
