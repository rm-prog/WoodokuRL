from functools import partial

import jax
import jax.numpy as jnp

from src.sim.simulation import simulate_games
from src.mcts.mctx_agent import (
    _legal_action_mask,
    mctx_woodoku_action,
    three_move_mctx,
)


def test_legal_mask_excludes_unavailable_tile_slots():
    grid = jnp.zeros((9, 9), dtype=jnp.int32)
    tiles = jnp.array([0, 0, 0], dtype=jnp.int32)
    available = jnp.array([True, False, True])

    legal = _legal_action_mask(grid, tiles, available)

    assert int(jnp.sum(legal)) == 2 * 81
    assert not bool(jnp.any(legal[81:162]))


def test_mctx_returns_a_legal_action():
    grid = jnp.zeros((9, 9), dtype=jnp.int32)
    tiles = jnp.array([0, 5, 11], dtype=jnp.int32)
    available = jnp.ones((3,), dtype=jnp.bool_)

    action = mctx_woodoku_action(
        grid,
        tiles,
        available,
        jax.random.key(0),
        num_simulations=4,
        num_rollouts=1,
        rollout_depth=1,
    )
    action.block_until_ready()

    assert 0 <= int(action) < 243
    assert bool(_legal_action_mask(grid, tiles, available)[action])


def test_mctx_stops_at_last_available_root_tile():
    grid = jnp.zeros((9, 9), dtype=jnp.int32)
    tiles = jnp.array([0, 5, 11], dtype=jnp.int32)
    available = jnp.array([False, True, False])

    action = mctx_woodoku_action(
        grid,
        tiles,
        available,
        jax.random.key(4),
        num_simulations=4,
        num_rollouts=1,
        rollout_depth=1,
    )
    action.block_until_ready()

    assert 0 <= int(action) < 243
    assert int(action) // 81 == 1


def test_mctx_returns_negative_one_when_no_move_is_legal():
    grid = jnp.ones((9, 9), dtype=jnp.int32)
    tiles = jnp.array([0, 5, 11], dtype=jnp.int32)
    available = jnp.ones((3,), dtype=jnp.bool_)

    action = mctx_woodoku_action(
        grid,
        tiles,
        available,
        jax.random.key(1),
        num_simulations=2,
        num_rollouts=1,
        rollout_depth=1,
    )
    action.block_until_ready()

    assert int(action) == -1


def test_three_move_wrapper_matches_simulation_policy_contract():
    grid = jnp.zeros((9, 9), dtype=jnp.int32)
    tiles = jnp.array([0, 0, 0], dtype=jnp.int32)

    result = three_move_mctx(
        grid,
        tiles,
        jax.random.key(2),
        num_simulations=2,
        num_rollouts=1,
        rollout_depth=1,
    )
    jax.block_until_ready(result)
    _, tile_slots, first, second, third = result
    actions = jnp.stack(
        (tile_slots[0] * 81 + first, tile_slots[1] * 81 + second, tile_slots[2] * 81 + third)
    )

    assert jnp.array_equal(jnp.sort(tile_slots), jnp.arange(3))
    assert bool(jnp.all((actions >= 0) & (actions < 243)))


def test_simulate_one_game_with_mctx_policy():
    mctx_policy = partial(
        three_move_mctx,
        num_simulations=4,
        num_rollouts=1,
        rollout_depth=1,
    )

    scores = simulate_games(
        jax.random.key(3),
        num_games=1,
        func=mctx_policy,
    )
    scores.block_until_ready()

    assert scores.shape == (1,)
    assert bool(scores[0] >= 0)
    print(f"Mctx one-game score: {int(scores[0])}")


def test_simulate_five_games_sequentially_with_mctx_policy():
    mctx_policy = partial(
        three_move_mctx,
        num_simulations=4,
        num_rollouts=1,
        rollout_depth=1,
    )

    game_keys = jax.random.split(jax.random.key(3), 5)
    scores = []

    for game_key in game_keys:
        score = simulate_games(
            game_key,
            num_games=1,
            func=mctx_policy,
        )
        score.block_until_ready()

        assert score.shape == (1,)
        assert bool(score[0] >= 0)
        score_value = int(score[0])
        scores.append(score_value)
        print(f"Mctx game score: {score_value}")

    assert len(scores) == 5