import jax
import jax.numpy as jnp

from src.greedy.score_func import empty_lines_score
from src.greedy.greedy_agent import greedy_action
from src.env.actions import step
from src.mcts.rollout import rollout, sample_legal_move


def _board_with_one_empty_row():
    board = jnp.ones((9, 9), dtype=jnp.int32)
    return board.at[0, :].set(0)


def test_rollout_adds_prior_score_to_heuristic_at_horizon():
    board = _board_with_one_empty_row()
    tiles = jnp.array([0, 5, 11], dtype=jnp.int32)

    value = rollout(
        board,
        tiles,
        jnp.ones((3,), dtype=jnp.bool_),
        jax.random.key(0),
        jnp.float32(123.0),
        depth=0,
    )

    assert float(value) == float(empty_lines_score(board)) + 123.0


def test_rollout_adds_ingame_move_reward_and_heuristic():
    board = jnp.zeros((9, 9), dtype=jnp.int32)
    tiles = jnp.array([0, 0, 0], dtype=jnp.int32)
    available = jnp.ones((3,), dtype=jnp.bool_)
    tile_slot, position, has_move = greedy_action(board, tiles, available)
    next_grid, valid, move_reward = step(board, tiles[tile_slot], position)

    value = rollout(
        board,
        tiles,
        available,
        jax.random.key(5),
        jnp.float32(12.0),
        depth=1,
        epsilon=0.0,
    )

    expected = 12.0 + float(move_reward) + float(empty_lines_score(next_grid))
    assert bool(has_move & valid)
    assert float(value) == expected


def test_rollout_that_runs_out_of_legal_moves_scores_zero():
    board = _board_with_one_empty_row()
    # These tiles are at least three rows tall, so none fits into the lone
    # empty row and the rollout terminates before reaching its horizon.
    tiles = jnp.array([6, 19, 34], dtype=jnp.int32)

    value = rollout(
        board,
        tiles,
        jnp.ones((3,), dtype=jnp.bool_),
        jax.random.key(1),
        jnp.float32(123.0),
        depth=1,
    )

    assert float(empty_lines_score(board)) == 1.0
    assert float(value) == 0.0


def test_epsilon_zero_uses_empty_lines_greedy_move():
    board = jnp.zeros((9, 9), dtype=jnp.int32)
    tiles = jnp.array([0, 0, 0], dtype=jnp.int32)
    available = jnp.ones((3,), dtype=jnp.bool_)

    expected = greedy_action(board, tiles, available)
    selected = sample_legal_move(
        board, tiles, available, jax.random.key(2), epsilon=0.0
    )

    assert bool(expected[2])
    assert tuple(map(int, selected)) == tuple(map(int, expected))


def test_epsilon_one_returns_a_legal_random_move():
    board = jnp.zeros((9, 9), dtype=jnp.int32)
    tiles = jnp.array([0, 5, 11], dtype=jnp.int32)
    available = jnp.array([False, True, False])

    tile_slot, position, has_move = sample_legal_move(
        board, tiles, available, jax.random.key(3), epsilon=1.0
    )

    assert bool(has_move)
    assert int(tile_slot) == 1
    assert 0 <= int(position) < 81
