import jax
import jax.numpy as jnp

from src.greedy.score_func import empty_lines_score
from src.mcts.rollout import rollout


def _board_with_one_empty_row():
    board = jnp.ones((9, 9), dtype=jnp.int32)
    return board.at[0, :].set(0)


def test_rollout_returns_empty_lines_heuristic_at_horizon():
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

    assert float(value) == float(empty_lines_score(board)) == 1.0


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
