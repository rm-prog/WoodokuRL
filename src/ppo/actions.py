import jax
import jax.numpy as jnp

from src.config import BOX_SIZE, GRID_SIZE
from src.env.actions import clear_lines, place_tile
from src.greedy.score_func import empty_lines_score


@jax.jit
def step(grid: jnp.ndarray, tile_idx: jnp.ndarray, action: jnp.ndarray):
    """Place a tile and return the PPO clear and empty-unit rewards."""
    row = action // GRID_SIZE
    col = action % GRID_SIZE

    placed_grid, valid = place_tile(grid, tile_idx, row, col)
    cleared_grid = clear_lines(placed_grid)

    empty_before = empty_lines_score(grid)
    empty_after = empty_lines_score(cleared_grid)
    empty_units_lost = jnp.maximum(empty_before - empty_after, 0)
    keep_reward = 1.0 / (1.0 + empty_units_lost)

    row_full = jnp.all(placed_grid != 0, axis=1)
    col_full = jnp.all(placed_grid != 0, axis=0)

    boxes = jnp.array([
        placed_grid[i:i + BOX_SIZE, j:j + BOX_SIZE]
        for i in range(0, GRID_SIZE, BOX_SIZE)
        for j in range(0, GRID_SIZE, BOX_SIZE)
    ]).reshape(BOX_SIZE, BOX_SIZE, BOX_SIZE, BOX_SIZE)
    box_full = jnp.all(boxes != 0, axis=(2, 3))

    clear_reward = (
        jnp.sum(row_full) +
        jnp.sum(col_full) +
        jnp.sum(box_full)
    ) * 9

    return cleared_grid, valid, clear_reward + keep_reward
