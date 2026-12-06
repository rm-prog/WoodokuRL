import jax
import jax.numpy as jnp
from src.config import BOX_SIZE

def zero_score(field):
    return 0

def empty_lines_score(field: jnp.array):
    row_empty = jnp.all(field == 0, axis=1)

    col_empty = jnp.all(field == 0, axis=0)

    boxes = jnp.array([
        field[i*BOX_SIZE:(i+1)*BOX_SIZE,
              j*BOX_SIZE:(j+1)*BOX_SIZE]
        for i in range(BOX_SIZE)
        for j in range(BOX_SIZE)
    ]).reshape(BOX_SIZE, BOX_SIZE, BOX_SIZE, BOX_SIZE)

    box_empty = jnp.all(boxes == 0, axis=(2, 3))

    return (
        jnp.sum(row_empty) +
        jnp.sum(col_empty) +
        jnp.sum(box_empty)
    )

@jax.jit
def largest_empty_rectangle_score(field: jnp.array):
    """Return the area of the largest axis-aligned rectangle of empty cells.

    For each row, treat it as the bottom of a rectangle and build a histogram
    of consecutive empty cells above it. Scanning every column interval then
    finds the largest rectangle in O(rows * cols**2), using JAX-compatible
    loops.
    """
    rows, cols = field.shape

    def scan_row(row, state):
        heights, largest_area = state
        heights = jnp.where(field[row] == 0, heights + 1, 0)

        def scan_start(start, current_largest):
            def scan_end(end, interval_state):
                min_height, best_area = interval_state
                min_height = jnp.minimum(min_height, heights[end])
                area = min_height * (end - start + 1)
                return min_height, jnp.maximum(best_area, area)

            _, current_largest = jax.lax.fori_loop(
                start,
                cols,
                scan_end,
                (jnp.int32(rows), current_largest),
            )
            return current_largest

        largest_area = jax.lax.fori_loop(0, cols, scan_start, largest_area)
        return heights, largest_area

    _, largest_area = jax.lax.fori_loop(
        0,
        rows,
        scan_row,
        (jnp.zeros((cols,), dtype=jnp.int32), jnp.int32(0)),
    )
    return largest_area