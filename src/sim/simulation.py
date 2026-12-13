from functools import partial
import jax
import jax.numpy as jnp
from jax import lax
from src.env.tiles import TILES, SHIFTED_TILES, SHIFTED_TILES_VALID
from src.env.actions import step, has_valid_placements

@partial(jax.jit, static_argnames=["func", "num_games"])
def simulate_games(key, num_games, func):
    def play_step(carry):
        grid, key, score, alive = carry
        key, tile_key, decision_key = jax.random.split(key, 3)
        tiles = generate_tiles(tile_key, grid)

        def do_step(_):
            moves = func(grid, tiles, decision_key)
            _, perm, a1, a2, a3 = moves
            tiles_ordered = jnp.take(tiles, perm, axis=0)
            actions = jnp.array([a1, a2, a3])

            def apply_move(carry, x):
                _,_, alive = carry
                def illegal_move(carry):
                    grid, score, alive = carry
                    alive = jnp.bool_(False)
                    return (grid, score, alive), None

                def valid_move(carry):
                    grid, score, alive = carry
                    tile, action = x
                    new_grid, valid, reward = step(grid, tile, action)
                    score = score + reward * valid
                    alive = alive & valid
                    grid = jnp.where(valid, new_grid, grid)
                    return (grid, score, alive), None

                return lax.cond(
                    alive & (x[1] >= 0),
                    valid_move,
                    illegal_move,
                    operand=carry
                )

            return lax.scan(
                apply_move,
                (grid, score, alive),
                (tiles_ordered, actions)
            )[0]

        def skip_step(_):
            return grid, score, alive

        grid, score, alive = lax.cond(
            alive,
            do_step,
            skip_step,
            operand=None
        )
        return (grid, key, score, alive)

    def run_one(key):
        grid = jnp.zeros((9, 9), dtype=jnp.int32)
        score = jnp.float32(0)
        alive = jnp.bool_(True)

        def cond_fn(carry):
            _, _, _, alive = carry
            return alive

        def body_fn(carry):
            return play_step(carry)

        grid, key, score, alive = lax.while_loop(
            cond_fn,
            body_fn,
            (grid, key, score, alive)
        )

        return score

    keys = jax.random.split(key, num_games)
    scores = jax.vmap(run_one)(keys)
    return scores

@jax.jit
def all_tiles_valid_mask(field):
    """For every tile (original TILES order), does it have >=1 legal placement
    on `field`? One einsum over all (tile, row, col) at once."""
    overlap = jnp.einsum('trcij,ij->trc', SHIFTED_TILES, field)   # (T, 9, 9)
    legal = (overlap == 0) & SHIFTED_TILES_VALID                   # (T, 9, 9)
    return jnp.any(legal, axis=(1, 2))                              # (T,)


# @jax.jit
# def generate_tiles(key, field):
#     key, subkey = jax.random.split(key)
#     perm = jax.random.permutation(subkey, TILES.shape[0])

#     tile_has_valid = all_tiles_valid_mask(field)   # (T,), original tile order
#     valids = tile_has_valid[perm]                   # reordered to match shuffle
#     has_any = jnp.any(valids)

#     def pick(_):
#         idx = jnp.argmax(valids.astype(jnp.int32))
#         first_idx = perm[idx]
#         k1, k2 = jax.random.split(key)
#         r1 = jax.random.randint(k1, (), 0, TILES.shape[0])
#         r2 = jax.random.randint(k2, (), 0, TILES.shape[0])
#         return jnp.stack([first_idx, r1, r2])

#     def fallback(_):
#         k0, k1, k2 = jax.random.split(key, 3)
#         r1 = jax.random.randint(k0, (), 0, TILES.shape[0])
#         r2 = jax.random.randint(k1, (), 0, TILES.shape[0])
#         r3 = jax.random.randint(k2, (), 0, TILES.shape[0])
#         return jnp.stack([r1, r2, r3])

#     return lax.cond(has_any, pick, fallback, operand=None)

@jax.jit
def generate_tiles(key, field):
    def condition(carry):
        _, _, has_playable = carry
        return ~has_playable

    def generate_candidate(carry):
        key, _, _ = carry
        key, batch_key = jax.random.split(key)

        batch = jax.random.randint(
            batch_key,
            (3,),
            0,
            TILES.shape[0],
        )

        shifted = SHIFTED_TILES[batch]
        overlaps = jnp.einsum(
            "trcij,ij->trc",
            shifted,
            field,
        )

        legal = (
            (overlaps == 0)
            & SHIFTED_TILES_VALID[batch]
        )

        tile_is_playable = jnp.any(
            legal,
            axis=(1, 2),
        )

        has_playable = jnp.any(tile_is_playable)
        return key, batch, has_playable

    _, batch, _ = lax.while_loop(
        condition,
        generate_candidate,
        (
            key,
            jnp.zeros((3,), dtype=jnp.int32),
            jnp.bool_(False),
        ),
    )

    # Keep the existing invariant: the first tile is guaranteed playable.
    # Shifted tiles for batch are (3, 9, 9, 9, 9).
    shifted = SHIFTED_TILES[batch]
    overlaps = jnp.einsum(
        "trcij,ij->trc",
        shifted,
        field,
    )
    tile_is_playable = jnp.any(
        (overlaps == 0) & SHIFTED_TILES_VALID[batch],
        axis=(1, 2),
    )

    playable_positions = jnp.where(
        tile_is_playable,
        jnp.arange(3),
        jnp.int32(3),
    )
    playable_position = jnp.argmin(playable_positions)

    first_tile = batch[playable_position]

    result = batch.at[0].set(first_tile)
    return result