"""Benchmark the current rejection sampler against the previous deterministic sampler.

Run from the ``woodoku`` directory, for example:
    python benchmark_generate_tiles.py
    python benchmark_generate_tiles.py --batch-sizes 1 32 128 512 --repeats 25

Select a JAX GPU before startup when needed, e.g.:
    JAX_PLATFORM_NAME=gpu python benchmark_generate_tiles.py

The benchmark uses variable boards at each requested occupancy. Every board has
at least one empty cell, so the 1x1 tile is guaranteed to be playable and both
samplers' termination/validity assumptions hold.
"""

from __future__ import annotations

import argparse
import statistics
import time

import jax
import jax.numpy as jnp
from jax import lax

from src.env.tiles import SHIFTED_TILES, SHIFTED_TILES_VALID, TILES


@jax.jit
def all_tiles_valid_mask(field):
    """Whether each tile type has at least one valid placement on one board."""
    overlaps = jnp.einsum("trcij,ij->trc", SHIFTED_TILES, field)
    legal = (overlaps == 0) & SHIFTED_TILES_VALID
    return jnp.any(legal, axis=(1, 2))


@jax.jit
def generate_tiles_deterministic(key, field):
    """Previous implementation: check validity for the complete tile set."""
    key, perm_key = jax.random.split(key)
    perm = jax.random.permutation(perm_key, TILES.shape[0])
    valids = all_tiles_valid_mask(field)[perm]

    def choose_playable(_):
        first_tile = perm[jnp.argmax(valids.astype(jnp.int32))]
        k1, k2 = jax.random.split(key)
        other_tiles = jnp.stack((
            jax.random.randint(k1, (), 0, TILES.shape[0]),
            jax.random.randint(k2, (), 0, TILES.shape[0]),
        ))
        return jnp.concatenate((first_tile[None], other_tiles))

    def fallback(_):
        k1, k2, k3 = jax.random.split(key, 3)
        return jnp.stack((
            jax.random.randint(k1, (), 0, TILES.shape[0]),
            jax.random.randint(k2, (), 0, TILES.shape[0]),
            jax.random.randint(k3, (), 0, TILES.shape[0]),
        ))

    return lax.cond(jnp.any(valids), choose_playable, fallback, operand=None)


@jax.jit
def generate_tiles_rejection(key, field):
    """Current implementation: sample triplets until at least one tile fits."""

    def condition(carry):
        return ~carry[2]

    def generate_candidate(carry):
        key, _, _ = carry
        key, batch_key = jax.random.split(key)
        batch = jax.random.randint(batch_key, (3,), 0, TILES.shape[0])
        shifted = SHIFTED_TILES[batch]
        overlaps = jnp.einsum("trcij,ij->trc", shifted, field)
        legal = (overlaps == 0) & SHIFTED_TILES_VALID[batch]
        has_playable = jnp.any(legal)
        return key, batch, has_playable

    _, batch, _ = lax.while_loop(
        condition,
        generate_candidate,
        (key, jnp.zeros((3,), dtype=jnp.int32), jnp.bool_(False)),
    )

    # Preserve the generator contract: tile 0 in the returned batch is playable.
    shifted = SHIFTED_TILES[batch]
    overlaps = jnp.einsum("trcij,ij->trc", shifted, field)
    tile_is_playable = jnp.any(
        (overlaps == 0) & SHIFTED_TILES_VALID[batch],
        axis=(1, 2),
    )
    playable_position = jnp.argmin(
        jnp.where(tile_is_playable, jnp.arange(3), 3)
    )
    return batch.at[0].set(batch[playable_position])


batched_deterministic = jax.jit(
    jax.vmap(generate_tiles_deterministic, in_axes=(0, 0))
)
batched_rejection = jax.jit(
    jax.vmap(generate_tiles_rejection, in_axes=(0, 0))
)


def make_boards(key, batch_size: int, density: float):
    """Create varied boards and reserve one empty cell to ensure playability."""
    boards = (
        jax.random.uniform(key, (batch_size, 9, 9)) < density
    ).astype(jnp.int32)
    return boards.at[:, 0, 0].set(0)


def summarize_us(samples_ns: list[int], batch_size: int) -> tuple[float, float, float]:
    per_board_us = [sample / batch_size / 1_000 for sample in samples_ns]
    return (
        statistics.median(per_board_us),
        min(per_board_us),
        max(per_board_us),
    )


def benchmark(batch_size: int, density: float, repeats: int, seed: int):
    key = jax.random.key(seed + int(density * 10_000) + batch_size)
    key_boards, key_samples = jax.random.split(key)
    boards = make_boards(key_boards, batch_size, density)
    sample_keys = jax.random.split(key_samples, batch_size)

    # Compile/warm both implementations before measuring, and synchronize.
    deterministic_result = batched_deterministic(sample_keys, boards)
    rejection_result = batched_rejection(sample_keys, boards)
    deterministic_result.block_until_ready()
    rejection_result.block_until_ready()

    # Correctness check: all outputs are valid tile IDs and the first tile fits.
    all_playable = jax.jit(jax.vmap(all_tiles_valid_mask))
    tile_validity = all_playable(boards)
    deterministic_ok = jnp.all(tile_validity[jnp.arange(batch_size), deterministic_result[:, 0]])
    rejection_ok = jnp.all(tile_validity[jnp.arange(batch_size), rejection_result[:, 0]])
    ids_ok = jnp.all((deterministic_result >= 0) & (deterministic_result < TILES.shape[0]))
    ids_ok &= jnp.all((rejection_result >= 0) & (rejection_result < TILES.shape[0]))
    if not bool(deterministic_ok & rejection_ok & ids_ok):
        raise AssertionError("A generator returned invalid tile IDs or a non-playable first tile")

    times = {"deterministic": [], "rejection": []}
    for repetition in range(repeats):
        # Alternate order to reduce systematic bias from clock/load drift.
        order = ("deterministic", "rejection") if repetition % 2 == 0 else ("rejection", "deterministic")
        for name in order:
            function = batched_deterministic if name == "deterministic" else batched_rejection
            start = time.perf_counter_ns()
            function(sample_keys, boards).block_until_ready()
            times[name].append(time.perf_counter_ns() - start)

    det = summarize_us(times["deterministic"], batch_size)
    rej = summarize_us(times["rejection"], batch_size)
    return det, rej


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32, 128, 512])
    parser.add_argument("--densities", nargs="+", type=float, default=[0.15, 0.35, 0.55, 0.70, 0.85])
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if any(size < 1 for size in args.batch_sizes):
        parser.error("batch sizes must be positive")
    if any(not 0 <= density < 1 for density in args.densities):
        parser.error("densities must be in [0, 1)")

    # Initialize JAX before reporting the active backend/device.
    print(f"JAX: {jax.__version__}; backend: {jax.default_backend()}; devices: {jax.devices()}")
    print(f"Tile types: {TILES.shape[0]}; repeats: {args.repeats}")
    print("Times are median microseconds per board; ranges show min–max across repeats.")
    print()

    for density in args.densities:
        for batch_size in args.batch_sizes:
            det, rej = benchmark(batch_size, density, args.repeats, args.seed)
            ratio = det[0] / rej[0]
            result = "rejection faster" if ratio > 1 else "deterministic faster"
            print(
                f"density={density:>4.0%} batch={batch_size:>4} | "
                f"deterministic {det[0]:8.3f} us [{det[1]:.3f}, {det[2]:.3f}] | "
                f"rejection {rej[0]:8.3f} us [{rej[1]:.3f}, {rej[2]:.3f}] | "
                f"det/rej={ratio:.2f}x ({result})"
            )


if __name__ == "__main__":
    main()
