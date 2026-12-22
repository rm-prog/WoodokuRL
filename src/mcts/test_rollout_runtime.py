"""GPU benchmark comparing one rollout with five vmapped rollouts.

Run with ``pytest -s src/mcts/test_rollout_runtime.py`` to display timings.
The benchmark is skipped when JAX has no GPU backend available.
"""

from statistics import median
import time

import jax
import jax.numpy as jnp
import pytest

from src.mcts.rollout import rollout


ROLLOUTS_PER_BATCH = 5
TIMING_REPETITIONS = 20


def _gpu_device():
    try:
        devices = jax.devices("gpu")
    except RuntimeError as error:
        pytest.skip(f"JAX GPU backend is unavailable: {error}")

    if not devices:
        pytest.skip("No JAX GPU device is available")

    return devices[0]


def _median_runtime_seconds(function, repetitions):
    durations = []
    for _ in range(repetitions):
        start = time.perf_counter()
        result = function()
        result.block_until_ready()
        durations.append(time.perf_counter() - start)
    return median(durations)


def test_one_vs_five_vmapped_rollouts_on_gpu():
    device = _gpu_device()

    grid = jax.device_put(jnp.zeros((9, 9), dtype=jnp.int32), device)
    root_tiles = jax.device_put(jnp.array([0, 5, 11], dtype=jnp.int32), device)
    available_tiles = jax.device_put(jnp.ones((3,), dtype=jnp.bool_), device)
    previous_reward = jax.device_put(jnp.float32(0), device)
    keys = jax.device_put(
        jax.random.split(jax.random.key(42), ROLLOUTS_PER_BATCH), device
    )

    single_rollout = jax.jit(
        lambda key: rollout(
            grid, root_tiles, available_tiles, key, previous_reward
        )
    )
    five_vmapped_rollouts = jax.jit(
        jax.vmap(
            lambda key: rollout(
                grid, root_tiles, available_tiles, key, previous_reward
            )
        )
    )

    # Compile both paths and synchronize before collecting timings.
    single_result = single_rollout(keys[0])
    batch_result = five_vmapped_rollouts(keys)
    single_result.block_until_ready()
    batch_result.block_until_ready()

    single_seconds = _median_runtime_seconds(
        lambda: single_rollout(keys[0]), TIMING_REPETITIONS
    )
    batch_seconds = _median_runtime_seconds(
        lambda: five_vmapped_rollouts(keys), TIMING_REPETITIONS
    )

    assert single_result.shape == ()
    assert batch_result.shape == (ROLLOUTS_PER_BATCH,)

    serial_five_estimate = single_seconds * ROLLOUTS_PER_BATCH
    print(f"GPU: {device}")
    print(f"One rollout: {single_seconds * 1_000:.3f} ms")
    print(f"Five vmapped rollouts: {batch_seconds * 1_000:.3f} ms total")
    print(f"Five vmapped rollouts: {batch_seconds * 1_000 / ROLLOUTS_PER_BATCH:.3f} ms/rollout")
    print(
        "Estimated speedup vs. five serial rollouts: "
        f"{serial_five_estimate / batch_seconds:.2f}x"
    )