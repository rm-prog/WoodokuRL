import jax

from src.mcts.policy import random_policy


@jax.jit
def random_agent(grid, tiles, key):
    perm, a1, a2, a3, _, _ = random_policy(grid, tiles, key)
    return 0, perm, a1, a2, a3
    