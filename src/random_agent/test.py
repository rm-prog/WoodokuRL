import time

import jax
import jax.numpy as jnp

from src.random_agent.random_agent import random_agent
from src.sim.simulation import simulate_games


N = 100
master_key = jax.random.key(0)
keys = jax.random.split(master_key, N)

random_games = lambda key: simulate_games(
    key,
    num_games=1,
    func=random_agent,
)

sum_of_averages = jnp.float32(0.0)
total_time = 0.0

for key in keys:
    start = time.perf_counter()
    scores = random_games(key).block_until_ready()
    elapsed = time.perf_counter() - start
    total_time += elapsed
    print(f"Time: {elapsed:.2f}s")
    print(scores)
    sum_of_averages += jnp.average(scores)

print("Average: ", sum_of_averages / N)
print("Total time: ", total_time)
