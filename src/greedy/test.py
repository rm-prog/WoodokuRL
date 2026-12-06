import jax
import jax.numpy as jnp
from functools import partial
import time

from src.sim.simulation import simulate_games
from src.greedy.score_func import largest_empty_rectangle_score
from src.greedy.greedy_agent import greedy_with_order

greedy_largest_rectangle_fn = partial(
	greedy_with_order,
	score_fn=largest_empty_rectangle_score,
)

N = 1
master_key = jax.random.key(0)
keys = jax.random.split(master_key, N)

greedy_rectangle_games = partial(
	simulate_games,
	num_games=1,
	func=greedy_largest_rectangle_fn,
)

sum_of_averages = 0
total_time = 0

for key in keys:
	start = time.perf_counter()
	scores = greedy_rectangle_games(key).block_until_ready()
	elapsed = time.perf_counter() - start
	total_time += elapsed
	print(f"Time: {elapsed:.2f}s")
	print(scores)
	sum_of_averages += jnp.average(scores)

print("Average: ", sum_of_averages / N)
print("Total time: ", total_time)