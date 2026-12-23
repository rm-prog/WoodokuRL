from functools import partial
import time

import jax

from src.mcts.mcts import three_move_mcts
from src.sim.simulation import simulate_games


def main():
    key = jax.random.key(0)
    simulate_one_game = partial(simulate_games, num_games=1, func=three_move_mcts)

    start = time.perf_counter()
    warmup_scores = simulate_one_game(key)
    warmup_scores.block_until_ready()
    elapsed_warmup = time.perf_counter() - start
    print(f"Warmup game score: {warmup_scores[0]}")
    print(f"Elapsed time for warmup game: {elapsed_warmup:.2f}s")

    num_iterations = 1
    start = time.perf_counter()
    for iteration in range(num_iterations):
        key, game_key = jax.random.split(key)
        scores = simulate_one_game(game_key)
        scores.block_until_ready()
        print(f"Game {iteration + 1}: {scores[0]}")

    elapsed = time.perf_counter() - start

    print(f"Elapsed time for {num_iterations} games (after warmup): {elapsed:.2f}s")


if __name__ == "__main__":
    main()
