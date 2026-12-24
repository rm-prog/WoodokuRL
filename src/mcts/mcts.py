import jax
import jax.numpy as jnp

from src.config import MCTS_ITERS, MCTS_ROLLOUTS, MCTS_ROLLOUT_DEPTH
from src.env.actions import clear_lines, step
from src.mcts.rollout import rollout
from src.mcts.selection import select
from src.mcts.expansion import expand
from src.mcts.tree import init_tree, add_child
from src.mcts.backprop import backprop

NUM_ROOT_TREES = 5


@jax.jit
def q_value(tree):
    return tree["value_sum"] / (tree["visits"] + 1e-8)


@jax.jit
def run_mcts(grid, root_tiles, tiles_available, key):
    def run_one_root(root_key):
        tree = init_tree()
        root = 0

        tree = add_child(tree, -1, -1, 0, root, tiles_available)
        tree["next_free"] = 1

        keys = jax.random.split(root_key, MCTS_ITERS)

        def body(tree, iteration_key):
            tree = mcts_iteration(tree, grid, root_tiles, iteration_key)
            return tree, None

        tree, _ = jax.lax.scan(body, tree, keys)

        depth_one = tree["depth"] == 1
        valid_action = depth_one & (tree["action_from_parent"] >= 0)
        action_indices = jnp.where(valid_action, tree["action_from_parent"], 0)

        visits = jnp.zeros(243, dtype=jnp.int32).at[action_indices].add(
            jnp.where(valid_action, tree["visits"], 0)
        )
        value_sum = jnp.zeros(243, dtype=jnp.float32).at[action_indices].add(
            jnp.where(valid_action, tree["value_sum"], 0.0)
        )
        return visits, value_sum

    root_keys = jax.random.split(key, NUM_ROOT_TREES)
    _, (visits_by_root, values_by_root) = jax.lax.scan(
        lambda carry, root_key: (carry, run_one_root(root_key)),
        jnp.int32(0),
        root_keys,
    )

    visits = jnp.sum(visits_by_root, axis=0)
    value_sum = jnp.sum(values_by_root, axis=0)
    aggregate_q = value_sum / (visits.astype(jnp.float32) + 1e-8)

    any_valid = jnp.any(visits > 0)
    best_action = jnp.argmax(jnp.where(visits > 0, aggregate_q, -jnp.inf)).astype(
        jnp.int16
    )

    return jax.lax.cond(
        any_valid,
        lambda _: best_action,
        lambda _: jnp.int16(-1),
        operand=None,
    )


@jax.jit
def mcts_iteration(tree, grid, root_tiles, key):
    idx, selected_grid, total_reward = select(tree, grid, root_tiles)
    expand_key, rollout_key = jax.random.split(key)
    tree, chosen_child, chosen_grid, reward = expand(tree, idx, selected_grid, root_tiles, expand_key)
    total_reward = total_reward + reward
    available_tiles = tree["tiles_available"][chosen_child]

    def rollout_fn(rollout_key):
        return rollout(chosen_grid, root_tiles, available_tiles, rollout_key, total_reward)
    
    rollout_keys = jax.random.split(rollout_key, 256)
    values = jax.vmap(rollout_fn)(rollout_keys)
    tree = backprop(tree, chosen_child, values.sum(), visit_increment=256)

    return tree


@jax.jit
def three_move_mcts(grid, tiles, key):

    available_tiles = jnp.ones(3, dtype=jnp.bool_)

    def one_mcts(grid, tiles, available_tiles, key):
        action = run_mcts(grid, tiles, available_tiles, key)

        def valid_path(_):
            tile_idx = action // 81
            position = action % 81
            new_grid, _, _ = step(grid, tiles[tile_idx], position)
            new_grid = clear_lines(new_grid)
            new_available_tiles = available_tiles.at[tile_idx].set(False)
            return new_grid, new_available_tiles, True

        def invalid_path(_):
            return grid, available_tiles, False

        grid, available_tiles, valid = jax.lax.cond(
            action >= 0,
            valid_path,
            invalid_path,
            operand=None
        )

        return grid, available_tiles, valid, action

    def body(carry, _):
        grid, available_tiles, key = carry
        key, subkey = jax.random.split(key)
        grid, available_tiles, valid, action = one_mcts(grid, tiles, available_tiles, subkey)
        return (grid, available_tiles, key), (valid, action)

    (final_grid, final_available_tiles, _), (validities, actions) = jax.lax.scan(
        body,
        (grid, available_tiles, key),
        length=3
    )

    def decode_action(action):
        def invalid_action(_):
            return jnp.int16(-1), jnp.int16(-1)
        tile_idx = action // 81
        position = action % 81
        return jax.lax.cond(
            action >= 0,
            lambda _: (tile_idx, position),
            invalid_action,
            operand=None
        )

    tile_indices, positions = jax.vmap(decode_action)(actions)
    a1, a2, a3 = positions

    return 0, tile_indices, a1, a2, a3
