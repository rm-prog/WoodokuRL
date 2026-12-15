import jax
import jax.numpy as jnp

from src.env.actions import is_valid_placement_flat, step
from src.mcts.tree import add_child

@jax.jit
def expand(tree, idx, grid, tiles, key):

    def valid_tile_placement(grid, action):
        tile_idx = action // 81
        placement_idx = action % 81
        return (is_valid_placement_flat(grid, tiles[tile_idx], placement_idx) 
                & (tree["tiles_available"][idx][tile_idx] == True))

    def expand_and_choose(tree):
        def expand_node(new_tree, action):
            child_id = new_tree["next_free"]
            tile_idx = action // 81
            available_tiles = new_tree["tiles_available"][idx].at[tile_idx].set(False)
            new_tree = add_child(
                new_tree,
                idx,
                action,
                new_tree["depth"][idx] + 1,
                child_id,
                available_tiles,
            )
            return new_tree

        def process_action(new_tree, action):
            return jax.lax.cond(
                valid_tile_placement(grid, action),
                lambda current_tree: expand_node(current_tree, action),
                lambda current_tree: current_tree,
                new_tree,
            )

        actions = jnp.arange(243)
        start = tree["next_free"]
        tree["children_id"] = tree["children_id"].at[idx].set(
            jnp.array([start, -1], dtype=jnp.int32)
        )
        tree, _ = jax.lax.scan(
            lambda current_tree, action: (process_action(current_tree, action), None),
            tree,
            actions,
        )

        children_start = tree["children_id"][idx, 0]
        children_end = tree["children_id"][idx, 1]
        has_children = children_end >= children_start
        tree["children_id"] = tree["children_id"].at[idx].set(
            jnp.where(
                has_children,
                tree["children_id"][idx],
                jnp.array([-1, -1], dtype=jnp.int32),
            )
        )
        tree["terminal"] = tree["terminal"].at[idx].set(~has_children)

        def choose_child(_):
            num_children = children_end - children_start + 1
            offset = jax.random.randint(key, (), 0, num_children)
            return children_start + offset

        chosen_child = jax.lax.cond(
            has_children,
            choose_child,
            lambda _: idx,
            operand=None,
        )

        def child_found(_):
            chosen_action = tree["action_from_parent"][chosen_child]
            chosen_grid, _, reward = step(
                grid,
                tiles[chosen_action // 81],
                chosen_action % 81,
            )
            return tree, chosen_child, chosen_grid, reward

        def no_child_found(_):
            return tree, idx, grid, jnp.int32(0)

        return jax.lax.cond(
            has_children,
            child_found,
            no_child_found,
            operand=None,
        )

    def skip_expansion(tree):
        return tree, idx, grid, jnp.int32(0)

    already_expanded = tree["children_id"][idx, 0] >= 0
    has_tiles_left = jnp.any(tree["tiles_available"][idx])
    should_expand = ~already_expanded & ~tree["terminal"][idx] & has_tiles_left

    return jax.lax.cond(
        should_expand,
        expand_and_choose,
        skip_expansion,
        tree,
    )
    