import jax
import jax.numpy as jnp

from src.config import MCTS_NODES

@jax.jit
def init_tree():

    return {
        "parent_id": -jnp.ones(MCTS_NODES, dtype=jnp.int32),
        "tiles_available": jnp.zeros((MCTS_NODES, 3), dtype=jnp.bool_),
        "action_from_parent": jnp.zeros(MCTS_NODES, dtype=jnp.int16),
        "children_id": -jnp.ones((MCTS_NODES, 2), dtype=jnp.int32),
        "visits": jnp.zeros(MCTS_NODES, dtype=jnp.int32),
        "value_sum": jnp.zeros(MCTS_NODES, dtype=jnp.float32),
        "depth": -jnp.ones(MCTS_NODES, dtype=jnp.int8), 
        "terminal": jnp.zeros(MCTS_NODES, dtype=jnp.bool_),
        "next_free": jnp.array(1, dtype=jnp.int32),
    }


@jax.jit
def q_value(tree, indices=None):
    values = tree["value_sum"]
    visits = tree["visits"]
    q = values / (visits + 1e-8)
    return q if indices is None else q[indices]


@jax.jit
def update(tree, indices, values, selected):
    increments = selected.astype(jnp.int32)
    tree["visits"] = tree["visits"].at[indices].add(increments)
    tree["value_sum"] = tree["value_sum"].at[indices].add(
        jnp.where(selected, values, 0.0)
    )
    return tree


@jax.jit
def update_node(tree, node_id, value, visit_increment=1):
    tree["visits"] = tree["visits"].at[node_id].add(visit_increment)
    tree["value_sum"] = tree["value_sum"].at[node_id].add(value)
    return tree

@jax.jit
def add_child(tree, parent_id, action, depth, child_id, tiles_available):
    tree["children_id"] = tree["children_id"].at[parent_id, 1].set(child_id)
    tree["parent_id"] = tree["parent_id"].at[child_id].set(parent_id)
    tree["action_from_parent"] = tree["action_from_parent"].at[child_id].set(
        jnp.asarray(action, dtype=jnp.int16)
    )
    tree["depth"] = tree["depth"].at[child_id].set(
        jnp.asarray(depth, dtype=jnp.int8)
    )
    tree["tiles_available"] = tree["tiles_available"].at[child_id].set(tiles_available)
    tree["next_free"] = tree["next_free"] + 1
    return tree
    