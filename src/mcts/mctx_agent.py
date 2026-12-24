"""Mctx adapter for the Woodoku placement environment.

Each action selects one of the three tile slots and one of the 81 board
positions. The search is limited to the current hand; the existing rollout
function estimates the value beyond that hand.
"""

from functools import partial

import jax
import jax.numpy as jnp
import mctx

from src.config import MCTS_ITERS, MCTS_ROLLOUT_DEPTH, MCTS_ROLLOUTS
from src.env.actions import step
from src.env.tiles import SHIFTED_TILES, SHIFTED_TILES_VALID
from src.mcts.rollout import rollout

NUM_TILE_SLOTS = 3
POSITIONS_PER_TILE = 81
NUM_WOODOKU_ACTIONS = NUM_TILE_SLOTS * POSITIONS_PER_TILE
NUM_ROOT_TREES = 5

@jax.jit
def _legal_action_mask(grid, tiles, available_tiles):
    """Returns a flat 243-element mask for legal slot/placement pairs."""
    shifted_tiles = SHIFTED_TILES[tiles]
    overlaps = jnp.einsum("trcij,ij->trc", shifted_tiles, grid)
    legal = (
        (overlaps == 0)
        & SHIFTED_TILES_VALID[tiles]
        & available_tiles[:, None, None]
    )
    return legal.reshape((NUM_WOODOKU_ACTIONS,))

@jax.jit
def _masked_puct_action(key, tree, node_index, legal_actions, exploration):
    """PUCT selection that masks legality at both root and interior nodes."""
    prior_logits = tree.children_prior_logits[node_index]
    any_legal = jnp.any(legal_actions)
    safe_logits = jnp.where(legal_actions, prior_logits, -jnp.inf)
    safe_logits = jnp.where(any_legal, safe_logits, jnp.zeros_like(safe_logits))
    priors = jax.nn.softmax(safe_logits)
    priors = jnp.where(legal_actions, priors, 0.0)

    child_visits = tree.children_visits[node_index]
    q_values = mctx.qtransform_by_parent_and_siblings(tree, node_index)
    parent_visits = tree.node_visits[node_index].astype(jnp.float32)
    exploration_bonus = (
        exploration
        * priors
        * jnp.sqrt(parent_visits + 1.0)
        / (child_visits.astype(jnp.float32) + 1.0)
    )
    tie_break = 1e-7 * jax.random.uniform(key, (NUM_WOODOKU_ACTIONS,))
    scores = jnp.where(legal_actions, q_values + exploration_bonus + tie_break, -jnp.inf)
    selected = jnp.argmax(scores).astype(jnp.int32)
    return jnp.where(any_legal, selected, jnp.int32(0))


def _make_recurrent_fn(num_rollouts, rollout_depth):
    def transition_one(key, action, grid, tiles, available_tiles):
        legal_actions = _legal_action_mask(grid, tiles, available_tiles)
        is_legal = legal_actions[action]

        def apply_move(_):
            tile_slot = action // POSITIONS_PER_TILE
            position = action % POSITIONS_PER_TILE
            next_grid, _, reward = step(grid, tiles[tile_slot], position)
            next_available = available_tiles.at[tile_slot].set(False)
            return next_grid, next_available, reward.astype(jnp.float32)

        def keep_state(_):
            return grid, available_tiles, jnp.float32(0.0)

        next_grid, next_available, reward = jax.lax.cond(
            is_legal, apply_move, keep_state, operand=None
        )
        next_legal_actions = _legal_action_mask(
            next_grid, tiles, next_available
        )

        def estimate_value(_):
            rollout_keys = jax.random.split(key, num_rollouts)
            returns = jax.vmap(
                lambda rollout_key: rollout(
                    next_grid,
                    tiles,
                    next_available,
                    rollout_key,
                    jnp.float32(0.0),
                    depth=rollout_depth,
                )
            )(rollout_keys)
            return jnp.mean(returns)

        value = jax.lax.cond(
            is_legal,
            estimate_value,
            lambda _: jnp.float32(0.0),
            operand=None,
        )
        recurrent_output = mctx.RecurrentFnOutput(
            reward=reward,
            discount=is_legal.astype(jnp.float32),
            prior_logits=jnp.where(
                next_legal_actions, 0.0, -jnp.inf
            ),
            value=value,
        )
        next_embedding = (
            next_grid,
            tiles,
            next_available,
            next_legal_actions,
        )
        return recurrent_output, next_embedding

    def recurrent_fn(params, rng_key, actions, embedding):
        del params
        grids, tiles, available_tiles, _ = embedding
        batch_keys = jax.random.split(rng_key, actions.shape[0])
        return jax.vmap(transition_one)(
            batch_keys, actions, grids, tiles, available_tiles
        )

    return recurrent_fn


@partial(
    jax.jit,
    static_argnames=(
        "num_simulations",
        "num_rollouts",
        "rollout_depth",
        "exploration",
    ),
)
def mctx_woodoku_action(
    grid,
    tiles,
    available_tiles,
    key,
    num_simulations=MCTS_ITERS,
    num_rollouts=MCTS_ROLLOUTS,
    rollout_depth=MCTS_ROLLOUT_DEPTH,
    exploration=50,
):
    """Runs Mctx on one Woodoku state and returns a slot/position action.

    Five independent MCTX root trees are run in the same batched search and
    their root visit counts are summed before choosing the final action.

    Args:
        grid: Integer board with shape ``(9, 9)``.
        tiles: Tile IDs for the current hand, shape ``(3,)``.
        available_tiles: Boolean mask of unused hand slots, shape ``(3,)``.
        key: JAX PRNG key.
        num_simulations: Number of Mctx tree simulations.
        num_rollouts: Number of rollout estimates per expanded node.
        rollout_depth: Number of moves in each rollout estimate.
        exploration: PUCT exploration coefficient.

    Returns:
        A scalar action in ``[0, 243)`` encoded as ``slot * 81 + position``;
        returns ``-1`` when the current hand has no legal placement.
    """
    legal_actions = _legal_action_mask(grid, tiles, available_tiles)
    invalid_actions = jnp.broadcast_to(
        (~legal_actions)[None, :],
        (NUM_ROOT_TREES, NUM_WOODOKU_ACTIONS),
    )
    prior_logits = jnp.broadcast_to(
        jnp.where(legal_actions, 0.0, -jnp.inf)[None, :],
        (NUM_ROOT_TREES, NUM_WOODOKU_ACTIONS),
    )
    embedding = (
        jnp.broadcast_to(grid[None, ...], (NUM_ROOT_TREES, 9, 9)),
        jnp.broadcast_to(tiles[None, ...], (NUM_ROOT_TREES, 3)),
        jnp.broadcast_to(
            available_tiles[None, ...], (NUM_ROOT_TREES, 3)
        ),
        jnp.broadcast_to(
            legal_actions[None, ...],
            (NUM_ROOT_TREES, NUM_WOODOKU_ACTIONS),
        ),
    )
    root = mctx.RootFnOutput(
        prior_logits=prior_logits,
        value=jnp.zeros((NUM_ROOT_TREES,), dtype=jnp.float32),
        embedding=embedding,
    )
    recurrent_fn = _make_recurrent_fn(num_rollouts, rollout_depth)
    max_depth = jnp.sum(available_tiles.astype(jnp.int32))

    def search(_):
        def root_action_selection_fn(rng_key, tree, node_index):
            valid = ~tree.root_invalid_actions
            return _masked_puct_action(
                rng_key, tree, node_index, valid, exploration
            )

        def interior_action_selection_fn(rng_key, tree, node_index, depth):
            del depth
            valid = tree.embeddings[3][node_index]
            return _masked_puct_action(
                rng_key, tree, node_index, valid, exploration
            )

        tree = mctx.search(
            params=None,
            rng_key=key,
            root=root,
            recurrent_fn=recurrent_fn,
            root_action_selection_fn=root_action_selection_fn,
            interior_action_selection_fn=interior_action_selection_fn,
            num_simulations=num_simulations,
            max_depth=max_depth,
            invalid_actions=invalid_actions,
        )
        root_visits = jnp.sum(tree.children_visits[:, 0, :], axis=0)
        return jnp.argmax(jnp.where(legal_actions, root_visits, -1)).astype(
            jnp.int32
        )

    return jax.lax.cond(
        jnp.any(legal_actions),
        search,
        lambda _: jnp.int32(-1),
        operand=None,
    )


@partial(
    jax.jit,
    static_argnames=(
        "num_simulations",
        "num_rollouts",
        "rollout_depth",
        "exploration",
    ),
)
def three_move_mctx(
    grid,
    tiles,
    key,
    num_simulations=MCTS_ITERS,
    num_rollouts=MCTS_ROLLOUTS,
    rollout_depth=MCTS_ROLLOUT_DEPTH,
    exploration=50,
):
    """Mctx-backed replacement for ``three_move_mcts`` with the same output."""
    initial_available = jnp.ones((NUM_TILE_SLOTS,), dtype=jnp.bool_)

    def choose_and_apply(carry, _):
        current_grid, available_tiles, current_key = carry
        current_key, action_key = jax.random.split(current_key)
        action = mctx_woodoku_action(
            current_grid,
            tiles,
            available_tiles,
            action_key,
            num_simulations=num_simulations,
            num_rollouts=num_rollouts,
            rollout_depth=rollout_depth,
            exploration=exploration,
        )

        def apply(_):
            tile_slot = action // POSITIONS_PER_TILE
            position = action % POSITIONS_PER_TILE
            next_grid, valid, _ = step(
                current_grid, tiles[tile_slot], position
            )
            next_available = available_tiles.at[tile_slot].set(False)
            return (
                jnp.where(valid, next_grid, current_grid),
                jnp.where(valid, next_available, available_tiles),
                jnp.where(valid, action, jnp.int32(-1)),
            )

        next_grid, next_available, recorded_action = jax.lax.cond(
            action >= 0,
            apply,
            lambda _: (current_grid, available_tiles, jnp.int32(-1)),
            operand=None,
        )
        return (next_grid, next_available, current_key), recorded_action

    (_, _, _), actions = jax.lax.scan(
        choose_and_apply,
        (grid, initial_available, key),
        xs=None,
        length=NUM_TILE_SLOTS,
    )
    tile_slots = jnp.where(actions >= 0, actions // POSITIONS_PER_TILE, -1)
    positions = jnp.where(actions >= 0, actions % POSITIONS_PER_TILE, -1)
    return jnp.int32(0), tile_slots, positions[0], positions[1], positions[2]