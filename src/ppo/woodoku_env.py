from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
from gymnax.environments import environment, spaces

from src.config import GRID_SIZE, NUM_TILES
from src.env.actions import step as apply_placement
from src.env.tiles import SHIFTED_TILES, SHIFTED_TILES_VALID, TILES, TILE_SIZES
from src.sim.simulation import generate_tiles

NUM_TILE_SLOTS = NUM_TILES
POSITIONS_PER_TILE = GRID_SIZE * GRID_SIZE
NUM_ACTIONS = NUM_TILE_SLOTS * POSITIONS_PER_TILE
OBSERVATION_SIZE = (
    POSITIONS_PER_TILE
    + NUM_TILE_SLOTS * POSITIONS_PER_TILE
    + NUM_TILE_SLOTS
    + NUM_ACTIONS
)
ILLEGAL_ACTION_REWARD = -1.0


@jax.jit
def ppo_clear_reward(step_reward: jax.Array, tile_id: jax.Array) -> jax.Array:
    """Convert the shared step reward to a PPO clear-only reward."""
    return step_reward - TILE_SIZES[tile_id]


@struct.dataclass
class EnvState(environment.EnvState):
    grid: jax.Array
    tiles: jax.Array
    available_tiles: jax.Array
    score: jax.Array


@struct.dataclass
class EnvParams(environment.EnvParams):
    max_steps_in_episode: int = 10_000


@jax.jit
def legal_action_mask(
    grid: jax.Array, tiles: jax.Array, available_tiles: jax.Array
) -> jax.Array:
    """Return legal actions encoded as ``tile_slot * 81 + position``."""
    shifted_tiles = SHIFTED_TILES[tiles]
    overlaps = jnp.einsum("trcij,ij->trc", shifted_tiles, grid)
    legal = (
        (overlaps == 0)
        & SHIFTED_TILES_VALID[tiles]
        & available_tiles[:, None, None]
    )
    return legal.reshape((NUM_ACTIONS,))


class Woodoku(environment.Environment[EnvState, EnvParams]):
    """Gymnax-compatible Woodoku environment, one tile placement per step."""

    @property
    def default_params(self) -> EnvParams:
        return EnvParams()

    def step_env(
        self,
        key: jax.Array,
        state: EnvState,
        action: int | float | jax.Array,
        params: EnvParams,
    ) -> tuple[jax.Array, EnvState, jax.Array, jax.Array, dict[Any, Any]]:
        del params
        action = jnp.asarray(action, dtype=jnp.int32)
        safe_action = jnp.clip(action, 0, NUM_ACTIONS - 1)
        tile_slot = safe_action // POSITIONS_PER_TILE
        position = safe_action % POSITIONS_PER_TILE
        legal_actions = legal_action_mask(
            state.grid, state.tiles, state.available_tiles
        )
        valid = (
            (action >= 0)
            & (action < NUM_ACTIONS)
            & legal_actions[safe_action]
        )

        def place(_):
            tile_id = state.tiles[tile_slot]
            grid, _, reward = apply_placement(state.grid, tile_id, position)
            reward = ppo_clear_reward(reward, tile_id)
            available = state.available_tiles.at[tile_slot].set(False)

            def draw_hand(_):
                return generate_tiles(key, grid), jnp.ones(
                    (NUM_TILE_SLOTS,), dtype=jnp.bool_
                )

            def keep_hand(_):
                return state.tiles, available

            tiles, available = jax.lax.cond(
                jnp.any(available), keep_hand, draw_hand, operand=None
            )
            next_state = EnvState(
                grid=grid,
                tiles=tiles,
                available_tiles=available,
                score=state.score + reward.astype(jnp.float32),
                time=state.time + 1,
            )
            done = ~jnp.any(
                legal_action_mask(
                    next_state.grid,
                    next_state.tiles,
                    next_state.available_tiles,
                )
            )
            return next_state, reward.astype(jnp.float32), done

        def reject(_):
            return (
                state.replace(time=state.time + 1),
                jnp.float32(ILLEGAL_ACTION_REWARD),
                jnp.bool_(True),
            )

        next_state, reward, done = jax.lax.cond(valid, place, reject, operand=None)
        obs = self.get_obs(next_state)
        return obs, next_state, reward, done, {"score": next_state.score}

    def reset_env(
        self, key: jax.Array, params: EnvParams
    ) -> tuple[jax.Array, EnvState]:
        del params
        grid = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.int32)
        tiles = generate_tiles(key, grid)
        state = EnvState(
            grid=grid,
            tiles=tiles,
            available_tiles=jnp.ones((NUM_TILE_SLOTS,), dtype=jnp.bool_),
            score=jnp.float32(0.0),
            time=jnp.int32(0),
        )
        return self.get_obs(state), state

    def get_obs(
        self,
        state: EnvState,
        params: EnvParams | None = None,
        key: jax.Array | None = None,
    ) -> jax.Array:
        del params, key
        legal = legal_action_mask(state.grid, state.tiles, state.available_tiles)
        tile_matrices = TILES[state.tiles]
        tile_matrices = jnp.where(
            state.available_tiles[:, None, None],
            tile_matrices,
            jnp.zeros_like(tile_matrices),
        )
        return jnp.concatenate(
            (
                state.grid.reshape(-1).astype(jnp.float32),
                tile_matrices.reshape(-1).astype(jnp.float32),
                state.available_tiles.astype(jnp.float32),
                legal.astype(jnp.float32),
            )
        )

    def is_terminal(self, state: EnvState, params: EnvParams) -> jax.Array:
        del params
        return ~jnp.any(
            legal_action_mask(state.grid, state.tiles, state.available_tiles)
        )

    @property
    def name(self) -> str:
        return "Woodoku-v0"

    @property
    def num_actions(self) -> int:
        return NUM_ACTIONS

    def action_space(self, params: EnvParams | None = None) -> spaces.Discrete:
        del params
        return spaces.Discrete(NUM_ACTIONS)

    def observation_space(self, params: EnvParams | None = None) -> spaces.Box:
        del params
        return spaces.Box(
            low=-jnp.inf,
            high=jnp.inf,
            shape=(OBSERVATION_SIZE,),
            dtype=jnp.float32,
        )

    def state_space(self, params: EnvParams | None = None) -> spaces.Dict:
        del params
        return spaces.Dict(
            {
                "grid": spaces.Box(0, 1, (GRID_SIZE, GRID_SIZE), dtype=jnp.int32),
                "tiles": spaces.Box(
                    0,
                    TILES.shape[0] - 1,
                    (NUM_TILE_SLOTS,),
                    dtype=jnp.int32,
                ),
                "available_tiles": spaces.Box(0, 1, (NUM_TILE_SLOTS,), dtype=jnp.bool_),
                "score": spaces.Box(0, jnp.inf, (), dtype=jnp.float32),
                "time": spaces.Discrete(jnp.iinfo(jnp.int32).max),
            }
        )