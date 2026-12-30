import jax
import jax.numpy as jnp
from flax import serialization

from src.ppo.actions import step as ppo_step
from src.ppo.woodoku_env import (
    NUM_ACTIONS,
    OBSERVATION_SIZE,
    Woodoku,
    legal_action_mask,
)
from src.ppo.ppo import ActorCritic, mask_policy, save_actor_critic


def test_ppo_reward_rewards_preserving_empty_units():
    empty_grid = jnp.zeros((9, 9), dtype=jnp.int32)
    _, valid, reward = ppo_step(empty_grid, 0, 80)

    assert bool(valid)
    assert float(reward) == 0.25


def test_ppo_reward_combines_clear_and_preservation_rewards():
    almost_full_row = jnp.zeros((9, 9), dtype=jnp.int32)
    almost_full_row = almost_full_row.at[0, :8].set(1)

    _, valid, reward = ppo_step(almost_full_row, 0, 8)

    assert bool(valid)
    assert float(reward) == 10.0


def test_reset_exposes_legal_actions_and_step_places_a_tile():
    env = Woodoku()
    obs, state = env.reset(jax.random.key(0), env.default_params)
    legal = legal_action_mask(state.grid, state.tiles, state.available_tiles)

    assert obs.shape == (OBSERVATION_SIZE,)
    assert legal.shape == (NUM_ACTIONS,)
    assert bool(jnp.any(legal))

    action = jnp.argmax(legal).astype(jnp.int32)
    next_obs, next_state, reward, done, _ = env.step(
        jax.random.key(1), state, action, env.default_params
    )

    assert next_obs.shape == obs.shape
    assert int(jnp.sum(next_state.available_tiles)) == 2
    assert float(reward) >= 0
    assert not bool(done)


def test_hand_refills_after_all_three_tiles_are_placed():
    env = Woodoku()
    _, state = env.reset(jax.random.key(2), env.default_params)

    for step_index in range(3):
        legal = legal_action_mask(state.grid, state.tiles, state.available_tiles)
        assert bool(jnp.any(legal))
        action = jnp.argmax(legal).astype(jnp.int32)
        _, state, reward, _, _ = env.step_env(
            jax.random.fold_in(jax.random.key(3), step_index),
            state,
            action,
            env.default_params,
        )
        assert float(reward) >= 0

    assert bool(jnp.all(state.available_tiles))
    assert int(state.time) == 3


def test_illegal_action_penalizes_and_starts_a_new_episode():
    env = Woodoku()
    _, state = env.reset(jax.random.key(4), env.default_params)
    legal = legal_action_mask(state.grid, state.tiles, state.available_tiles)
    illegal_action = jnp.argmax(~legal).astype(jnp.int32)

    _, next_state, reward, done, _ = env.step(
        jax.random.key(5), state, illegal_action, env.default_params
    )

    assert float(reward) < 0
    assert bool(done)
    assert jnp.array_equal(next_state.grid, jnp.zeros_like(state.grid))
    assert bool(jnp.all(next_state.available_tiles))
    assert float(next_state.score) == 0


def test_actor_critic_masks_illegal_actions_externally():
    env = Woodoku()
    obs, _ = env.reset(jax.random.key(6), env.default_params)
    network = ActorCritic(NUM_ACTIONS)
    params = network.init(jax.random.key(7), obs)
    raw_policy, _ = network.apply(params, obs)
    legal = jnp.zeros((NUM_ACTIONS,), dtype=jnp.bool_).at[:10].set(True)
    policy = mask_policy(raw_policy, legal)

    assert jnp.isclose(jnp.sum(policy.probs), 1.0)
    assert bool(jnp.all(policy.probs[~legal] == 0.0))


def test_actor_and_critic_parameters_save_and_restore(tmp_path):
    network = ActorCritic(NUM_ACTIONS)
    variables = network.init(jax.random.key(8), jnp.zeros((OBSERVATION_SIZE,)))
    save_actor_critic(variables, tmp_path)

    model_params = variables["params"]
    for branch in ("actor", "critic"):
        template = {
            name: value
            for name, value in model_params.items()
            if name.startswith(f"{branch}_")
        }
        restored = serialization.from_bytes(
            template, (tmp_path / f"{branch}.msgpack").read_bytes()
        )
        assert restored.keys() == template.keys()
