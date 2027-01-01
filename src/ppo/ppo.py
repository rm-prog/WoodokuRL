import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
from flax import serialization
from flax.linen.initializers import constant, orthogonal
from pathlib import Path
from typing import NamedTuple
from flax.training.train_state import TrainState
import distrax
from src.config import GRID_SIZE, NUM_TILES
from src.ppo.wrappers import LogWrapper
from src.ppo.woodoku_env import Woodoku, legal_action_mask


class ActorCritic(nn.Module):
    action_dim: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        activation = nn.relu if self.activation == "relu" else nn.tanh

        grid_size = GRID_SIZE * GRID_SIZE
        grid = x[..., :grid_size].reshape(
            x.shape[:-1] + (GRID_SIZE, GRID_SIZE, 1)
        )
        tiles = x[..., grid_size:grid_size * (NUM_TILES + 1)].reshape(
            x.shape[:-1] + (NUM_TILES, GRID_SIZE, GRID_SIZE)
        )
        tiles = jnp.moveaxis(tiles, -3, -1)
        available_tiles = x[..., grid_size * (NUM_TILES + 1):].reshape(
            x.shape[:-1] + (NUM_TILES,)
        )
        available_tiles = jnp.broadcast_to(
            available_tiles[..., None, None, :],
            grid.shape[:-1] + (NUM_TILES,),
        )
        features = jnp.concatenate((grid, tiles, available_tiles), axis=-1)

        features = nn.Conv(
            64,
            (3, 3),
            padding="SAME",
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="cnn_conv_0",
        )(features)
        features = activation(features)
        features = nn.Conv(
            128,
            (3, 3),
            padding="SAME",
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="cnn_conv_1",
        )(features)
        features = activation(features)
        features = nn.Conv(
            128,
            (3, 3),
            padding="SAME",
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="cnn_conv_2",
        )(features)
        features = activation(features)
        features = nn.Conv(
            128,
            (3, 3),
            padding="SAME",
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="cnn_conv_3",
        )(features)
        features = activation(features)
        features = features.reshape(features.shape[:-3] + (-1,))

        shared = nn.Dense(
            512,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="cnn_dense",
        )(features)
        shared = activation(shared)

        actor = nn.Dense(
            512,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="actor_hidden",
        )(shared)
        actor = activation(actor)
        actor_logits = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01),
            bias_init=constant(0.0), name="actor_logits")(actor)
        pi = distrax.Categorical(logits=actor_logits)

        critic = nn.Dense(
            512,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="critic_hidden",
        )(shared)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0),
                          bias_init=constant(0.0), name="critic_value")(critic)
        return pi, jnp.squeeze(critic, axis=-1)


def mask_policy(policy: distrax.Categorical, legal_actions: jnp.ndarray):
    has_legal_action = jnp.any(legal_actions, axis=-1, keepdims=True)
    legal_actions = jnp.where(
        has_legal_action,
        legal_actions,
        jnp.ones_like(legal_actions),
    )
    logits = jnp.where(
        legal_actions,
        policy.logits,
        jnp.finfo(policy.logits.dtype).min,
    )
    return distrax.Categorical(logits=logits)


def save_actor_critic(params, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_params = params["params"]
    for name in ("actor", "critic"):
        branch_params = {
            key: value for key, value in model_params.items()
            if key.startswith(f"{name}_") or key.startswith("cnn_")
        }
        if not branch_params:
            raise ValueError(f"No {name} parameters found in the model tree")
        (output_dir / f"{name}.msgpack").write_bytes(
            serialization.to_bytes(branch_params)
        )


class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    legal_actions: jnp.ndarray
    info: jnp.ndarray


def make_train(config):
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    config["MINIBATCH_SIZE"] = (
        config["NUM_ENVS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )
    env = LogWrapper(Woodoku())
    env_params = env.default_params

    def train(hyperparams, rng):
        lr = hyperparams["LR"]
        ent_coef = hyperparams["ENT_COEF"]
        clip_eps = hyperparams["CLIP_EPS"]
        gae_lambda = hyperparams["GAE_LAMBDA"]
        vf_coef = hyperparams["VF_COEF"]

        def linear_schedule(count):
            frac = 1.0 - (
                count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])
            ) / config["NUM_UPDATES"]
            return lr * frac

        network = ActorCritic(
            env.action_space(env_params).n, activation=config["ACTIVATION"]
        )
        rng, init_rng = jax.random.split(rng)
        init_x = jnp.zeros(env.observation_space(env_params).shape)
        network_params = network.init(init_rng, init_x)
        if config["ANNEAL_LR"]:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
            )
        else:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(lr, eps=1e-5),
            )
        train_state = TrainState.create(
            apply_fn=network.apply, params=network_params, tx=tx
        )

        rng, reset_rng = jax.random.split(rng)
        reset_rng = jax.random.split(reset_rng, config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env.reset, in_axes=(0, None))(
            reset_rng, env_params
        )

        def _update_step(runner_state, unused):
            def _env_step(runner_state, unused):
                train_state, env_state, last_obs, rng = runner_state
                rng, action_rng = jax.random.split(rng)
                raw_pi, value = network.apply(train_state.params, last_obs)
                legal_actions = jax.vmap(legal_action_mask)(
                    env_state.env_state.grid,
                    env_state.env_state.tiles,
                    env_state.env_state.available_tiles,
                )
                pi = mask_policy(raw_pi, legal_actions)
                action = pi.sample(seed=action_rng)
                log_prob = pi.log_prob(action)
                rng, step_rng = jax.random.split(rng)
                step_rng = jax.random.split(step_rng, config["NUM_ENVS"])
                obsv, env_state, reward, done, info = jax.vmap(
                    env.step, in_axes=(0, 0, 0, None)
                )(step_rng, env_state, action, env_params)
                transition = Transition(
                    done,
                    action,
                    value,
                    reward,
                    log_prob,
                    last_obs,
                    legal_actions,
                    info,
                )
                return (train_state, env_state, obsv, rng), transition

            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, config["NUM_STEPS"]
            )
            train_state, env_state, last_obs, rng = runner_state
            _, last_val = network.apply(train_state.params, last_obs)

            def _calculate_gae(traj_batch, last_val):
                def _get_advantages(carry, transition):
                    gae, next_value = carry
                    done, value, reward = (
                        transition.done, transition.value, transition.reward
                    )
                    delta = (
                        reward + config["GAMMA"] * next_value * (1 - done) - value
                    )
                    gae = (
                        delta
                        + config["GAMMA"] * gae_lambda * (1 - done) * gae
                    )
                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val), last_val),
                    traj_batch,
                    reverse=True,
                    unroll=16,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(traj_batch, last_val)

            def _update_epoch(update_state, unused):
                def _update_minbatch(train_state, batch_info):
                    traj_batch, advantages, targets = batch_info

                    def _loss_fn(params, traj_batch, gae, targets):
                        raw_pi, value = network.apply(params, traj_batch.obs)
                        pi = mask_policy(raw_pi, traj_batch.legal_actions)
                        log_prob = pi.log_prob(traj_batch.action)
                        value_pred_clipped = traj_batch.value + (
                            value - traj_batch.value
                        ).clip(-clip_eps, clip_eps)
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss = 0.5 * jnp.maximum(
                            value_losses, value_losses_clipped
                        ).mean()
                        ratio = jnp.exp(log_prob - traj_batch.log_prob)
                        gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                        loss_actor1 = ratio * gae
                        loss_actor2 = jnp.clip(
                            ratio, 1.0 - clip_eps, 1.0 + clip_eps
                        ) * gae
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2).mean()
                        entropy = pi.entropy().mean()
                        total_loss = (
                            loss_actor + vf_coef * value_loss - ent_coef * entropy
                        )
                        return total_loss, (value_loss, loss_actor, entropy)

                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    total_loss, grads = grad_fn(
                        train_state.params, traj_batch, advantages, targets
                    )
                    return train_state.apply_gradients(grads=grads), total_loss

                train_state, traj_batch, advantages, targets, rng = update_state
                rng, shuffle_rng = jax.random.split(rng)
                batch_size = config["MINIBATCH_SIZE"] * config["NUM_MINIBATCHES"]
                permutation = jax.random.permutation(shuffle_rng, batch_size)
                batch = jax.tree_util.tree_map(
                    lambda x: x.reshape((batch_size,) + x.shape[2:]),
                    (traj_batch, advantages, targets),
                )
                shuffled = jax.tree_util.tree_map(
                    lambda x: jnp.take(x, permutation, axis=0), batch
                )
                minibatches = jax.tree_util.tree_map(
                    lambda x: jnp.reshape(
                        x, [config["NUM_MINIBATCHES"], -1] + list(x.shape[1:])
                    ),
                    shuffled,
                )
                train_state, total_loss = jax.lax.scan(
                    _update_minbatch, train_state, minibatches
                )
                return (train_state, traj_batch, advantages, targets, rng), total_loss

            update_state = (train_state, traj_batch, advantages, targets, rng)
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )
            train_state = update_state[0]
            rng = update_state[-1]
            return (train_state, env_state, last_obs, rng), traj_batch.info

        rng, scan_rng = jax.random.split(rng)
        runner_state = (train_state, env_state, obsv, scan_rng)
        runner_state, metric = jax.lax.scan(
            _update_step, runner_state, None, config["NUM_UPDATES"]
        )
        return {"runner_state": runner_state, "metrics": metric}

    return train


if __name__ == "__main__":
    config = {
        "NUM_ENVS": 16,
        "NUM_STEPS": 128,
        "TOTAL_TIMESTEPS": 5_000_000,
        "UPDATE_EPOCHS": 4,
        "NUM_MINIBATCHES": 4,
        "GAMMA": 0.995,
        "MAX_GRAD_NORM": 0.5,
        "ACTIVATION": "tanh",
        "ANNEAL_LR": True,
    }
    hyperparams = {
        "LR": jnp.array(2.5e-4),
        "ENT_COEF": jnp.array(0.01),
        "CLIP_EPS": jnp.array(0.2),
        "GAE_LAMBDA": jnp.array(0.95),
        "VF_COEF": jnp.array(0.5),
    }
    out = jax.jit(make_train(config))(hyperparams, jax.random.PRNGKey(30))
    train_state = out["runner_state"][0]
    jax.block_until_ready(train_state.params)
    checkpoint_dir = Path(__file__).resolve().parents[2] / "checkpoints" / "woodoku_ppo"
    save_actor_critic(train_state.params, checkpoint_dir)
    print(f"Saved actor and critic parameters to {checkpoint_dir}")
