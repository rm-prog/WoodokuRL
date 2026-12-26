import argparse
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.env.actions import has_valid_placements, step as apply_step
from src.env.tiles import TILES
from src.greedy.greedy_agent import greedy_with_order
from src.greedy.score_func import empty_lines_score, zero_score
from src.random_agent.random_agent import random_agent
from src.sim.simulation import generate_tiles


def make_policy(name, checkpoint_dir=None):
    if name == "greedy-zero":
        return partial(greedy_with_order, score_fn=zero_score)
    if name == "greedy-empty":
        return partial(greedy_with_order, score_fn=empty_lines_score)
    if name == "random":
        return random_agent
    if name == "ppo":
        if checkpoint_dir is None:
            raise ValueError("--checkpoint is required for PPO")
        from src.ppo.test_simulation import make_ppo_policy

        return make_ppo_policy(Path(checkpoint_dir))
    raise ValueError(f"Unknown agent: {name}")


def policy_move(policy, grid, tile_ids, key):
    result = policy(grid, tile_ids, key)
    values = [np.asarray(value) for value in result]
    if len(values) != 5:
        raise RuntimeError(f"Unexpected policy output with {len(values)} values")

    slot_order = values[1].reshape(-1).astype(int)
    actions = np.array([values[2], values[3], values[4]]).reshape(-1).astype(int)
    if len(slot_order) != 3 or len(actions) != 3:
        raise RuntimeError("Policy must return three slots and three actions")
    return slot_order, actions


def crop_tile(tile):
    tile = np.asarray(tile)
    rows = np.any(tile != 0, axis=1)
    cols = np.any(tile != 0, axis=0)
    if not np.any(rows) or not np.any(cols):
        return tile
    row_min, row_max = np.where(rows)[0][[0, -1]]
    col_min, col_max = np.where(cols)[0][[0, -1]]
    return tile[row_min:row_max + 1, col_min:col_max + 1]


def draw_frame(fig, grid, tile_ids, active_slot=None, used_slots=(), message=""):
    fig.clear()
    gs = fig.add_gridspec(1, 5, width_ratios=[6, 1.2, 1.2, 1.2, 0.05])
    board_ax = fig.add_subplot(gs[0, 0])
    board_ax.imshow(np.asarray(grid), cmap="Greys", vmin=-1, vmax=1)
    board_ax.set_xticks(np.arange(-0.5, 9, 1), minor=True)
    board_ax.set_yticks(np.arange(-0.5, 9, 1), minor=True)
    board_ax.grid(which="minor", color="black", linewidth=0.8)
    board_ax.tick_params(which="both", bottom=False, left=False,
                         labelbottom=False, labelleft=False)
    board_ax.set_title(message)

    for hand_index, tile_id in enumerate(tile_ids):
        ax = fig.add_subplot(gs[0, hand_index + 1])
        ax.imshow(crop_tile(TILES[int(tile_id)]), cmap="YlOrBr",
                  vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        title = f"Slot {hand_index}\nTile {int(tile_id)}"
        if hand_index in used_slots:
            title += "\nused"
            ax.set_facecolor("lightgray")
        if hand_index == active_slot:
            for spine in ax.spines.values():
                spine.set_edgecolor("red")
                spine.set_linewidth(4)
        ax.set_title(title)


def wait_or_pause(args, fig):
    if args.step:
        input("Press Enter for next action...")
    elif args.delay > 0:
        fig.canvas.draw()
        fig.canvas.flush_events()
        import time
        time.sleep(args.delay)


def save_frame(save_dir, frame_number, fig):
    if save_dir is None:
        return
    save_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_dir / f"{frame_number:04d}.png", dpi=120, bbox_inches="tight")


def any_tile_playable(grid, tile_ids):
    return any(
        bool(np.asarray(has_valid_placements(grid, int(tile_id))[0]))
        for tile_id in tile_ids
    )


def visualize(policy_name, checkpoint_dir, seed, rounds, delay, wait_for_step,
              save_dir, no_display):
    if save_dir is not None or no_display:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    policy = make_policy(policy_name, checkpoint_dir)
    key = jax.random.key(seed)
    grid = jnp.zeros((9, 9), dtype=jnp.int32)
    score = 0
    fig = plt.figure(figsize=(12, 5))

    frame = 0
    for round_number in range(rounds):
        key, tile_key, decision_key = jax.random.split(key, 3)
        tile_ids = np.asarray(generate_tiles(tile_key, grid)).astype(int)
        if not any_tile_playable(grid, tile_ids):
            draw_frame(fig, grid, tile_ids, message="No playable tile")
            save_frame(save_dir, frame, fig)
            if not no_display:
                plt.show(block=True)
            break

        draw_frame(fig, grid, tile_ids,
                   message=f"Round {round_number + 1}: agent is choosing")
        save_frame(save_dir, frame, fig)
        frame += 1
        if not no_display:
            wait_or_pause(argparse.Namespace(step=wait_for_step, delay=delay), fig)

        slot_order, actions = policy_move(
            policy, grid, jnp.asarray(tile_ids), decision_key
        )
        used_slots = set()
        for action_index, (slot, action) in enumerate(zip(slot_order, actions)):
            if slot in used_slots:
                draw_frame(fig, grid, tile_ids, active_slot=int(slot), used_slots=used_slots,
                           message=f"Repeated slot {slot}; stopping")
                save_frame(save_dir, frame, fig)
                frame += 1
                if not no_display:
                    plt.show(block=True)
                return

            tile_id = int(tile_ids[slot])
            row, col = int(action) // 9, int(action) % 9
            draw_frame(fig, grid, tile_ids, active_slot=int(slot), used_slots=used_slots,
                       message=f"Round {round_number + 1}, action {action_index + 1}: "
                               f"tile {tile_id} at ({row}, {col})")
            save_frame(save_dir, frame, fig)
            frame += 1
            if not no_display:
                wait_or_pause(argparse.Namespace(step=wait_for_step, delay=delay), fig)

            next_grid, valid, reward = apply_step(grid, tile_id, int(action))
            if not bool(valid):
                draw_frame(fig, grid, tile_ids, active_slot=int(slot), used_slots=used_slots,
                           message=f"Illegal action for tile {tile_id}")
                save_frame(save_dir, frame, fig)
                frame += 1
                if not no_display:
                    plt.show(block=True)
                return
            grid = next_grid
            score += int(reward)
            used_slots.add(int(slot))
            draw_frame(fig, grid, tile_ids, used_slots=used_slots,
                       message=f"After action {action_index + 1}; score {score}")
            save_frame(save_dir, frame, fig)
            frame += 1
            if not no_display:
                wait_or_pause(argparse.Namespace(step=wait_for_step, delay=delay), fig)

    draw_frame(fig, grid, tile_ids, used_slots=used_slots,
               message=f"Finished: score {score}")
    save_frame(save_dir, frame, fig)
    if not no_display:
        plt.show(block=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize Woodoku agent decisions action by action."
    )
    parser.add_argument("--agent", choices=["greedy-zero", "greedy-empty",
                                             "random", "ppo"], default="greedy-empty")
    parser.add_argument("--checkpoint", help="PPO checkpoint directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Seconds between frames")
    parser.add_argument("--step", action="store_true",
                        help="Wait for Enter before each frame")
    parser.add_argument("--save-dir", type=Path,
                        help="Save PNG frames to this directory")
    parser.add_argument("--no-display", action="store_true",
                        help="Do not open a matplotlib window")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    visualize(args.agent, args.checkpoint, args.seed, args.rounds, args.delay,
              args.step, args.save_dir, args.no_display)
