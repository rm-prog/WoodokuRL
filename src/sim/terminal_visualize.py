import argparse
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.env.actions import has_valid_placements, step as apply_step
from src.env.tiles import TILES
from src.sim.simulation import generate_tiles
from src.sim.visualize import make_policy, policy_move


RESET = "\033[0m"
BOLD = "\033[1m"
FILLED = "\033[38;5;214m"
ACTIVE = "\033[1;31m"
EMPTY = "\033[38;5;245m"


def clear_screen():
    sys.stdout.write("\033[2J\033[H")
    sys.stdout.flush()


def crop_tile(tile):
    tile = np.asarray(tile)
    rows = np.any(tile != 0, axis=1)
    cols = np.any(tile != 0, axis=0)
    if not np.any(rows) or not np.any(cols):
        return tile
    r = np.where(rows)[0]
    c = np.where(cols)[0]
    return tile[r[0]:r[-1] + 1, c[0]:c[-1] + 1]


def tile_lines(tile_id):
    tile = crop_tile(TILES[int(tile_id)])
    return [" ".join("██" if cell else "··" for cell in row) for row in tile]


def render_board(grid):
    grid = np.asarray(grid)
    lines = ["  " + " ".join(str(col) for col in range(9))]
    lines.append("  +" + " ".join("---" for _ in range(9)) + "+")
    for row in range(9):
        cells = []
        for col in range(9):
            if grid[row, col]:
                cells.append(f"{FILLED}██{RESET}")
            else:
                cells.append(f"{EMPTY}··{RESET}")
        lines.append(f"{row} |" + "|".join(cells) + "|")
    lines.append("  +" + " ".join("---" for _ in range(9)) + "+")
    return lines


def render_hand(tile_ids, active_slot=None, used_slots=()):
    previews = [tile_lines(tile_id) for tile_id in tile_ids]
    height = max(len(preview) for preview in previews)
    lines = []
    for row in range(height):
        row_parts = []
        for slot, preview in enumerate(previews):
            left = preview[row] if row < len(preview) else " " * (len(preview[0]))
            color = ACTIVE if slot == active_slot else RESET
            marker = " USED" if slot in used_slots else ""
            row_parts.append(f"{color}{left}{RESET}")
        lines.append("   ".join(row_parts))

    headings = []
    for slot, tile_id in enumerate(tile_ids):
        marker = " USED" if slot in used_slots else ""
        color = ACTIVE if slot == active_slot else ""
        headings.append(f"{color}Slot {slot}: tile {int(tile_id)}{marker}{RESET}")
    return headings + lines


def render(grid, tile_ids, message, active_slot=None, used_slots=(),
           score=0):
    clear_screen()
    print(f"{BOLD}Woodoku terminal visualization{RESET}")
    print(f"Score: {score}")
    print()
    print("\n".join(render_board(grid)))
    print()
    print(f"{BOLD}Hand:{RESET}")
    print("\n".join(render_hand(tile_ids, active_slot, used_slots)))
    print()
    print(message)
    sys.stdout.flush()


def pause(step, delay):
    if step:
        input("Press Enter for next action...")
    elif delay > 0:
        time.sleep(delay)


def any_tile_playable(grid, tile_ids):
    grid = jnp.asarray(grid)
    return any(
        bool(np.asarray(has_valid_placements(grid, int(tile_id))[0]))
        for tile_id in tile_ids
    )


def visualize(policy_name, checkpoint_dir, seed, rounds, delay, step):
    policy = make_policy(policy_name, checkpoint_dir)
    key = jax.random.key(seed)
    grid = jnp.zeros((9, 9), dtype=jnp.int32)
    score = 0

    for round_number in range(rounds):
        key, tile_key, decision_key = jax.random.split(key, 3)
        tile_ids = np.asarray(generate_tiles(tile_key, grid)).astype(int)

        if not any_tile_playable(grid, tile_ids):
            render(grid, tile_ids, "No playable tile", score=score)
            return

        render(grid, tile_ids,
               f"Round {round_number + 1}: agent is choosing", score=score)
        pause(step, delay)

        slot_order, actions = policy_move(
            policy, grid, jnp.asarray(tile_ids), decision_key
        )
        used_slots = set()
        for action_index, (slot, action) in enumerate(zip(slot_order, actions)):
            slot = int(slot)
            action = int(action)
            if slot in used_slots:
                render(grid, tile_ids,
                       f"Repeated slot {slot}; stopping", active_slot=slot,
                       used_slots=used_slots, score=score)
                return

            tile_id = int(tile_ids[slot])
            row, col = action // 9, action % 9
            render(grid, tile_ids,
                   f"Round {round_number + 1}, action {action_index + 1}: "
                   f"tile {tile_id} at ({row}, {col})",
                   active_slot=slot, used_slots=used_slots, score=score)
            pause(step, delay)

            next_grid, valid, reward = apply_step(grid, tile_id, action)
            if not bool(valid):
                render(grid, tile_ids,
                       f"Illegal action for tile {tile_id}",
                       active_slot=slot, used_slots=used_slots, score=score)
                return

            grid = next_grid
            score += int(reward)
            used_slots.add(slot)
            render(grid, tile_ids,
                   f"After action {action_index + 1}; score {score}",
                   used_slots=used_slots, score=score)
            pause(step, delay)

    render(grid, tile_ids, f"Finished: score {score}",
           used_slots=used_slots, score=score)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Terminal visualization of Woodoku agent decisions."
    )
    parser.add_argument("--agent", choices=["greedy-zero", "greedy-empty",
                                             "random", "ppo"],
                        default="greedy-empty")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--step", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    visualize(args.agent, args.checkpoint, args.seed, args.rounds,
              args.delay, args.step)
