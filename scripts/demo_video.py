"""Clean HD demo video: two eval episodes of one world side by side, no overlays.

The eval videos are the policy's 224x168 cameras. This replays each episode's recorded actions in the
sim (CPU MuJoCo is deterministic, so the motion is the same) and renders the top camera at high
resolution instead. Plays in real time from the start until the first episode ends plus a short hold,
capped at --seconds. Each replay is checked against the recorded run (success at the same step).

--flash-jerk THR flashes a red border on a side whenever its commanded arm jerk (third difference of
the executed arm actions, rad/s^3, norm over the 12 arm joints) exceeds THR: the same fixed threshold on
both sides. On seed 46 the raw run's re-plans reach 5,200-11,400 and the blended run never exceeds 2,100.

  python scripts/demo_video.py --runs outputs/eval/vid15k_baseline outputs/eval/vid15k_blend10_baseline \\
      --seed 46 --out outputs/eval/explain/seed46_demo.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_sim  # noqa: E402

FPS = 30
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]


def jerk_flash(executed: np.ndarray, n: int, thr: float, decay: float = 0.7) -> np.ndarray:
    """(n+1,) border intensity per video frame: 1 on frames whose action ends a jerk sample above thr,
    fading by `decay` per frame. Frame t+1 shows the state after action t; a jerk sample i spans actions
    i..i+3, so it lights frame i+4 (the frame of the jolt itself)."""
    j = np.linalg.norm(np.diff(executed[:, ARM].astype(np.float64), n=3, axis=0), axis=1) * FPS**3
    hit = np.zeros(n + 1, dtype=bool)
    for i in np.flatnonzero(j > thr):
        if i + 4 <= n:
            hit[i + 4] = True
    out, level = np.zeros(n + 1), 0.0
    for t in range(n + 1):
        level = 1.0 if hit[t] else level * decay
        out[t] = level
    return out


def with_border(frame: np.ndarray, level: float, px: int = 14, color=(235, 40, 40)) -> np.ndarray:
    if level < 0.03:
        return frame
    f = frame.astype(np.float32)
    mask = np.zeros(frame.shape[:2], dtype=bool)
    mask[:px], mask[-px:], mask[:, :px], mask[:, -px:] = True, True, True, True
    f[mask] = (1 - level) * f[mask] + level * np.asarray(color, dtype=np.float32)
    return f.astype(np.uint8)


def replay(env, rep, seed: int, executed: np.ndarray, n: int, camera: str, h: int, w: int):
    """Frames (n+1, h, w, 3) of the episode replayed from its reset; and the step it succeeded at, if any."""
    eval_sim.reset(env, rep, seed)
    sim = env.unwrapped
    sim.model.vis.global_.offwidth = max(w, sim.model.vis.global_.offwidth)
    sim.model.vis.global_.offheight = max(h, sim.model.vis.global_.offheight)
    with mujoco.Renderer(sim.model, height=h, width=w) as r:
        def shot():
            r.update_scene(sim.data, camera=camera)
            return r.render().copy()

        frames, success_at = [shot()], None
        for t, a in enumerate(executed[:n]):
            _, _, terminated, truncated, info = env.step(a, render_obs=False)
            frames.append(shot())
            if info.get("task_success", False) and success_at is None:
                success_at = t + 1
            if terminated or truncated:
                break
    return frames, success_at


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="eval_sim run dirs, left to right")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=10.0, help="maximum length")
    ap.add_argument("--hold", type=float, default=1.0, help="seconds kept after the first episode ends")
    ap.add_argument("--camera", default="top")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--width", type=int, default=956)  # two sides + gap = 1920
    ap.add_argument("--gap", type=int, default=8)
    ap.add_argument("--replay-episode", type=Path, default=None, help="as eval_sim (mock runs only)")
    ap.add_argument("--flash-jerk", type=float, default=0.0,
                    help="red border flash when commanded arm jerk exceeds this (rad/s^3; 0 = off; 3000 suits seed 46)")
    a = ap.parse_args()

    eps = []
    for d in a.runs:
        per = {e["seed"]: e for e in json.loads((d / "summary.json").read_text())["per_episode"]}
        if a.seed not in per:
            raise SystemExit(f"seed {a.seed} not in {d}")
        with np.load(d / f"episode_{per[a.seed]['episode']}.npz") as z:
            eps.append((d, per[a.seed], z["executed"]))
    first_end = min(int(e["steps"]) for _, e, _ in eps)
    n = min(first_end + int(a.hold * FPS), int(a.seconds * FPS))

    env, rep = eval_sim.make_env(eval_sim.Args(replay_episode=a.replay_episode))
    cols, flashes = [], []
    for d, e, executed in eps:
        frames, success_at = replay(env, rep, a.seed, executed, n, a.camera, a.height, a.width)
        recorded = int(e["steps"]) if e["success"] else None
        if recorded is not None and recorded <= n and success_at != recorded:
            raise SystemExit(f"{d}: replay succeeded at {success_at}, the recorded run at {recorded}; not the same episode")
        print(f"{d.name}: {'success at ' + str(recorded) if e['success'] else 'failed'} "
              f"(replay: {success_at or 'no success'} within {n} steps)")
        cols.append(frames)
        flashes.append(jerk_flash(executed, n, a.flash_jerk) if a.flash_jerk > 0 else np.zeros(n + 1))
        if a.flash_jerk > 0:
            print(f"  {int((flashes[-1] == 1).sum())} frames flash (jerk > {a.flash_jerk:g})")
    env.close()

    a.out.parent.mkdir(parents=True, exist_ok=True)
    gap = np.zeros((a.height, a.gap, 3), dtype=np.uint8)
    with imageio.get_writer(a.out, fps=FPS, macro_block_size=8, quality=9) as w:
        for t in range(n + 1):
            row = []
            for frames, flash in zip(cols, flashes, strict=True):
                row += [with_border(frames[min(t, len(frames) - 1)], flash[t]), gap]
            w.append_data(np.concatenate(row[:-1], axis=1))
    print(f"wrote {a.out}: {(n + 1) / FPS:.1f} s, {len(cols) * a.width + (len(cols) - 1) * a.gap}x{a.height}")


if __name__ == "__main__":
    main()
