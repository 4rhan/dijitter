"""Closed-loop eval of a policy server in the ABC YAM sim (CPU MuJoCo), with smoothness logging.

Speaks the yam-abc-reproduce wire contract, so the same client works against
  * the real π0.5 server (third_party/yam-abc-reproduce/.../deploy/servers/openpi_server.py), and
  * scripts/mock_policy_server.py (hold / demo-replay), for testing this loop without a GPU.

  client -> server: {"images": {top/left/right: (H, W, 3) uint8}, "state": (14,), "prompt": str, "frame_index": int}
  server -> client: {"actions": (H, 14), "server_timing": {"infer_ms": ...}}

Per run it writes outputs/eval/<tag>/:
  summary.json          success rate, latency, smoothness (executed + per-chunk), args
  episode_<k>.npz       chunks (N, H, 14), chunk_frames (N,), executed (T, 14), states (T, 14), latency_ms, infer_ms
  episode_<k>.mp4       (with --save-video) top|left|right camera strip
  rollout_<k>.npz       (with --save-rollouts, successful episodes only) training data at full quality:
                        top/left/right (T, H, W, 3) uint8 and state (T, 14), the observation the policy
                        had BEFORE each action, and action (T, 14), the action executed. The same
                        alignment as the ABC demos; scripts/self_imitation.py turns them into a dataset.

Usage:
  python scripts/eval_sim.py --tag baseline --num-episodes 10            # against a server on localhost:8000
  python scripts/eval_sim.py --host <gpu-box-ip> --tag acg_s2 --num-episodes 50
  python scripts/eval_sim.py --replay-episode <abc episode dir> --tag mock_replay   # with mock server in replay mode
  python scripts/eval_sim.py --viser --tag watch --num-episodes 3   # live 3D view at http://<host>:8080, real time
  python scripts/eval_sim.py --categories can whisk --sides left --tag easy   # only worlds with these objects/sides
  python scripts/eval_sim.py --seeds 3 17 42 --save-video --tag vid_baseline   # exactly these worlds, with video
  python scripts/eval_sim.py --retry-after 600 --tag retry600   # time-only retry: see Args.retry_after
  python scripts/eval_sim.py --pace-threshold 0.12 --tag pace     # PACE horizons (scripts/pace.py calibrate)
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import tyro

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abc_to_lerobot import REPO  # noqa: E402
from metrics import chunk_metrics, executed_jerk_split, trajectory_metrics  # noqa: E402
import pace  # noqa: E402

ABC = REPO / "third_party" / "abc"
sys.path.insert(0, str(ABC))
CAMERAS = ("top", "left", "right")
# The instruction stored in every converted training episode; π0.5 must see the same text at eval.
TRAIN_PROMPT = "sim_inhand transfer the item to other side"


@dataclasses.dataclass
class Args:
    host: str = "localhost"
    port: int = 8000
    task: str = "inhand_transfer"
    """abc_sim task (see abc_sim/task_specs.py)."""
    prompt: str = TRAIN_PROMPT
    num_episodes: int = 10
    seed: int = 0
    """Episodes use seed, seed + 1, ... (skipping worlds the filters reject), so runs with the same
    seed and filters see the same worlds."""
    seeds: tuple[int, ...] = ()
    """Run exactly these world seeds (from an earlier run's summary.json), ignoring --seed,
    --num-episodes and the filters. For re-running chosen worlds, e.g. with --save-video."""
    categories: tuple[str, ...] = ()
    """Only run worlds with these objects (empty = all). Must match what the policy was trained on."""
    sides: tuple[str, ...] = ()
    """Only run worlds whose object starts on these sides, left and/or right (empty = both)."""
    execute_steps: int = 25
    """Actions executed from each predicted chunk before re-querying (π0.5 predicts 50). Ignored with PACE."""
    pace_threshold: float = 0.0
    """PACE (scripts/pace.py, arXiv 2606.00537): > 0 executes each chunk up to its first joint-speed
    valley whose contrast reaches this threshold (delta_T from `python scripts/pace.py calibrate`), else
    up to --pace-max actions. 0 = off (fixed --execute-steps). The paper runs it without blending."""
    pace_max: int = pace.H_MAX
    """PACE's H_max: actions executed when the chunk has no accepted valley (paper: 50, the full chunk)."""
    blend_steps: int = 0
    """Crossfade from the previous chunk's plan to the new chunk over this many actions after a switch
    (0 = off, at most execute_steps). Needs no extra inference."""
    blend_grippers: bool = True
    """Crossfade the gripper commands too. False: blend only the arm joints and take the new chunk's
    gripper as is, so a planned grasp or release is not averaged with the old plan's (a half-open
    gripper does not let go)."""
    max_steps: int = 1200
    """Per-episode cap on executed actions (30 Hz; demos are ~400-550 steps)."""
    retry_after: int = 0
    """Time-only retry (0 = off): an attempt still running after this many actions is abandoned, the
    arms glide back to the episode's start pose (grippers open) and the policy starts afresh, inside
    the same max_steps budget. The trigger is elapsed time only, never the task's success check, so
    results are comparable with runs without retry only when reported as "+ retry"."""
    retry_home_steps: int = 60
    """Actions spent gliding home (smoothstep from the last command to the start pose)."""
    max_retries: int = 1
    camera_height: int = 168
    camera_width: int = 224
    replay_episode: Path | None = None
    """Reset to this recorded ABC episode's scene instead of a random world (for the mock replay server)."""
    tag: str = "run"
    out: Path = REPO / "outputs" / "eval"
    save_video: bool = False
    save_rollouts: bool = False
    """Keep every successful episode's raw camera frames, states and actions as rollout_<k>.npz
    (training data for scripts/self_imitation.py). Renders every step, like --save-video."""
    start_pose: str = "demo"
    """Arm pose every episode starts from. "demo": the mean first state of the training demos (all start
    from one sim pose, std ~0.002 rad). "init_q": abc_sim's default (the real robot's teleop pose),
    which the demos never start from."""
    viser: bool = False
    """Show the rollout live in a browser (viser, like abc's viz_policy.py), paced to real time."""
    viser_port: int = 8080


class LiveViewer:
    """Browser 3D view of the env being stepped (same mjviser scene abc's viz_policy.py uses)."""

    def __init__(self, port: int):
        import asyncio
        import math

        import viser

        self.server = viser.ViserServer(host="0.0.0.0", port=port)
        self.status = self.server.gui.add_text("status", initial_value="starting", disabled=True)
        self.model = None
        self.scene = None
        self.next_t = 0.0

        @self.server.on_client_connect
        async def _(client) -> None:
            await asyncio.sleep(0.1)
            client.camera.position = np.array([-0.42, 0.0, 1.66])
            client.camera.look_at = np.array([0.45, 0.0, 0.87])
            client.camera.up_direction = np.array([0.0, 0.0, 1.0])
            client.camera.fov = math.radians(50.0)

        print(f"live view: http://<this machine>:{self.server.get_port()}", flush=True)

    def show(self, env, status: str) -> None:
        from mjviser import ViserMujocoScene

        env = getattr(env, "unwrapped", env)
        if env.model is not self.model:  # abc_sim recompiles the MjModel on every reset
            self.server.scene.reset()
            self.scene = ViserMujocoScene(self.server, env.model, num_envs=1)
            self.scene.camera_tracking_enabled = False
            self.server.scene.remove_by_name("/fixed_bodies/world/table_plane")
            self.model = env.model
        self.scene.update_from_mjdata(env.data)
        self.status.value = status
        # Real time: one control step (timestep x decimation) of wall clock per action.
        period = float(env.model.opt.timestep) * getattr(env, "_control_decimation", 1)
        now = time.perf_counter()
        if self.next_t > now:
            time.sleep(self.next_t - now)
        self.next_t = max(now, self.next_t) + period


def demo_start_state(src: Path = ABC / "cache" / "train_sim") -> np.ndarray:
    """Mean first 14-D state of the recorded training episodes."""
    first = [np.fromfile(p / "states_actions.bin", dtype=np.float64, count=28)[:14] for p in sorted(src.glob("episode_*"))]
    if not first:
        raise SystemExit(f"no episodes under {src} to take the demo start pose from")
    return np.mean(first, axis=0)


def make_env(args: Args):
    import abc_sim

    if args.start_pose == "demo":
        # abc_sim reads the reset arm pose (init_q) from DEPLOY_INIT_Q when it builds the env.
        os.environ["DEPLOY_INIT_Q"] = json.dumps(demo_start_state().tolist())
    elif args.start_pose != "init_q":
        raise SystemExit(f"unknown --start-pose {args.start_pose!r}")

    spec = abc_sim.get_task_spec(args.task)
    kwargs = dict(
        task=spec.env_task,
        prompt=args.prompt,
        render_cameras=True,
        camera_backend="mujoco",
        camera_height=args.camera_height,
        camera_width=args.camera_width,
        max_episode_steps=args.max_steps,
        terminate_on_success=True,
    )
    env = abc_sim.make_env(**kwargs)
    if args.replay_episode is None:
        return env, None

    from abc_minimal.episode_io import load_episode

    # The task randomizer is seed-driven and each episode records its seed, so the same task
    # (and its success evaluator) can rebuild the recorded world; see reset().
    ep = args.replay_episode.expanduser()
    metadata, states, _ = load_episode(ep)
    world_seed = int(json.loads((ep / "randomization.json").read_text())["seed"])
    return env, (ep, metadata, states, world_seed)


def reset(env, replay, seed: int):
    # abc_sim carries the arm pose from the end of the previous episode into the next reset; drop it
    # so every episode starts from the same pose, independent of how the previous one ended.
    env.unwrapped.forget_arm_state()
    if replay is None:
        obs, _ = env.reset(seed=seed, randomize=True)
        return obs
    from abc_minimal.episode_io import seed_initial_state

    ep, metadata, states, world_seed = replay
    env.reset(seed=world_seed, randomize=True)
    print(f"replay {ep.name}: world seed {world_seed}, start {seed_initial_state(env, ep, metadata, states)}")
    return env.get_obs()


def to_request(obs: dict, prompt: str, frame_index: int) -> dict:
    return {
        "images": {cam: np.ascontiguousarray(obs["images"][cam].transpose(1, 2, 0)) for cam in CAMERAS},
        "state": np.asarray(obs["state"], dtype=np.float32),
        "prompt": prompt,
        "frame_index": frame_index,
    }


def select_seeds(env, args: Args) -> list[int]:
    """The first --num-episodes seeds whose world passes --categories/--sides. The task randomizer is
    driven by the seed alone, so abc_sim stays unmodified and its seed -> world mapping unchanged."""
    if not (args.categories or args.sides):
        return [args.seed + k for k in range(args.num_episodes)]
    seeds, seed = [], args.seed
    while len(seeds) < args.num_episodes:
        if seed > args.seed + 1000 * args.num_episodes:
            raise SystemExit(f"no worlds match categories={args.categories} sides={args.sides}")
        env.reset(seed=seed, randomize=True)
        world = env.unwrapped
        if (not args.categories or world._inhand_category in args.categories) and (
            not args.sides or world._inhand_side in args.sides
        ):
            seeds.append(seed)
        seed += 1
    return seeds


GRIPPERS = [6, 13]  # gripper dims of the 14-D action (left, right)


def blended_action(chunk: np.ndarray, i: int, prev: np.ndarray | None, used: int, blend_steps: int,
                   blend_grippers: bool = True) -> np.ndarray:
    """Action i of `chunk`, smoothstep-faded in from what `prev` planned for this moment (its action used + i).
    blend_grippers=False keeps the new chunk's gripper commands unblended."""
    if prev is None or i >= blend_steps or used + i >= len(prev):
        return chunk[i]
    x = (i + 1) / (blend_steps + 1)
    w = x * x * (3 - 2 * x)
    out = (1 - w) * prev[used + i] + w * chunk[i]
    if not blend_grippers:
        out[GRIPPERS] = chunk[i][GRIPPERS]
    return out


def home_actions(start: np.ndarray, home: np.ndarray, steps: int) -> np.ndarray:
    """(steps, D) commands gliding from `start` to `home` along a smoothstep, ending exactly at home."""
    x = np.arange(1, steps + 1, dtype=np.float32) / steps
    w = (x * x * (3 - 2 * x))[:, None]
    return ((1 - w) * start + w * home).astype(np.float32)


def _aligned(rec: dict, rec_state: list, executed: list) -> bool:
    """Recorded observations must cover every executed action (one per action, plus the final one)."""
    n = {len(rec[cam]) for cam in CAMERAS} | {len(rec_state)}
    if min(n) < len(executed):
        raise RuntimeError(f"rollout recording out of step: {sorted(n)} observations for {len(executed)} actions")
    return True


def run_episode(env, replay, policy, args: Args, seed: int, viewer: LiveViewer | None = None):
    obs = reset(env, replay, seed)
    if viewer is not None:
        viewer.show(env, f"seed {seed}: starting")
    home = np.asarray(env.get_state(), dtype=np.float32)  # this episode's start pose, grippers open
    chunks, chunk_frames, horizons, latency_ms, infer_ms = [], [], [], [], []
    executed, states, frames = [], [], []
    success, truncated, t = False, False, 0
    prev_chunk, prev_used = None, 0
    attempt_start, retry_frames, success_attempt = 0, [], None
    record = args.save_rollouts
    rec = {cam: [obs["images"][cam].transpose(1, 2, 0)] for cam in CAMERAS} if record else None
    rec_state = [np.asarray(obs["state"], dtype=np.float32)] if record else None
    while t < args.max_steps and not success:
        if (args.retry_after and len(retry_frames) < args.max_retries and executed
                and t - attempt_start >= args.retry_after):
            retry_frames.append(t)
            for action in home_actions(executed[-1], home, args.retry_home_steps):
                step_obs, _, terminated, truncated, info = env.step(action, render_obs=args.save_video)
                executed.append(action)
                states.append(np.asarray(env.get_state(), dtype=np.float32))
                if viewer is not None:
                    viewer.show(env, f"seed {seed}: retry {len(retry_frames)}, going home")
                if args.save_video and step_obs is not None:
                    frames.append(np.concatenate([step_obs["images"][c].transpose(1, 2, 0) for c in CAMERAS], axis=1))
                t += 1
                if info.get("task_success", False):
                    success = True
                if terminated or truncated or success or t >= args.max_steps:
                    break
            if truncated or success or t >= args.max_steps:
                if success:
                    success_attempt = len(retry_frames)
                break
            obs = env.get_obs()
            prev_chunk, prev_used = None, 0  # the old plan is not blended into the new attempt
            attempt_start = t
        t0 = time.perf_counter()
        resp = policy.infer(to_request(obs, args.prompt, t))
        latency_ms.append((time.perf_counter() - t0) * 1000)
        infer_ms.append(float(resp.get("server_timing", {}).get("infer_ms", np.nan)))
        chunk = np.asarray(resp["actions"], dtype=np.float32)
        chunks.append(chunk)
        chunk_frames.append(t)

        h = pace.horizon(chunk, args.pace_threshold, args.pace_max) if args.pace_threshold > 0 else args.execute_steps
        horizons.append(min(h, len(chunk)))
        n = min(h, len(chunk), args.max_steps - t)
        for i in range(n):
            last = i == n - 1
            action = blended_action(chunk, i, prev_chunk, prev_used, args.blend_steps, args.blend_grippers)
            step_obs, _, terminated, truncated, info = env.step(action, render_obs=last or args.save_video or record)
            if record and step_obs is not None:
                for cam in CAMERAS:
                    rec[cam].append(step_obs["images"][cam].transpose(1, 2, 0))
                rec_state.append(np.asarray(step_obs["state"], dtype=np.float32))
            executed.append(action)
            states.append(np.asarray(env.get_state(), dtype=np.float32))
            if viewer is not None:
                viewer.show(env, f"seed {seed}: step {t + 1}/{args.max_steps}  chunk {len(chunks)}"
                            f"{'  SUCCESS' if info.get('task_success', False) else ''}")
            if args.save_video and step_obs is not None:
                frames.append(np.concatenate([step_obs["images"][c].transpose(1, 2, 0) for c in CAMERAS], axis=1))
            if last and step_obs is not None:
                obs = step_obs
            t += 1
            if info.get("task_success", False):
                success = True
                success_attempt = len(retry_frames)
            if terminated or truncated:
                if step_obs is None:
                    obs = env.get_obs()
                break
        if truncated:
            break
        prev_chunk, prev_used = chunk, n

    return {
        "success": bool(success),
        "steps": t,
        "chunks": np.stack(chunks),
        "chunk_frames": np.asarray(chunk_frames),
        "horizons": np.asarray(horizons, dtype=np.int64),
        "executed": np.stack(executed),
        "states": np.stack(states),
        "latency_ms": np.asarray(latency_ms),
        "infer_ms": np.asarray(infer_ms),
        "frames": frames,
        "retry_frames": np.asarray(retry_frames, dtype=np.int64),
        "success_attempt": success_attempt,
        "rollout": None if not (record and success and _aligned(rec, rec_state, executed)) else {
            # row t: what the policy saw before action t, and action t (the observation after the last
            # action has no action and is dropped)
            **{cam: np.stack(rec[cam][: len(executed)]) for cam in CAMERAS},
            "state": np.stack(rec_state[: len(executed)]),
            "action": np.stack(executed).astype(np.float32),
        },
    }


def main(args: Args) -> None:
    from openpi_client import websocket_client_policy

    if args.blend_steps > args.execute_steps and args.pace_threshold <= 0:
        raise SystemExit(f"--blend-steps {args.blend_steps} is more than --execute-steps {args.execute_steps}")
    if args.save_rollouts and args.retry_after:
        raise SystemExit("--save-rollouts with --retry-after would record the glides home as behaviour to imitate")
    if args.retry_after and args.retry_after + args.retry_home_steps >= args.max_steps:
        raise SystemExit(f"--retry-after {args.retry_after} + --retry-home-steps {args.retry_home_steps} leaves no "
                         f"time for a second attempt within --max-steps {args.max_steps}")

    out = args.out / args.tag
    out.mkdir(parents=True, exist_ok=True)
    policy = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    print(f"server metadata: {policy.get_server_metadata()}")
    env, replay = make_env(args)
    viewer = LiveViewer(args.viser_port) if args.viser else None

    per_episode = []
    try:
        if args.seeds:
            seeds = list(args.seeds)
            args.num_episodes = len(seeds)
        else:
            seeds = [args.seed + k for k in range(args.num_episodes)] if replay else select_seeds(env, args)
        for k, seed in enumerate(seeds):
            r = run_episode(env, replay, policy, args, seed, viewer)
            m = {
                "episode": k,
                "seed": seed,
                "success": r["success"],
                "steps": r["steps"],
                "retries": int(len(r["retry_frames"])),
                "success_attempt": r["success_attempt"],
                "latency_ms_mean": float(r["latency_ms"].mean()),
                "infer_ms_mean": float(np.nanmean(r["infer_ms"])) if np.isfinite(r["infer_ms"]).any() else None,
                **trajectory_metrics(r["executed"], r["states"]),
                "horizon_mean": float(r["horizons"].mean()),
                **chunk_metrics(r["chunks"], r["horizons"]),
                **executed_jerk_split(r["executed"], r["chunk_frames"]),
            }
            per_episode.append(m)
            np.savez_compressed(out / f"episode_{k}.npz", **{key: r[key] for key in
                                ("chunks", "chunk_frames", "horizons", "executed", "states", "latency_ms",
                                 "infer_ms", "retry_frames")})
            if r["rollout"] is not None:
                np.savez_compressed(out / f"rollout_{k}.npz", **r["rollout"], seed=seed)
            if args.save_video and r["frames"]:
                import imageio.v2 as imageio

                imageio.mimsave(out / f"episode_{k}.mp4", r["frames"], fps=30)
            retry = f" retries={m['retries']} success_attempt={m['success_attempt']}" if args.retry_after else ""
            print(f"[{k + 1}/{args.num_episodes}] seed={seed} success={m['success']} steps={m['steps']}{retry} "
                  f"horizon={m['horizon_mean']:.1f} latency={m['latency_ms_mean']:.0f}ms jerk={m['jerk_rms']:.2f} atv={m['atv']:.5f} "
                  f"switch={m.get('switch_jump', float('nan')):.4f}", flush=True)
    finally:
        env.close()

    keys = ("horizon_mean", "latency_ms_mean", "jerk_rms", "atv", "intra_jerk_rms", "intra_atv", "switch_jump",
            "exec_jerk_rms", "exec_jerk_inside", "exec_jerk_switch")
    summary = {
        "tag": args.tag,
        "episodes": len(per_episode),
        "success_rate": float(np.mean([m["success"] for m in per_episode])),
        "success_first_attempt": float(np.mean([m["success_attempt"] == 0 for m in per_episode])),
        **{f"{key}": float(np.nanmean([m.get(key, np.nan) for m in per_episode])) for key in keys},
        "args": {k: str(v) for k, v in dataclasses.asdict(args).items()},
        "per_episode": per_episode,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if args.retry_after:
        print(f"\n{args.tag}: first attempt {summary['success_first_attempt']:.0%}, after retry "
              f"{summary['success_rate'] - summary['success_first_attempt']:+.0%}")
    print(f"\n{args.tag}: success {summary['success_rate']:.0%} over {len(per_episode)} episodes | "
          f"horizon {summary['horizon_mean']:.1f} | latency {summary['latency_ms_mean']:.0f} ms | JerkRMS {summary['jerk_rms']:.2f} | "
          f"ATV {summary['atv']:.5f} | switch jump {summary['switch_jump']:.4f}  -> {out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
