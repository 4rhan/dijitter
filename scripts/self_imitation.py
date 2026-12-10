"""Self-imitation: the policy's own successful rollouts become extra training data, then training resumes.

Why: π0.5 on the easy task succeeds about half the time, and an episode is decided by tiny drifts into
states the human demos never visit. A successful rollout passes through exactly those states and gets
out of them. Training on demos + successes teaches the policy to finish from where it actually drifts.

Steps (each one is a command; the box runs 1, 2 and 3):
  1. rollouts   eval_sim --save-rollouts on TRAINING worlds (seed >= 10000, disjoint from the eval
                worlds) writes rollout_<k>.npz for every success: raw camera frames, state and action,
                aligned like the demos (row t: what the policy saw before action t, and action t).
  2. build      rollouts -> a LeRobot dataset (encoded once, like the demos) merged with the demo dataset
                into <repo-id>. Its normalisation stats are replaced by the demo dataset's, exactly: LeRobot
                applies the training dataset's stats even when resuming, and the checkpoint learned with
                the demo stats.
  3. init-run   copies a checkpoint into a new run directory whose config points at the merged dataset and
                the new directory. scripts/train_lora.sh then resumes it: the easy run was configured for
                20k steps and stopped at 15k, so the resume finishes its learning-rate schedule
                (5.8e-6 decaying to 2.5e-6) on the new data.

  python scripts/self_imitation.py build --rollouts outputs/eval/si_rollouts_baseline --demos abc_easy --repo-id abc_easy_si
  python scripts/self_imitation.py init-run --src outputs/train/pi05_easy_lora/checkpoints/015000 \\
      --out outputs/train/pi05_easy_si --repo-id abc_easy_si
  OUT=outputs/train/pi05_easy_si STEPS=20000 SAVE_FREQ=1000 bash scripts/train_lora.sh
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abc_to_lerobot import CAMERA_KEYS, REPO, create_dataset  # noqa: E402

PROMPT = "sim_inhand transfer the item to other side"  # eval_sim.TRAIN_PROMPT, the demos' instruction


def convert_rollouts(files: list[str], repo_id: str, root: str, vcodec: str, tag: str = "") -> int:
    """Write rollout_<k>.npz files (in order) to a new LeRobot dataset at `root`; returns the frame count."""
    ds, frames, t0 = None, 0, time.perf_counter()
    for n, f in enumerate(files, 1):
        with np.load(f) as r:
            ep = {k: r[k] for k in ("top", "left", "right", "state", "action")}
        T = len(ep["action"])
        if ds is None:
            h, w = ep["top"].shape[1:3]
            ds = create_dataset(repo_id, Path(root), h, w, vcodec)
        for t in range(T):
            frame = {"observation.state": ep["state"][t], "action": ep["action"][t], "task": PROMPT}
            for cam, key in CAMERA_KEYS.items():
                frame[key] = ep[cam][t]
            ds.add_frame(frame)
        ds.save_episode()
        frames += T
        print(f"  {tag}[{n}/{len(files)}] {Path(f).parent.name}/{Path(f).name} T={T}  "
              f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    if hasattr(ds, "finalize"):
        ds.finalize()
    return frames


def stats_equal(a: dict, b: dict) -> list[str]:
    """Keys whose stats differ between two LeRobot stats dicts (empty = identical)."""
    bad = []
    for feat in sorted(set(a) | set(b)):
        for stat in sorted(set(a.get(feat, {})) | set(b.get(feat, {}))):
            x, y = a.get(feat, {}).get(stat), b.get(feat, {}).get(stat)
            if x is None or y is None or not np.allclose(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)):
                bad.append(f"{feat}.{stat}")
    return bad


def build(args) -> None:
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    root = args.root.expanduser()
    demos_root = (args.demos_root or root).expanduser() / args.demos
    out = root / args.repo_id
    files = sorted(str(f) for d in args.rollouts for f in Path(d).expanduser().glob("rollout_*.npz"))
    if not files:
        raise SystemExit(f"no rollout_*.npz under {args.rollouts}; run eval_sim with --save-rollouts first")
    if not (demos_root / "meta" / "stats.json").exists():
        raise SystemExit(f"{demos_root} is not a LeRobot dataset (no meta/stats.json)")
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"{out} exists; pass --overwrite to replace it")
        shutil.rmtree(out)

    shard_dir = root / f"{args.repo_id}.rollout_shards"
    shutil.rmtree(shard_dir, ignore_errors=True)
    workers = max(1, min(args.workers, len(files)))
    shards = [list(s) for s in np.array_split(np.array(files, dtype=object), workers)]
    ids = [f"{args.repo_id}_rollouts{i}" for i in range(workers)]
    roots = [shard_dir / i for i in ids]
    print(f"{len(files)} successful rollouts -> {workers} shard(s), then merged with {args.demos} into {out}")
    t0 = time.perf_counter()
    ctx = multiprocessing.get_context("spawn")  # the LeRobot writer starts threads, which do not survive a fork
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        jobs = [pool.submit(convert_rollouts, s, i, str(r), args.vcodec, f"shard{k} ")
                for k, (s, i, r) in enumerate(zip(shards, ids, roots, strict=True))]
        rollout_frames = sum(j.result() for j in jobs)

    aggregate_datasets([args.demos, *ids], args.repo_id, roots=[demos_root, *roots], aggr_root=out)
    shutil.rmtree(shard_dir)
    # The checkpoint learned with the demo stats, and LeRobot normalises with the training dataset's stats
    # even when resuming: keep them identical.
    shutil.copyfile(demos_root / "meta" / "stats.json", out / "meta" / "stats.json")

    demo_meta = LeRobotDatasetMetadata(args.demos, root=demos_root)
    meta = LeRobotDatasetMetadata(args.repo_id, root=out)
    bad = stats_equal(demo_meta.stats, meta.stats)
    if bad:
        raise SystemExit(f"merged stats differ from {args.demos}'s in {bad[:5]}")
    expected_eps, expected_frames = demo_meta.total_episodes + len(files), demo_meta.total_frames + rollout_frames
    if (meta.total_episodes, meta.total_frames) != (expected_eps, expected_frames):
        raise SystemExit(f"merged dataset has {meta.total_episodes} episodes / {meta.total_frames} frames, "
                         f"expected {expected_eps} / {expected_frames}")
    share = rollout_frames / meta.total_frames
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min: {meta.total_episodes} episodes "
          f"({demo_meta.total_episodes} demos + {len(files)} rollouts), {meta.total_frames} frames "
          f"({share:.0%} from rollouts); stats identical to {args.demos}'s")


def init_run(args) -> None:
    src, out = args.src.expanduser(), args.out.expanduser()
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new --out (train_lora.sh resumes whatever is there)")
    if not (src / "pretrained_model" / "train_config.json").exists() or not (src / "training_state").is_dir():
        raise SystemExit(f"{src} is not a full LeRobot checkpoint (pretrained_model/ + training_state/)")
    dst = out / "checkpoints" / src.name
    shutil.copytree(src, dst)
    os.symlink(src.name, out / "checkpoints" / "last")
    cfg_file = dst / "pretrained_model" / "train_config.json"
    cfg = json.loads(cfg_file.read_text())
    old = cfg["dataset"]["repo_id"]
    cfg["dataset"]["repo_id"] = args.repo_id
    cfg["dataset"]["root"] = str(args.root / args.repo_id)
    cfg["output_dir"] = str(out)
    cfg_file.write_text(json.dumps(cfg, indent=4))
    sched = json.loads((dst / "training_state" / "scheduler_state.json").read_text())
    step = json.loads((dst / "training_state" / "training_step.json").read_text())["step"]
    print(f"{out}: resumes step {step} of {cfg['steps']} (lr now {sched['_last_lr'][0]:.2e}, decaying to "
          f"{cfg['policy']['scheduler_decay_lr']:.1e} at step {cfg['policy']['scheduler_decay_steps']}); "
          f"dataset {old} -> {args.repo_id}")
    print(f"next: OUT={out} STEPS={cfg['steps']} SAVE_FREQ=1000 bash scripts/train_lora.sh")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="rollouts -> LeRobot dataset, merged with the demos, demo stats")
    b.add_argument("--rollouts", type=Path, nargs="+", required=True, help="eval run dirs holding rollout_*.npz")
    b.add_argument("--demos", default="abc_easy", help="the demo dataset the checkpoint was trained on")
    b.add_argument("--repo-id", default="abc_easy_si")
    b.add_argument("--root", type=Path, default=REPO / "data" / "lerobot")
    b.add_argument("--demos-root", type=Path, default=None, help="parent of the demo dataset (default: --root)")
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--vcodec", default="h264")
    b.add_argument("--overwrite", action="store_true")
    i = sub.add_parser("init-run", help="copy a checkpoint into a new run that resumes on the merged dataset")
    i.add_argument("--src", type=Path, required=True, help="a checkpoints/<step> dir of the run to continue")
    i.add_argument("--out", type=Path, required=True)
    i.add_argument("--repo-id", default="abc_easy_si")
    i.add_argument("--root", type=Path, default=Path("data/lerobot"), help="as written into the config (relative to the repo)")
    args = ap.parse_args()
    build(args) if args.cmd == "build" else init_run(args)


if __name__ == "__main__":
    main()
