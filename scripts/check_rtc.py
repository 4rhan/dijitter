"""Check RTC (scripts/rtc_pi05.py) on a trained checkpoint, offline, on pairs of recorded frames.

For each pair: chunk A at frame f; then at frame f + execute, chunk B with RTC off and with each RTC
setting, on the same noise. RTC is guided by A's unexecuted rest, A[execute:], as in the closed loop.
Demo frames stand in for a rollout (the arm at f + execute is where the demo went, not where A led), so
this checks mechanics and direction; the closed-loop eval gives the real numbers.

  1. RTC on with no leftover reproduces plain pi0.5 exactly (same noise).
  2. switch gap |B[0] - A[execute]|, the jump the robot would get at the switch: should drop.
  3. overlap gap over the guided steps, drift past the horizon (how far RTC moves the free part of the
     chunk from plain pi0.5), intra-chunk JerkRMS (should not blow up), ms per chunk (vjp: one
     backward pass per denoising step), peak GPU memory.

Settings are mode/schedule/horizon/beta, mode = identity (LeRobot's shortcut) or vjp (paper).

  python scripts/check_rtc.py --checkpoint outputs/train/pi05_easy_lora/checkpoints/015000/pretrained_model
  python scripts/check_rtc.py --checkpoint ... --settings identity/LINEAR/10/5 vjp/LINEAR/10/5
LINEAR/10 weighs the old plan like eval_sim --blend-steps 10; see scripts/rtc_pi05.py.
"""

from __future__ import annotations

import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import torch
import tyro

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtc_pi05  # noqa: E402
from abc_to_lerobot import REPO  # noqa: E402
from metrics import ARM_INDICES, chunk_metrics  # noqa: E402
from serve_pi05 import Args as ServeArgs  # noqa: E402
from serve_pi05 import load  # noqa: E402


@dataclasses.dataclass
class Args:
    checkpoint: Path
    repo_id: str = "abc_easy"
    root: Path = REPO / "data" / "lerobot"
    settings: tuple[str, ...] = ("identity/LINEAR/10/5", "identity/LINEAR/10/10", "identity/EXP/10/5",
                                 "identity/EXP/25/5", "vjp/LINEAR/10/5")
    execute: int = 25
    """Actions of chunk A executed before chunk B (eval_sim --execute-steps)."""
    episodes: tuple[int, ...] = (0, 10, 20, 30)
    frames_per_episode: int = 4
    seed: int = 0


def parse(spec: str) -> dict:
    mode, schedule, horizon, beta = spec.split("/")
    if mode not in ("identity", "vjp"):
        raise SystemExit(f"setting {spec!r}: mode must be identity or vjp")
    return dict(vjp=mode == "vjp", schedule=schedule.upper(), horizon=int(horizon), beta=float(beta))


def arm(x: np.ndarray) -> np.ndarray:
    return x[..., ARM_INDICES]


def main(args: Args) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    policy, pre, post, cfg = load(ServeArgs(checkpoint=args.checkpoint, repo_id=args.repo_id, root=args.root))
    ds = LeRobotDataset(args.repo_id, root=args.root.expanduser() / args.repo_id)
    pairs = []
    for ep in args.episodes:
        start = int(ds.meta.episodes["dataset_from_index"][ep])
        length = int(ds.meta.episodes["length"][ep])
        for t in np.linspace(0, length - args.execute - 60, args.frames_per_episode).astype(int):
            pick = lambda i: {k: v for k, v in ds[start + int(i)].items() if k.startswith("observation.") or k == "task"}  # noqa: E731
            pairs.append((pick(t), pick(t + args.execute)))
    print(f"{len(pairs)} frame pairs, {args.execute} actions apart, {cfg.num_inference_steps} denoising steps")

    def predict(frame, seed, leftover=None, horizon=None):
        torch.manual_seed(seed)
        kwargs = {} if horizon is None else dict(prev_chunk_left_over=leftover, inference_delay=0,
                                                 execution_horizon=horizon)
        with torch.no_grad():
            norm = policy.predict_action_chunk(pre(dict(frame)), **kwargs)
            return norm.clone(), post(norm.clone()).float().cpu().numpy()[0]

    rtc_pi05.set_rtc(policy, None)
    olds = [predict(fa, args.seed + i) for i, (fa, _) in enumerate(pairs)]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    plain = np.stack([predict(fb, args.seed + 1000 + i)[1] for i, (_, fb) in enumerate(pairs)])
    torch.cuda.synchronize()
    plain_ms = (time.perf_counter() - t0) / len(pairs) * 1000
    plain_gib = torch.cuda.max_memory_allocated() / 2**30
    old = np.stack([o[1] for o in olds])
    ex = args.execute

    def gaps(new: np.ndarray, horizon: int) -> tuple[float, float]:
        switch = np.abs(arm(new[:, 0]) - arm(old[:, ex])).mean()
        h = min(horizon, old.shape[1] - ex)
        overlap = np.abs(arm(new[:, :h]) - arm(old[:, ex : ex + h])).mean()
        return float(switch), float(overlap)

    def jerk(chunks: np.ndarray) -> float:
        return float(np.mean([chunk_metrics(c[None], executed_steps=len(c))["intra_jerk_rms"] for c in chunks]))

    failures = []
    base_switch, _ = gaps(plain, 1)
    print(f"\n{'setting':<22}{'switch gap rad':>15}{'overlap gap (plain)':>21}{'drift past h':>14}{'JerkRMS':>9}{'ms':>7}{'GiB':>6}")
    print(f"{'plain pi0.5':<22}{base_switch:>15.4f}{'':>21}{'':>14}{jerk(plain):>9.1f}{plain_ms:>7.0f}{plain_gib:>6.1f}")

    for spec in args.settings:
        s = parse(spec)
        rtc_pi05.set_rtc(policy, s["horizon"], s["beta"], s["schedule"], s["vjp"])
        same = predict(pairs[0][1], args.seed + 1000, None, s["horizon"])[1]
        if not np.array_equal(same, plain[0]):
            failures.append(f"{spec}: RTC with no leftover differs from plain by {np.abs(same - plain[0]).max():.2e}")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        new = np.stack([predict(fb, args.seed + 1000 + i, olds[i][0][:, ex:], s["horizon"])[1]
                        for i, (_, fb) in enumerate(pairs)])
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / len(pairs) * 1000
        gib = torch.cuda.max_memory_allocated() / 2**30
        switch, overlap = gaps(new, s["horizon"])
        _, plain_overlap = gaps(plain, s["horizon"])
        drift = float(np.abs(arm(new[:, s["horizon"]:]) - arm(plain[:, s["horizon"]:])).mean())
        both = f"{overlap:.4f} ({plain_overlap:.4f})"
        print(f"{spec:<22}{switch:>15.4f}{both:>21}{drift:>14.4f}{jerk(new):>9.1f}{ms:>7.0f}{gib:>6.1f}")
        if not switch < base_switch:
            failures.append(f"{spec}: switch gap {switch:.4f} not below plain {base_switch:.4f}")
    rtc_pi05.set_rtc(policy, None)

    if failures:
        print("\nFAIL\n  " + "\n  ".join(failures))
        raise SystemExit(1)
    print("\nPASS")


if __name__ == "__main__":
    main(tyro.cli(Args))
