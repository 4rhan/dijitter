"""CPU checks of scripts/rtc_pi05.py with a stub denoiser in place of pi0.5 (no model, no GPU, ~1 s).

The stub is the exact flow-matching velocity for Gaussian data x0 ~ N(a, s^2) in pi0.5's convention
(x_t = t noise + (1 - t) x0, v = noise - x0, t from 1 to 0), so the clean-chunk estimate depends on x_t
and the VJP mode has something to differentiate. Each check exits non-zero on failure.

  1. no leftover: RTC returns the plain velocity, bit for bit
  2. identity mode reproduces LeRobot's own RTCProcessor exactly
  3. both modes pull the first steps toward the old plan, fading along the soft mask, and leave the
     steps past the horizon alone
  4. the VJP mode differs from the identity mode
  5. the identity-mode pull grows with beta
  6. ChunkMemory: leftover after k executed steps, None at an episode start or after the chunk ran out

  python scripts/test_rtc.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rtc_pi05 import ChunkMemory, GuidedRTCProcessor  # noqa: E402

from lerobot.configs.types import RTCAttentionSchedule  # noqa: E402
from lerobot.policies.rtc.configuration_rtc import RTCConfig  # noqa: E402
from lerobot.policies.rtc.modeling_rtc import RTCProcessor  # noqa: E402

T, A, STEPS, S = 50, 32, 10, 0.5
failures = []


def check(ok: bool, what: str) -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {what}")
    if not ok:
        failures.append(what)


def gaussian_velocity(a: torch.Tensor):
    def v(x: torch.Tensor, t: float) -> torch.Tensor:
        var = t**2 + (1 - t) ** 2 * S**2
        centred = x - (1 - t) * a
        e_noise = t / var * centred
        e_x0 = a + (1 - t) * S**2 / var * centred
        return e_noise - e_x0
    return v


def sample(v, noise, processor=None, prev=None, horizon=10, delay=0):
    """pi0.5's sample_actions loop around a stub velocity."""
    x, dt = noise.clone(), -1.0 / STEPS
    for step in range(STEPS):
        t = 1.0 + step * dt
        call = lambda xx, t=t: v(xx, t)  # noqa: E731
        vt = call(x) if processor is None else processor.denoise_step(x, prev, delay, t, call, horizon)
        x = x + dt * vt
    return x


def config(beta=5.0, schedule="EXP", horizon=10):
    return RTCConfig(enabled=True, prefix_attention_schedule=RTCAttentionSchedule[schedule],
                     max_guidance_weight=beta, execution_horizon=horizon)


def main() -> None:
    g = torch.Generator().manual_seed(0)
    a = torch.randn(1, T, A, generator=g)
    noise = torch.randn(1, T, A, generator=g)
    prev = a[:, :25] + 0.3 * torch.randn(1, 25, A, generator=g)  # an old plan that disagrees with a
    v, horizon = gaussian_velocity(a), 10

    plain = sample(v, noise)
    x_t, t = torch.randn(1, T, A, generator=g), 0.7
    for vjp in (False, True):
        proc = GuidedRTCProcessor(config(), vjp=vjp)
        out = proc.denoise_step(x_t, None, 0, t, lambda xx: v(xx, t), horizon)
        check(torch.equal(out, v(x_t, t)), f"{'vjp' if vjp else 'identity'}: no leftover gives the plain velocity")

    for schedule in ("EXP", "LINEAR"):
        ours = GuidedRTCProcessor(config(schedule=schedule), vjp=False)
        theirs = RTCProcessor(config(schedule=schedule))
        for t in (1.0, 0.7, 0.1):
            o = ours.denoise_step(x_t, prev, 0, t, lambda xx, t=t: v(xx, t), horizon)
            r = theirs.denoise_step(x_t, prev, 0, t, lambda xx, t=t: v(xx, t), horizon)
            check(torch.allclose(o, r, atol=1e-5), f"identity {schedule} t={t}: matches LeRobot RTCProcessor "
                                                   f"(max diff {(o - r).abs().max():.1e})")

    results = {}
    for vjp in (False, True):
        name = "vjp" if vjp else "identity"
        out = sample(v, noise, GuidedRTCProcessor(config(), vjp=vjp), prev, horizon)
        results[name] = out
        # Fraction of the plain chunk's gap to the old plan left at each guided step: small where the
        # soft mask is near 1, growing to ~1 as the mask decays to 0 at the horizon.
        left = [float((out[:, i] - prev[:, i]).abs().mean() / (plain[:, i] - prev[:, i]).abs().mean())
                for i in range(horizon)]
        check(left[0] < 0.35, f"{name}: first action pulled to the old plan's ({left[0]:.0%} of the gap left)")
        check(all(x < y for x, y in zip(left, left[1:])) and left[-1] < 1.0,
              f"{name}: pull fades along the soft mask (gap left {left[0]:.2f} -> {left[-1]:.2f})")
        tail = (out[:, horizon:] - plain[:, horizon:]).abs().max()
        check(tail < 1e-5, f"{name}: steps past the horizon unchanged (max diff {tail:.1e})")
    d = (results["vjp"] - results["identity"]).abs().max()
    check(d > 1e-3, f"vjp and identity modes differ (max diff {d:.3f})")

    gaps = []
    for beta in (1.0, 5.0, 10.0):
        out = sample(v, noise, GuidedRTCProcessor(config(beta=beta)), prev, horizon)
        gaps.append(float((out[:, :horizon] - prev[:, :horizon]).abs().mean()))
    check(gaps[0] > gaps[1] > gaps[2], f"identity: larger beta pulls harder (gap at beta 1/5/10: "
                                       f"{', '.join(f'{x:.3f}' for x in gaps)})")

    mem = ChunkMemory()
    chunk = torch.arange(T, dtype=torch.float32).view(1, T, 1)
    check(mem.leftover(0) is None, "memory: nothing before the first chunk")
    mem.store(chunk, 100)
    left = mem.leftover(125)
    check(left is not None and left.shape[1] == 25 and float(left[0, 0, 0]) == 25.0,
          "memory: after 25 executed steps the leftover starts at the old chunk's step 25")
    check(mem.leftover(0) is None and mem.leftover(100) is None, "memory: a new episode (frame 0) starts fresh")
    check(mem.leftover(150) is None, "memory: nothing left once the old chunk is used up")
    chunk[0, 30, 0] = -1.0
    check(float(mem.leftover(125)[0, 5, 0]) == 30.0, "memory: stores a copy, not the caller's tensor")

    if failures:
        raise SystemExit(f"{len(failures)} check(s) failed")
    print("all RTC checks passed")


if __name__ == "__main__":
    main()
