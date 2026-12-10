"""CPU checks of scripts/pace.py on synthetic chunks (no model, no sim, <1 s). Exits non-zero on failure.

  1. reach-stop-reach on one arm: the horizon ends at the stop (the valley between the two motions)
  2. a chunk that is one smooth motion (no valley), or a stationary chunk: H_max, the full chunk
  3. a threshold above the valley's contrast rejects it: H_max
  4. two arms: the earlier accepted valley wins (Eq. 7), whichever arm it is on
  5. grippers are ignored: a gripper close in the middle of a smooth arm motion does not cut the chunk
  6. calibration: delta_T is the 5th percentile of the demos' positive segment contrasts
  7. (if scipy is installed) the numpy Savitzky-Golay filter and valley finder equal scipy's

  python scripts/test_pace.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pace  # noqa: E402

L = 50


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        sys.exit(1)


def motion(stops: list[int], length: int = L, amp: float = 0.4) -> np.ndarray:
    """(length,) joint position that moves between rest points at `stops` (bell-shaped speed per move)."""
    bounds = [0, *stops, length - 1]
    q, pos = np.zeros(length), 0.0
    for a, b in zip(bounds[:-1], bounds[1:]):
        x = np.linspace(0, 1, b - a + 1)
        q[a : b + 1] = pos + amp * (x * x * (3 - 2 * x))
        pos += amp
    return q


def chunk(left: np.ndarray | None = None, right: np.ndarray | None = None) -> np.ndarray:
    c = np.zeros((L, 14))
    for arm, q in zip(pace.ARMS, (left, right)):
        if q is not None:
            c[:, list(arm)] = q[:, None] * np.linspace(1, 0.5, 6)  # all six joints move together
    return c


def main() -> None:
    thr = 0.05
    h = pace.horizon(chunk(left=motion([20])), thr)
    check(abs(h - 20) <= 2, f"reach-stop-reach, stop at 20: horizon {h}")

    check(pace.horizon(chunk(left=motion([])), thr) == L, "one smooth motion: full chunk")
    check(pace.horizon(chunk(), thr) == L, "stationary chunk: full chunk")
    check(pace.horizon(chunk(left=motion([20])), 1e6) == L, "threshold above every contrast: full chunk")
    check(pace.horizon(chunk(left=motion([20])), thr, h_max=15) == 15, "valley past H_max: H_max")

    h_l = pace.horizon(chunk(left=motion([32]), right=motion([18])), thr)
    h_r = pace.horizon(chunk(left=motion([18]), right=motion([32])), thr)
    check(abs(h_l - 18) <= 2 and h_l == h_r, f"two arms: the earlier stop wins on either arm ({h_l}, {h_r})")

    c = chunk(left=motion([]))
    c[25:, 6] = 1.0  # left gripper closes mid-chunk
    check(pace.horizon(c, thr) == L, "a gripper event alone does not cut the chunk")

    rng = np.random.default_rng(0)
    demos = [np.concatenate([chunk(left=motion([20]), right=motion([30])) for _ in range(4)])
             + 1e-4 * rng.standard_normal((4 * L, 14)) for _ in range(5)]
    delta, d = pace.calibrate(demos)
    check(d.size > 0 and (d > 0).all() and np.isclose(delta, np.percentile(d, 5)),
          f"calibration: delta_T {delta:.4f} = p5 of {d.size} positive contrasts")

    try:
        from scipy.signal import find_peaks, savgol_filter
    except ImportError:
        print("skip numpy-vs-scipy checks (no scipy)")
        return
    # Plateaus are checked without the spacing rule: between two equally deep valleys closer than d_min,
    # scipy's choice depends on an unstable sort (real smoothed speeds never tie exactly).
    sg = vl = 0
    for trial in range(300):
        n = int(rng.integers(11, 200))
        x = rng.standard_normal(n).cumsum()
        sg = max(sg, float(np.abs(pace.savgol(x) - savgol_filter(x, pace.WINDOW, pace.ORDER)).max()))
        for d in (1, 5, 10):
            vl += not np.array_equal(pace.valleys(x, d), find_peaks(-x, distance=d)[0])
        flat = np.round(rng.standard_normal(n), 1)
        vl += not np.array_equal(pace.valleys(flat, 1), find_peaks(-flat)[0])
    check(sg < 1e-9, f"savgol equals scipy's (max diff {sg:.1e} over 300 signals)")
    check(vl == 0, f"valleys equal scipy's find_peaks (plateaus, spacing 5/10) ({vl} mismatches over 1200 cases)")


if __name__ == "__main__":
    main()
