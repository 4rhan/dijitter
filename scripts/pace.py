"""PACE: phase-aware chunk execution (Nie et al., arXiv 2606.00537, NeurIPS 2026), on the output chunk only.

Instead of executing a fixed number of actions from each predicted chunk, execute up to the end of the
current motion phase: the first clear valley in the chunk's joint speed. No training, no extra samples,
no model internals; the only task-specific number is the threshold delta_T, calibrated from the demos.

Per arm b (6 joint commands, grippers excluded), for a chunk q_1..q_L (paper's 1-based notation):
  Eq. 3   v_j = f_s * ||q_{j+1} - q_j||_2,  j = 1..L-1, then Savitzky-Golay smoothing (window 11, order 3)
  valleys local minima of the smoothed speed, at least d_min = 10 steps apart
  Eq. 4-5 Delta(r) = min(max_{j<=r} v_j - v_1, max_{j<=r} v_j - v_r)    (the speed rose, then fell into r)
  Alg. 1  h_b = the first valley r (in time) with Delta(r) >= delta_T, else H_max
  Eq. 7-8 h = min(h_left, h_right, H_max, L)     (a phase change on either arm is a reason to replan)
  Eq. 9-10 delta_T = 5th percentile of the positive Delta(s) of the segments that the same valleys cut the
          training demos into (both arms pooled)

Defaults are the paper's (Table 6, pi0.5 on RoboTwin): L = H_max = 50, window 11 / order 3, d_min 10, rho 5.
f_s is our control rate (30 Hz); delta_T is calibrated at the same rate, so it only rescales both sides.

Details the paper leaves open, and what this file does:
  - h = r executes the r actions q_1..q_r: the chunk is cut where its slow segment begins.
  - "local minimum" and the spacing rule: as scipy.signal.find_peaks on -v with distance=d_min (interior
    points only, a flat valley counts once at its middle; among valleys closer than d_min it keeps the
    deeper one).
  - Savitzky-Golay edges: as scipy's default (mode="interp": polynomial fits over the first and last
    windows).
  Both are reimplemented here in numpy (scipy is not in the project's env); scripts/test_pace.py checks
  them against scipy when it is installed.
  - Calibration segments: each demo is cut at its valleys, with its first and last speed sample as the
    outer boundaries; Delta(s) of every segment, both arms, all demos; numpy's linear percentile.

  python scripts/pace.py calibrate --repo-id abc_easy      # prints delta_T, the eval_sim flag to use
  python scripts/pace.py chunks --run outputs/eval/easy_015000_baseline --threshold <delta_T>
      # offline: the horizons PACE would have picked on the chunks a fixed-horizon run recorded
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ((0, 1, 2, 3, 4, 5), (7, 8, 9, 10, 11, 12))  # left / right arm joints of the 14-D action
FS = 30.0
WINDOW, ORDER = 11, 3
D_MIN = 10
RHO = 5.0
H_MAX = 50


def savgol(x: np.ndarray, window: int = WINDOW, order: int = ORDER) -> np.ndarray:
    """scipy.signal.savgol_filter(x, window, order) with its default mode="interp" (window odd)."""
    m = window // 2
    t = np.arange(-m, m + 1, dtype=np.float64)
    coeffs = np.linalg.pinv(np.vander(t, order + 1, increasing=True))[0]  # least-squares value at t = 0
    y = np.convolve(x, coeffs[::-1], mode="same")
    k = np.arange(window, dtype=np.float64)
    for sl, at in ((slice(0, window), slice(0, m)), (slice(len(x) - window, len(x)), slice(len(x) - m, len(x)))):
        poly = np.polyfit(k, x[sl], order)  # interp edges: fit the first/last window, evaluate inside it
        y[at] = np.polyval(poly, np.arange(len(x))[at] - sl.start)
    return y


def speed(q: np.ndarray, fs: float = FS) -> np.ndarray:
    """Eq. 3, smoothed: q (T, 6) joint commands -> (T-1,) Savitzky-Golay-smoothed joint speed."""
    v = fs * np.linalg.norm(np.diff(q.astype(np.float64), axis=0), axis=1)
    return savgol(v) if len(v) >= WINDOW else v


def valleys(v: np.ndarray, d_min: int = D_MIN) -> np.ndarray:
    """0-based indices of the local minima of v, at least d_min apart: scipy.signal.find_peaks(-v,
    distance=d_min) (a flat minimum counts at its middle, rounded down; the deeper of two close ones wins)."""
    x = -np.asarray(v, dtype=np.float64)
    peaks, i, n = [], 1, len(x)
    while i < n - 1:
        if x[i - 1] < x[i]:
            j = i
            while j + 1 < n - 1 and x[j + 1] == x[i]:  # walk a plateau
                j += 1
            if x[j + 1] < x[i]:
                peaks.append((i + j) // 2)
            i = j + 1
        else:
            i += 1
    peaks = np.asarray(peaks, dtype=np.int64)
    if len(peaks) < 2 or d_min <= 1:
        return peaks
    keep = np.ones(len(peaks), dtype=bool)
    for k in np.argsort(x[peaks], kind="stable")[::-1]:  # highest first, as scipy (ties: later index first)
        if not keep[k]:
            continue
        near = np.abs(peaks - peaks[k]) < d_min
        near[k] = False
        keep[near] = False
    return peaks[keep]


def contrast(v: np.ndarray, u: int, w: int) -> float:
    """Eq. 9 (Eq. 5 with u = 0): how far the speed rose above both ends of v[u..w]."""
    m = v[u : w + 1].max()
    return float(min(m - v[u], m - v[w]))


def arm_horizon(q: np.ndarray, threshold: float, h_max: int = H_MAX, fs: float = FS) -> int:
    """Algorithm 1 for one arm: the first accepted valley, as an action count, else h_max."""
    v = speed(q, fs)
    for r in valleys(v):
        h = int(r) + 1  # valley at speed sample r (0-based) = paper's r + 1 -> execute actions 0..r
        if h > h_max:
            break
        if contrast(v, 0, int(r)) >= threshold:
            return h
    return h_max


def horizon(chunk: np.ndarray, threshold: float, h_max: int = H_MAX, fs: float = FS) -> int:
    """Eq. 7-8: actions to execute from this (L, 14) chunk."""
    hs = [arm_horizon(chunk[:, list(arm)], threshold, h_max, fs) for arm in ARMS]
    return max(1, min(*hs, h_max, len(chunk)))


def segment_contrasts(actions: np.ndarray, fs: float = FS) -> list[float]:
    """Eq. 9 for the segments the valleys cut one demo into, both arms; positive values only."""
    out = []
    for arm in ARMS:
        v = speed(actions[:, list(arm)], fs)
        bounds = [0, *valleys(v).tolist(), len(v) - 1]
        out += [d for u, w in zip(bounds[:-1], bounds[1:]) if w > u and (d := contrast(v, u, w)) > 0]
    return out


def calibrate(episodes: list[np.ndarray], rho: float = RHO, fs: float = FS) -> tuple[float, np.ndarray]:
    """Eq. 10: delta_T = rho-th percentile of the positive segment contrasts over all demos."""
    d = np.asarray([c for a in episodes for c in segment_contrasts(a, fs)])
    return float(np.percentile(d, rho)), d


def load_actions(root: Path) -> list[np.ndarray]:
    """Per-episode (T, 14) actions of a LeRobot v3 dataset, from its parquet files (no video decoding)."""
    import pyarrow.parquet as pq

    eps: dict[int, list] = {}
    for f in sorted((root / "data").glob("chunk-*/file-*.parquet")):
        t = pq.read_table(f, columns=["episode_index", "frame_index", "action"]).to_pydict()
        for e, i, a in zip(t["episode_index"], t["frame_index"], t["action"], strict=True):
            eps.setdefault(int(e), []).append((int(i), a))
    if not eps:
        raise SystemExit(f"no parquet files under {root / 'data'}")
    return [np.asarray([a for _, a in sorted(rows)], dtype=np.float64) for _, rows in sorted(eps.items())]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="delta_T from a LeRobot dataset's demo actions (Eq. 10)")
    c.add_argument("--repo-id", default="abc_easy")
    c.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "lerobot")
    c.add_argument("--rho", type=float, default=RHO)
    c.add_argument("--chunk-check", type=int, default=50, help="also report the horizons PACE would pick on "
                   "50-step windows of the demos at this threshold (0 = skip)")
    k = sub.add_parser("chunks", help="PACE horizons on the chunks an eval run saved (episode_*.npz)")
    k.add_argument("--run", type=Path, required=True)
    k.add_argument("--threshold", type=float, required=True)
    args = ap.parse_args()
    if args.cmd == "chunks":
        hs = []
        for f in sorted(args.run.glob("episode_*.npz")):
            with np.load(f) as ep:
                hs += [horizon(c, args.threshold) for c in ep["chunks"]]
        if not hs:
            raise SystemExit(f"no episode_*.npz with chunks under {args.run}")
        hs = np.asarray(hs)
        hist = np.bincount(np.minimum(hs, 50) // 5, minlength=11)
        print(f"{len(hs)} chunks: horizon mean {hs.mean():.1f}, median {np.median(hs):.0f}, full chunk "
              f"{np.mean(hs == H_MAX):.0%}, <10 steps {np.mean(hs < 10):.0%}")
        print("histogram (5-step bins from 0):", " ".join(str(x) for x in hist))
        return

    eps = load_actions(args.root / args.repo_id)
    thr, d = calibrate(eps, args.rho)
    q = np.percentile(d, [5, 25, 50, 75, 95])
    print(f"{args.repo_id}: {len(eps)} demos, {len(d)} positive segment contrasts "
          f"(p5/25/50/75/95 = {' / '.join(f'{x:.3f}' for x in q)})")
    print(f"delta_T (p{args.rho:g}) = {thr:.4f}")
    result = {"repo_id": args.repo_id, "rho": args.rho, "delta_T": thr, "demos": len(eps), "segments": len(d)}
    if args.chunk_check:
        L = args.chunk_check
        hs = [horizon(a[s : s + L], thr) for a in eps for s in range(0, len(a) - L + 1, 10)]
        hs = np.asarray(hs)
        print(f"horizon on demo windows of {L}: mean {hs.mean():.1f}, median {np.median(hs):.0f}, "
              f"full-chunk {np.mean(hs == min(H_MAX, L)):.0%}, <10 steps {np.mean(hs < 10):.0%}")
        result["demo_window_horizon_mean"] = float(hs.mean())
    print(json.dumps(result))
    print(f"eval flag: --pace-threshold {thr:.4f}")


if __name__ == "__main__":
    main()
