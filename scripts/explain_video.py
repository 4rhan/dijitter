"""One world, two eval runs, side by side: an explainer video for people who have not seen the project.

Each column shows the main (top) camera large, both wrist cameras under it, and a live graph of how fast
the arms are commanded to move, with a tick at every re-plan (a new chunk from the policy). Plain chunk
switching shows a speed spike at the ticks; blending does not. A title card explains the setup, the
columns turn green/red when an episode ends, and once one side has ended the rest plays fast-forwarded.
An end card gives the outcome and the executed jerk of both.

Inputs are two eval_sim.py runs made with --save-video on the same world (eval_sim.py --seeds ...):

  python scripts/explain_video.py --left "Plain pi0.5=outputs/eval/vid15k_baseline" \\
      --right "pi0.5 + blend 10=outputs/eval/vid15k_blend10_baseline" --seed 46 \\
      --out outputs/eval/explain/seed46_plain_vs_blend10.mp4

--short makes a ~10 s 1280x720 clip for social media instead: one caption line, the main camera and the
speed graph per side, real time until the first side ends, then a 1.5 s hold on the result. No cards.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 30
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
BG, PANEL, TEXT, DIM = (18, 18, 22), (32, 32, 38), (235, 235, 240), (150, 150, 160)
GREEN, RED, BLUE, ORANGE = (46, 160, 67), (200, 55, 55), (90, 160, 255), (255, 160, 60)
COL_W = 672  # 3 x 224 camera pixels
CAM_H, CAM_W = 168, 224
TOP_H = COL_W * CAM_H // CAM_W  # 504: the top camera at 3x
WRIST_H = (COL_W // 2) * CAM_H // CAM_W  # 252: each wrist camera at 1.5x
STATUS_H, PLOT_H, HEADER_H, GAP = 56, 176, 72, 16
WINDOW = 180  # graph shows the last 6 s


def font(size: int, bold: bool = False):
    names = ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"] if bold else ["DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


class Run:
    def __init__(self, spec: str, seed: int):
        self.name, _, path = spec.rpartition("=")
        if not self.name:
            raise SystemExit(f"--left/--right need 'LABEL=EVAL_DIR', got {spec!r}")
        d = Path(path)
        eps = {e["seed"]: e for e in json.loads((d / "summary.json").read_text())["per_episode"]}
        if seed not in eps:
            raise SystemExit(f"seed {seed} is not in {d} (it has {sorted(eps)})")
        self.ep = eps[seed]
        video = d / f"episode_{self.ep['episode']}.mp4"
        if not video.exists():
            raise SystemExit(f"{video} missing: re-run that eval with --save-video")
        with np.load(d / f"episode_{self.ep['episode']}.npz") as z:
            executed, self.switches = z["executed"], set(int(s) for s in z["chunk_frames"][1:])
        # commanded arm speed (rad/s, all 12 arm joints): spikes where a new chunk takes over
        self.speed = np.concatenate([[0.0], FPS * np.linalg.norm(np.diff(executed[:, ARM], axis=0), axis=1)])
        self.frames = [self._split(np.asarray(f)) for f in imageio.mimread(video, memtest=False)]
        self.steps, self.success = int(self.ep["steps"]), bool(self.ep["success"])
        if "exec_jerk_rms" in self.ep:
            self.jerk = float(self.ep["exec_jerk_rms"])
        else:
            self.jerk = float(np.sqrt(np.mean((np.diff(executed[:, ARM], n=3, axis=0) * FPS**3) ** 2)))

    @staticmethod
    def _split(strip: np.ndarray) -> list[Image.Image]:
        """eval_sim's top|left|right strip (imageio may have resized it) -> three camera images."""
        img = Image.fromarray(strip).resize((3 * CAM_W, CAM_H), Image.BILINEAR)
        return [img.crop((k * CAM_W, 0, (k + 1) * CAM_W, CAM_H)) for k in range(3)]

    def verdict(self) -> str:
        secs = self.steps / FPS
        return f"SUCCESS in {secs:.1f} s" if self.success else f"FAILED (gave up at {secs:.0f} s)"


def column(run: Run, t: int, y_max: float) -> Image.Image:
    h = STATUS_H + TOP_H + WRIST_H + PLOT_H
    col = Image.new("RGB", (COL_W, h), BG)
    d = ImageDraw.Draw(col)
    done = t >= run.steps
    k = min(t, len(run.frames) - 1)
    # status bar
    color = (GREEN if run.success else RED) if done else PANEL
    d.rectangle((0, 0, COL_W, STATUS_H), fill=color)
    d.text((14, STATUS_H // 2), run.name, fill=TEXT, font=font(24, bold=True), anchor="lm")
    right = run.verdict() if done else f"{min(t, run.steps) / FPS:5.1f} s"
    d.text((COL_W - 14, STATUS_H // 2), right, fill=TEXT, font=font(22, bold=done), anchor="rm")
    # cameras
    top, left, rightcam = run.frames[k]
    col.paste(top.resize((COL_W, TOP_H), Image.BILINEAR), (0, STATUS_H))
    col.paste(left.resize((COL_W // 2, WRIST_H), Image.BILINEAR), (0, STATUS_H + TOP_H))
    col.paste(rightcam.resize((COL_W // 2, WRIST_H), Image.BILINEAR), (COL_W // 2, STATUS_H + TOP_H))
    for x, y, label in ((8, STATUS_H + 8, "main camera"), (8, STATUS_H + TOP_H + 6, "left wrist"),
                        (COL_W // 2 + 8, STATUS_H + TOP_H + 6, "right wrist")):
        d.text((x, y), label, fill=TEXT, font=font(15), stroke_width=2, stroke_fill=(0, 0, 0))
    if done:  # dim the frozen last frame
        shade = Image.new("RGB", (COL_W, TOP_H + WRIST_H), (0, 0, 0))
        region = (0, STATUS_H, COL_W, STATUS_H + TOP_H + WRIST_H)
        col.paste(Image.blend(col.crop(region), shade, 0.35), region[:2])
        d.text((COL_W // 2, STATUS_H + TOP_H // 2), "SUCCESS" if run.success else "FAILED",
               fill=GREEN if run.success else RED, font=font(64, bold=True), anchor="mm",
               stroke_width=4, stroke_fill=(0, 0, 0))
    # graph: commanded arm speed over the last WINDOW steps, re-plan ticks
    y0 = STATUS_H + TOP_H + WRIST_H
    d.rectangle((0, y0, COL_W, y0 + PLOT_H), fill=PANEL)
    d.text((10, y0 + 6), "how fast the arms are told to move", fill=DIM, font=font(15))
    d.text((COL_W - 10, y0 + 6), "| = re-plan", fill=ORANGE, font=font(15), anchor="ra")
    px0, px1, py0, py1 = 10, COL_W - 10, y0 + 30, y0 + PLOT_H - 10
    end = min(t, run.steps)
    start = max(0, end - WINDOW)

    def x(s: int) -> float:
        return px0 + (s - (end - WINDOW)) / WINDOW * (px1 - px0)

    for s in run.switches:
        if start < s <= end:
            d.line((x(s), py0, x(s), py1), fill=ORANGE, width=1)
    if end - start >= 2:
        v = np.clip(run.speed[start:end] / y_max, 0, 1)
        pts = [(x(start + i), py1 - vi * (py1 - py0)) for i, vi in enumerate(v)]
        d.line(pts, fill=BLUE, width=3)
    return col


def short_clip(runs: list[Run], seed: int, out: Path, caption: str, y_max: float, hold: float = 1.5) -> None:
    W, H, gap, cap_h, name_h = 1280, 720, 16, 72, 44
    cw = (W - gap) // 2
    cam_h = cw * CAM_H // CAM_W
    plot_h = H - cap_h - name_h - cam_h
    end_t = min(r.steps for r in runs)
    with imageio.get_writer(out, fps=FPS, macro_block_size=16, quality=8) as w:
        for t in range(end_t + int(hold * FPS)):
            frame = Image.new("RGB", (W, H), BG)
            d = ImageDraw.Draw(frame)
            d.text((W // 2, cap_h // 2), caption, fill=TEXT, font=font(26, bold=True), anchor="mm")
            for i, r in enumerate(runs):
                x0 = i * (cw + gap)
                done = t >= r.steps
                k = min(t, len(r.frames) - 1)
                bar = (GREEN if r.success else RED) if done else PANEL
                d.rectangle((x0, cap_h, x0 + cw, cap_h + name_h), fill=bar)
                d.text((x0 + 12, cap_h + name_h // 2), r.name, fill=TEXT, font=font(22, bold=True), anchor="lm")
                d.text((x0 + cw - 12, cap_h + name_h // 2), r.verdict() if done else f"{min(t, end_t) / FPS:4.1f} s",
                       fill=TEXT, font=font(20, bold=done), anchor="rm")
                frame.paste(r.frames[k][0].resize((cw, cam_h), Image.BILINEAR), (x0, cap_h + name_h))
                if t >= end_t and not done:  # the other side is still going: say so on the hold
                    d.text((x0 + cw // 2, cap_h + name_h + cam_h // 2), "still trying...", fill=TEXT,
                           font=font(40, bold=True), anchor="mm", stroke_width=3, stroke_fill=(0, 0, 0))
                elif done:
                    d.text((x0 + cw // 2, cap_h + name_h + cam_h // 2), "SUCCESS" if r.success else "FAILED",
                           fill=GREEN if r.success else RED, font=font(56, bold=True), anchor="mm",
                           stroke_width=4, stroke_fill=(0, 0, 0))
                # speed graph, last WINDOW steps, re-plan ticks
                y0 = cap_h + name_h + cam_h
                d.rectangle((x0, y0, x0 + cw, H), fill=PANEL)
                d.text((x0 + 10, y0 + 5), "arm speed command", fill=DIM, font=font(14))
                d.text((x0 + cw - 10, y0 + 5), "| re-plan", fill=ORANGE, font=font(14), anchor="ra")
                px0, px1, py0, py1 = x0 + 8, x0 + cw - 8, y0 + 24, H - 6
                e = min(t, r.steps, end_t)
                st = max(0, e - WINDOW)

                def xs(s: int, e=e, px0=px0, px1=px1) -> float:
                    return px0 + (s - (e - WINDOW)) / WINDOW * (px1 - px0)

                for s in r.switches:
                    if st < s <= e:
                        d.line((xs(s), py0, xs(s), py1), fill=ORANGE, width=1)
                if e - st >= 2:
                    v = np.clip(r.speed[st:e] / y_max, 0, 1)
                    d.line([(xs(st + j), py1 - vj * (py1 - py0)) for j, vj in enumerate(v)], fill=BLUE, width=3)
            w.append_data(np.asarray(frame))
    print(f"wrote {out}  ({(end_t + int(hold * FPS)) / FPS:.1f} s)")


def card(size: tuple[int, int], title: str, lines: list[tuple[str, tuple]]) -> np.ndarray:
    img = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(img)
    y = size[1] // 2 - 40 * (len(lines) + 2) // 2
    d.text((size[0] // 2, y), title, fill=TEXT, font=font(40, bold=True), anchor="mm")
    y += 90
    for text, color in lines:
        d.text((size[0] // 2, y), text, fill=color, font=font(26), anchor="mm")
        y += 48
    return np.asarray(img)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left", required=True, help="'LABEL=EVAL_DIR' (e.g. the plain run)")
    ap.add_argument("--right", required=True, help="'LABEL=EVAL_DIR' (e.g. the blend-10 run)")
    ap.add_argument("--seed", type=int, required=True, help="world seed present in both runs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fast", type=int, default=4, help="playback speed once one side has ended (1 = off)")
    ap.add_argument("--intro", nargs="*", default=[
        "Same robot, same world, same trained policy (pi0.5). Task: pass the object to the other hand.",
        "The policy plans 50 moves at a time, does 25 of them, then plans again (a 're-plan').",
        "Left: jumps straight to each new plan.   Right: fades from the old plan into the new one.",
        "The graph under each video is how fast the arms are told to move; orange ticks are re-plans.",
    ], help="title-card lines")
    ap.add_argument("--note", default="", help="extra line for the end card (e.g. results over many worlds)")
    ap.add_argument("--short", action="store_true", help="~10 s 1280x720 clip: caption, main camera, graph")
    ap.add_argument("--caption", default="Same robot policy, same scene. Left: raw action chunks. "
                    "Right: chunks blended.", help="--short: the line on top")
    a = ap.parse_args()

    runs = [Run(a.left, a.seed), Run(a.right, a.seed)]
    y_max = float(np.percentile(np.concatenate([r.speed for r in runs]), 99.5)) or 1.0
    if a.short:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        short_clip(runs, a.seed, a.out, a.caption, y_max)
        return
    width = 2 * COL_W + GAP
    height = HEADER_H + STATUS_H + TOP_H + WRIST_H + PLOT_H
    width, height = width + (-width) % 16, height + (-height) % 16
    a.out.parent.mkdir(parents=True, exist_ok=True)

    with imageio.get_writer(a.out, fps=FPS, macro_block_size=16, quality=8) as w:
        intro = card((width, height), f"World {a.seed}: what changes between the two videos?",
                     [(s, TEXT) for s in a.intro])
        for _ in range(int(FPS * (2.0 + 1.4 * len(a.intro)))):
            w.append_data(intro)

        first_end, last_end = min(r.steps for r in runs), max(r.steps for r in runs)
        t = 0
        while t <= last_end + FPS:  # one extra second on the final state
            fast = a.fast > 1 and t > first_end
            frame = Image.new("RGB", (width, height), BG)
            d = ImageDraw.Draw(frame)
            d.text((16, HEADER_H // 2), f"World {a.seed}", fill=TEXT, font=font(30, bold=True), anchor="lm")
            msg = f">> {a.fast}x speed (one side has finished)" if fast else "real time"
            d.text((width - 16, HEADER_H // 2), msg, fill=ORANGE if fast else DIM, font=font(22), anchor="rm")
            for i, r in enumerate(runs):
                frame.paste(column(r, t, y_max), (i * (COL_W + GAP), HEADER_H))
            w.append_data(np.asarray(frame))
            t += a.fast if fast else 1

        left, right = runs
        ratio = left.jerk / right.jerk if right.jerk > 0 else float("nan")
        lines = [(f"{r.name}:  {r.verdict()}", GREEN if r.success else RED) for r in runs]
        lines += [("", TEXT), (f"Jerkiness of the executed motion: {left.jerk:.0f} vs {right.jerk:.0f}"
                               f"  ({ratio:.1f}x {'smoother' if ratio > 1 else 'jerkier'} on the right)", TEXT)]
        if a.note:
            lines.append((a.note, DIM))
        outro = card((width, height), "Result", lines)
        for _ in range(FPS * 6):
            w.append_data(outro)
    print(f"wrote {a.out}  ({left.name}: {left.verdict()}, {right.name}: {right.verdict()}, "
          f"jerk {left.jerk:.0f} vs {right.jerk:.0f})")


if __name__ == "__main__":
    main()
