"""Policy server for a LeRobot pi0.5 LoRA checkpoint (optionally with ACG), for scripts/eval_sim.py.

Speaks the same websocket protocol as scripts/mock_policy_server.py and openpi's server (metadata frame
on connect, then msgpack-numpy request/response):
  client -> server: {"images": {top/left/right: (H, W, 3) uint8}, "state": (14,), "prompt": str, "frame_index": int}
  server -> client: {"actions": (50, 14), "server_timing": {"infer_ms": ...}}

The checkpoint is loaded the way LeRobot loads one: pi05_base from the HF cache plus the LoRA adapter
(merged into the weights for inference), and the checkpoint's own saved pre/post-processors, which
hold the training stats, the camera renaming and (for RELATIVE=1 runs) the relative<->absolute steps.

Usage:
  python scripts/serve_pi05.py --checkpoint outputs/train/pi05_inhand_lora/checkpoints/last/pretrained_model
  python scripts/serve_pi05.py --checkpoint ... --acg-scale 2.0
  python scripts/serve_pi05.py --checkpoint ... --acg-scale 0.25 --acg-layers 15-17
  python scripts/serve_pi05.py --checkpoint ... --rtc-horizon 10                  # RTC, scripts/rtc_pi05.py
  python scripts/serve_pi05.py --checkpoint ... --rtc-horizon 10 --rtc-vjp        # RTC with the paper's VJP

With RTC the server remembers the last chunk it sent and, from the next request's frame_index, how much
of it was executed; that unexecuted rest guides the new chunk. frame_index not after the last one (a new
episode) starts fresh, so one server serves a whole eval_sim run unchanged.
"""

from __future__ import annotations

import asyncio
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import torch
import tyro

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abc_to_lerobot import CAMERA_KEYS, REPO  # noqa: E402
from test_pi05 import RENAME_MAP  # noqa: E402


@dataclasses.dataclass
class Args:
    checkpoint: Path
    """A checkpoint's pretrained_model/ directory (adapter + config + processors)."""
    repo_id: str = "abc_inhand_transfer"
    root: Path = REPO / "data" / "lerobot"
    """Parent directory of the training dataset (only its metadata is read)."""
    acg_scale: float | None = None
    """ACG guidance scale, the paper's lambda (scripts/acg_pi05.py); None = plain pi0.5."""
    acg_keep_prefix: bool = True
    """Perturbed layers still see images, text and state; False applies Eq. 11 literally (scripts/acg_pi05.py)."""
    acg_layers: str = "half"
    """Action-expert layers ACG perturbs: "half" (last half), "all", or a range like "15-17"."""
    num_steps: int | None = None
    """Flow-matching denoising steps (default: the checkpoint's, 10)."""
    rtc_horizon: int | None = None
    """RTC (scripts/rtc_pi05.py): guide this many first steps of each new chunk toward the previous chunk's
    unexecuted plan; None = off. Read it with --rtc-schedule: LINEAR 10 weighs the old plan like
    eval_sim --blend-steps 10, EXP 10 is a much shorter fade."""
    rtc_beta: float = 5.0
    """RTC maximum guidance weight (paper: 5). Identity mode overshoots above num_steps."""
    rtc_schedule: str = "EXP"
    """RTC soft-mask shape over the horizon: EXP (paper) or LINEAR (LeRobot's default)."""
    rtc_vjp: bool = False
    """RTC correction through the model (the paper's vector-Jacobian product; one backward pass per step)
    instead of LeRobot's identity-Jacobian shortcut."""
    rtc_delay: int = 0
    """RTC frozen prefix: actions that run while the model infers (0 in the synchronous sim). 1 pins each
    new chunk's first action to the old plan."""
    seed: int = 0
    device: str = "cuda"
    host: str = "0.0.0.0"
    port: int = 8000


def load(args: Args):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies import make_policy, make_pre_post_processors

    ckpt = str(args.checkpoint.expanduser().resolve())
    # A LoRA checkpoint names its base model by the path it was trained from. If that path is from
    # another machine, LeRobot silently builds pi0.5 with RANDOM base weights (it only logs "Returning
    # model without loading pretrained weights"), and the arm flails. Refuse instead.
    import json as _json

    for name in ("adapter_config.json", "config.json"):
        cfg_file = Path(ckpt) / name
        if not cfg_file.exists():
            continue
        cfg_json = _json.loads(cfg_file.read_text())
        for key in ("base_model_name_or_path", "pretrained_path"):
            base = cfg_json.get(key)
            if isinstance(base, str) and base.startswith("/") and not Path(base).exists():
                raise SystemExit(
                    f"{cfg_file}: {key} = {base} does not exist on this machine, so pi0.5 would load with random "
                    f"base weights. Point it at a local pi05_base snapshot (same weights), e.g. with sed on the "
                    f"checkpoint's *.json files."
                )
    meta = LeRobotDatasetMetadata(args.repo_id, root=args.root.expanduser() / args.repo_id)
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.pretrained_path = ckpt
    cfg.device = args.device
    if args.num_steps is not None:
        cfg.num_inference_steps = args.num_steps
    policy = make_policy(cfg, ds_meta=meta, rename_map=RENAME_MAP)
    if hasattr(policy, "merge_and_unload"):  # PEFT wrapper -> plain PI05Policy with LoRA folded in
        policy = policy.merge_and_unload()
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=ckpt,
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )
    return policy, pre, post, cfg


class Pi05Server:
    def __init__(self, args: Args):
        self.policy, self.pre, self.post, self.cfg = load(args)
        if args.acg_scale is not None:
            import acg_pi05

            layers = acg_pi05.parse_layers(args.acg_layers, acg_pi05.find_pi05_model(self.policy))
            acg_pi05.set_acg_scale(self.policy, args.acg_scale, layers, args.acg_keep_prefix)
        self.args = args
        self.memory = None
        if args.rtc_horizon is not None:
            import rtc_pi05

            rtc_pi05.set_rtc(self.policy, args.rtc_horizon, args.rtc_beta, args.rtc_schedule, args.rtc_vjp)
            self.memory = rtc_pi05.ChunkMemory()
        torch.manual_seed(args.seed)

    def infer(self, obs: dict) -> dict:
        # RTC guidance uses autograd, which inference_mode forbids even inside enable_grad.
        with torch.no_grad() if self.memory is not None else torch.inference_mode():
            batch = {
                key: torch.from_numpy(np.asarray(obs["images"][cam])).permute(2, 0, 1).float() / 255.0
                for cam, key in CAMERA_KEYS.items()
            }
            batch["observation.state"] = torch.as_tensor(np.asarray(obs["state"], dtype=np.float32))
            batch["task"] = obs["prompt"]
            kwargs = {}
            if self.memory is not None:
                frame = int(obs.get("frame_index", 0))
                kwargs = dict(prev_chunk_left_over=self.memory.leftover(frame),
                              inference_delay=self.args.rtc_delay, execution_horizon=self.args.rtc_horizon)
            chunk = self.policy.predict_action_chunk(self.pre(batch), **kwargs)
            if self.memory is not None:
                self.memory.store(chunk, frame)
            actions = self.post(chunk)
            return {"actions": actions.float().cpu().numpy()[0]}


async def serve(args: Args) -> None:
    import websockets.asyncio.server as ws_server
    from openpi_client import msgpack_numpy

    server = Pi05Server(args)
    # Warm-up: the first call compiles kernels and allocates the KV cache.
    h, w = 168, 224
    dummy = {"images": {c: np.zeros((h, w, 3), np.uint8) for c in CAMERA_KEYS}, "state": np.zeros(14, np.float32),
             "prompt": "warm up", "frame_index": 0}
    t0 = time.monotonic()
    shape = server.infer(dummy)["actions"].shape
    print(f"warm-up chunk {shape} in {(time.monotonic() - t0) * 1000:.0f} ms", flush=True)
    if args.device == "cuda":
        print(f"GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB peak", flush=True)

    packer = msgpack_numpy.Packer()
    metadata = {
        "backend": "lerobot_pi05",
        "checkpoint": str(args.checkpoint),
        "acg_scale": args.acg_scale,
        "acg_layers": args.acg_layers if args.acg_scale is not None else None,
        "acg_keep_prefix": args.acg_keep_prefix if args.acg_scale is not None else None,
        "num_steps": server.cfg.num_inference_steps,
        "rtc": None if args.rtc_horizon is None else {
            "horizon": args.rtc_horizon, "beta": args.rtc_beta, "schedule": args.rtc_schedule,
            "vjp": args.rtc_vjp, "delay": args.rtc_delay},
        "state_dim": 14,
    }

    async def handler(websocket):
        await websocket.send(packer.pack(metadata))
        async for message in websocket:
            t0 = time.monotonic()
            action = server.infer(msgpack_numpy.unpackb(message))
            action["server_timing"] = {"infer_ms": (time.monotonic() - t0) * 1000}
            await websocket.send(packer.pack(action))

    async with ws_server.serve(handler, args.host, args.port, compression=None, max_size=None) as ws:
        rtc = "off" if args.rtc_horizon is None else (
            f"horizon={args.rtc_horizon} beta={args.rtc_beta} {args.rtc_schedule} "
            f"{'vjp' if args.rtc_vjp else 'identity'} delay={args.rtc_delay}")
        print(f"pi05 server (acg_scale={args.acg_scale}, layers={args.acg_layers}, rtc={rtc}) "
              f"on ws://{args.host}:{args.port}", flush=True)
        await ws.serve_forever()


if __name__ == "__main__":
    asyncio.run(serve(tyro.cli(Args)))
