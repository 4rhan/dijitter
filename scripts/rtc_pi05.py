"""Real-Time Chunking (RTC) for LeRobot pi0.5: make each new chunk continue the previous chunk's plan.

Paper: Black et al., "Real-Time Execution of Action Chunking Flow Policies" (Physical Intelligence, 2025).

Why: every chunk switch is a jump. The new chunk is planned from a new image with new noise, so its first
action rarely matches what the old chunk planned for that moment (mean switch_jump 0.033 rad on the 15k
easy checkpoint), and 94% of the executed jerk sits at switches. Blending (eval_sim --blend-steps)
averages the two plans after the fact. RTC instead steers the denoising of the new chunk so that the
model itself produces a chunk that agrees with the old plan on the overlap and then goes its own way.

How: treat the new chunk as inpainting. After `executed` actions of the old chunk, its unexecuted actions
Y = old[executed:] cover the first len(Y) steps of the new chunk. At each denoising step, with pi0.5's
time t going 1 (noise) -> 0 (actions) and v = noise - actions:
    x1_hat = x_t - t * v(x_t)                     the clean chunk the model currently predicts
    e      = W * (Y - x1_hat)                     error on the overlap, W = soft mask over chunk steps
    g      = e^T d(x1_hat)/d(x_t)                 vector-Jacobian product ("vjp" mode)
           = e                                    if the Jacobian is taken as the identity ("identity" mode)
    v'     = v - min(beta, (1 - tau) / (tau r^2)) * g,   tau = 1 - t,  r^2 = (1-tau)^2 / (tau^2 + (1-tau)^2)
pi0.5 then takes its usual Euler step with v'. W is 1 on the first `delay` steps (actions that will run
while the model is still thinking: frozen), then decays to 0 over the next `horizon - delay` steps, then
0: past the horizon the new chunk is free.

Two modes:
  identity  what LeRobot 0.6.1's RTCProcessor does: it computes v before marking x_t as requiring grad,
            so the gradient never goes through the model. No extra cost. Each step pulls x1_hat a
            fraction |dt| * beta of the way to Y on the overlap; keep beta <= num_steps (10) or it
            overshoots.
  vjp       the paper: back-propagate the error through the action expert, so the correction also
            accounts for how the rest of the chunk responds. One backward pass per denoising step.

Knobs: horizon = how many steps of the new chunk are pulled toward the old plan, and schedule = the
shape of the pull over them: EXP (paper) or LINEAR (LeRobot's default). The horizon means little without
the schedule. Mask weights on the old plan for the first steps of a new chunk (delay 0):
    blend 10 (eval_sim)  .98 .91 .82 .70 .57 .43 .30 .18 .09 .02             total 5.0
    LINEAR, horizon 10   .91 .82 .73 .64 .55 .45 .36 .27 .18 .09             total 5.0  <- blend 10's twin
    EXP,    horizon 10   .78 .60 .45 .33 .23 .15 .09 .05 .02 .01             total 2.7  (a short fade)
    EXP,    horizon 25   .90 .81 .73 .66 .58 .52 .46 .40 .35 .30 .26 ...     total 7.1
beta = max guidance weight (paper 5). delay = 0 in the synchronous sim, where the world waits for the
model; with delay 0 no step is pinned (weight < 1), so the switch jump shrinks but does not vanish;
delay 1 pins the first action to the old plan.

Requires absolute actions (the old chunk's leftover is reused in model space) and no inference_mode
around the call (guidance uses autograd): serve_pi05 switches to no_grad when RTC is on.

Usage:
  from rtc_pi05 import set_rtc, ChunkMemory
  set_rtc(policy, horizon=10, beta=5.0)              # identity mode
  set_rtc(policy, horizon=10, beta=5.0, vjp=True)    # paper's VJP
  set_rtc(policy, None)                              # off
  chunk = policy.predict_action_chunk(batch, prev_chunk_left_over=memory.leftover(frame),
                                      inference_delay=0, execution_horizon=10)
"""

from __future__ import annotations

import torch

from lerobot.configs.types import RTCAttentionSchedule
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.modeling_rtc import RTCProcessor


def guidance_weight(time: float, beta: float) -> float:
    """min(beta, (1 - tau) / (tau r^2)) with tau = 1 - time; beta at tau = 0 (pure noise)."""
    tau = 1.0 - float(time)
    if tau <= 0.0:
        return beta
    r2 = (1.0 - tau) ** 2 / (tau**2 + (1.0 - tau) ** 2)
    return min(beta, (1.0 - tau) / (tau * r2))


class GuidedRTCProcessor(RTCProcessor):
    """RTC guidance with the Jacobian either taken as the identity (LeRobot's behaviour) or exact (vjp)."""

    def __init__(self, rtc_config: RTCConfig, vjp: bool = False):
        super().__init__(rtc_config)
        self.vjp = vjp

    def denoise_step(self, x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial,
                     execution_horizon=None):
        if prev_chunk_left_over is None:
            return original_denoise_step_partial(x_t)
        squeezed = x_t.dim() == 2
        if squeezed:
            x_t = x_t.unsqueeze(0)
        prev = prev_chunk_left_over if prev_chunk_left_over.dim() == 3 else prev_chunk_left_over.unsqueeze(0)
        _, steps, dims = x_t.shape
        horizon = min(execution_horizon or self.rtc_config.execution_horizon, prev.shape[1])
        target = torch.zeros_like(x_t)
        target[:, : prev.shape[1], : prev.shape[2]] = prev[:, :steps, :dims].to(x_t)
        weights = self.get_prefix_weights(inference_delay or 0, horizon, steps).to(x_t)[None, :, None]

        x = x_t.detach().clone()
        if self.vjp:
            with torch.enable_grad():
                x.requires_grad_(True)
                v = original_denoise_step_partial(x)
                x1 = x - time * v
                err = (target - x1) * weights
                correction = torch.autograd.grad(x1, x, err.detach())[0]
            v = v.detach()
        else:
            v = original_denoise_step_partial(x)
            correction = (target - (x - time * v)) * weights  # identity Jacobian
        out = v - guidance_weight(time, self.rtc_config.max_guidance_weight) * correction
        return out.squeeze(0) if squeezed else out


class ChunkMemory:
    """The last chunk the policy produced (model space) and the frame it was predicted at.

    leftover(frame) is the part of that chunk not yet executed at `frame`, i.e. the old plan for the
    new chunk's first steps; None at an episode start (frame not after the stored one) or when the
    old chunk has run out."""

    def __init__(self):
        self.chunk: torch.Tensor | None = None
        self.frame: int | None = None

    def leftover(self, frame: int) -> torch.Tensor | None:
        if self.chunk is None or self.frame is None:
            return None
        executed = frame - self.frame
        if executed <= 0 or executed >= self.chunk.shape[1]:
            return None
        return self.chunk[:, executed:]

    def store(self, chunk: torch.Tensor, frame: int) -> None:
        self.chunk, self.frame = chunk.detach().clone(), frame


def find_pi05_model(policy) -> torch.nn.Module:
    for module in policy.modules():
        if type(module).__name__ == "PI05Pytorch":
            return module
    raise ValueError("no PI05Pytorch module found; is this a LeRobot pi05 policy?")


def set_rtc(policy, horizon: int | None, beta: float = 5.0, schedule: str = "EXP", vjp: bool = False) -> None:
    """Turn RTC on (guide the first `horizon` steps of each new chunk) or off with horizon=None."""
    model = find_pi05_model(policy)
    if horizon is None:
        policy.config.rtc_config = None
        model.config.rtc_config = None
        return
    if getattr(policy.config, "use_relative_actions", False):
        raise SystemExit("RTC reuses the previous chunk in model space, which needs absolute actions; "
                         "this checkpoint was trained with relative actions")
    cfg = RTCConfig(enabled=True, prefix_attention_schedule=RTCAttentionSchedule[schedule.upper()],
                    max_guidance_weight=beta, execution_horizon=horizon)
    policy.config.rtc_config = cfg
    model.config.rtc_config = cfg  # PI05Pytorch._rtc_enabled reads its own config
    processor = GuidedRTCProcessor(cfg, vjp=vjp)
    policy.rtc_processor = processor
    model.rtc_processor = processor
    policy.requires_grad_(False)  # the VJP needs grads w.r.t. the actions only, never the weights
