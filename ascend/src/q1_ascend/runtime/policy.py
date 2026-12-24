"""确定性策略运行时：normalizer + actor + action clip + ONNX 导出。"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from ..contracts import ACT_DIM, OBS_DIM
from ..training.ppo import ActorCritic
from .checkpoint import load_checkpoint


class DeterministicPolicy(nn.Module):
    """将训练态 ActorCritic 包装为可直接推理/导出的策略。"""

    def __init__(
        self,
        actor_critic: ActorCritic,
        normalizer_mean: torch.Tensor,
        normalizer_var: torch.Tensor,
        action_clip: float | None = None,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.actor_critic = actor_critic
        self.register_buffer("normalizer_mean", normalizer_mean.detach().clone())
        self.register_buffer("normalizer_var", normalizer_var.detach().clone())
        self.action_clip = None if action_clip is None else float(action_clip)
        self.eps = float(eps)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        device: str = "cpu",
        hidden: tuple[int, ...] = (512, 256, 128),
        action_clip: float | None = None,
    ) -> DeterministicPolicy:
        loaded = load_checkpoint(checkpoint, map_location="cpu")
        if loaded.normalizer is None:
            raise ValueError("checkpoint 缺少 normalizer，无法构建确定性策略")
        hidden = tuple(loaded.config.get("hidden", hidden))
        if action_clip is None:
            action_clip = loaded.config.get("clip_actions")
        net = ActorCritic(OBS_DIM, ACT_DIM, hidden)
        net.load_state_dict(loaded.model_state)
        policy = cls(
            net,
            loaded.normalizer["mean"],
            loaded.normalizer["var"],
            action_clip=action_clip,
            eps=float(loaded.normalizer.get("eps", 1e-8)),
        )
        return policy.to(device).eval()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        normalized = (obs - self.normalizer_mean) / torch.sqrt(
            self.normalizer_var + self.eps
        )
        action, _ = self.actor_critic(normalized)
        if self.action_clip is not None:
            action = action.clamp(-self.action_clip, self.action_clip)
        return action


def compile_policy_npu(policy: DeterministicPolicy) -> DeterministicPolicy:
    """使用 TorchAir 编译固定 shape 的 NPU 策略图。"""
    import glob
    import os
    import sys

    cann_paths = glob.glob("/usr/local/Ascend/cann-*/python/site-packages")
    if cann_paths:
        current = os.environ.get("PYTHONPATH", "")
        os.environ["PYTHONPATH"] = ":".join([*cann_paths, current]).strip(":")
        for path in reversed(cann_paths):
            if path not in sys.path:
                sys.path.insert(0, path)
    from torch_npu.dynamo.torchair import get_npu_backend

    return torch.compile(policy, backend=get_npu_backend(), fullgraph=False)


def export_policy_onnx(policy: DeterministicPolicy, output: str | Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    policy = policy.to("cpu").eval()
    dummy = torch.zeros(1, OBS_DIM, dtype=torch.float32)
    torch.onnx.export(
        policy,
        dummy,
        str(output),
        input_names=["obs"],
        output_names=["action"],
        opset_version=17,
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        dynamo=False,
    )
    return output
