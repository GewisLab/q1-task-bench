import sys

import pytest
import torch
from q1_ascend.training import ppo


def test_explicit_npu_request_never_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(ppo, "_HAS_TORCH", True)
    monkeypatch.setattr(torch.npu, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    with pytest.raises(RuntimeError, match="显式请求 npu:0"):
        ppo._pick_device("npu:0")


def test_explicit_cuda_request_never_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(ppo, "_HAS_TORCH", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="显式请求 cuda:0"):
        ppo._pick_device("cuda:0")
