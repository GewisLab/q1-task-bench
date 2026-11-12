"""把 PrimebotTech 的 MotionLoader 适配成 SuperMimic 需要的接口。

为什么需要适配
--------------
SuperMimic 建在 `HybridRobotics/mjlab_research` 上，它的 MotionLoader 比
`PrimebotTech/mjlab`（我们锁版能跑的那份）多三样东西：

    motion_ends   多动作库的片段边界（searchsorted 用）
    root_*_w      根链路（pelvis）的世界位姿与速度
    fk            可微 FK，world_frame_bodies() 要从 rep_state 反算 body 位姿
    body_state()  按帧号取被跟踪 body 的世界位姿+速度

mjlab_research 那份用不了：它要新版 mujoco（`mujoco.mjtCtrlInput`，3.7.0 没有）
和新版 warp（模块级 `LOG_INFO`），和我们锁死的 mujoco 3.7.0 + warp 1.12.1
（mwjwarp 3.7.0.1 依赖这组）直接冲突。

所以这里**不改上游**，用 monkey-patch 在 MotionCommand 构造完 loader 之后
把缺的属性补上：

- `motion_ends` / `root_*_w`：从 loader 已有的 body 数组取第 0 行
  （`body_names` 的第一项就是 pelvis，即 anchor）。单文件时 motion_ends
  就是 `[time_step_total]`
- `fk`：vendor 过来的 `ForwardKinematics`（mjlab_research 的
  utils/forward_kinematics.py，198 行纯 mujoco+torch，Apache-2.0，
  在 mujoco 3.7.0 上验证过能跑）
- `body_state()`：直接返回 loader 里**已经算好**的 body 数组。
  primebot 的 loader 在加载时就用 MuJoCo FK 算过一遍 body_pos/quat/lin/ang，
  和 mjlab_research 用 root+joints 现算是同一件事，没必要再算一遍

多动作怎么进来
--------------
PrimebotTech 的 MotionLoader 只吃单文件。多动作走官方
`mjlab/scripts/pack_motions.py` 的打包目录（`<field>.npy` +
`motion_ends.npy` + `joint_names.json`），由本模块的
`install_packed_motion_support()` 给 loader 加上"读打包目录"的能力，
并据此生成真正的 `motion_ends`。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent


def _load_fk():
    """延迟 import vendor 的 FK（避免顶层依赖 mujoco）。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "q1_sm_fk", _HERE / "vendor" / "forward_kinematics.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ForwardKinematics


def read_packed(root: str):
    """读 pack_motions.py 产出的目录，返回 (字段 dict, motion_ends, names, joint_names)。"""
    root = os.path.expanduser(root)
    with open(os.path.join(root, "joint_names.json")) as fh:
        joint_names = json.load(fh)
    motion_ends = np.load(os.path.join(root, "motion_ends.npy"))
    names_path = os.path.join(root, "motion_names.json")
    names = []
    if os.path.exists(names_path):
        with open(names_path) as fh:
            names = json.load(fh)
    fields: dict[str, np.ndarray] = {}
    for f in ("joint_pos", "joint_vel", "root_pos_w", "root_quat_w",
              "root_lin_vel_w", "root_ang_vel_w"):
        p = os.path.join(root, f + ".npy")
        if os.path.exists(p):
            fields[f] = np.load(p)
    if "joint_pos" not in fields or "joint_vel" not in fields:
        raise ValueError(f"{root} 里没有 joint_pos/joint_vel 的 .npy")
    return fields, motion_ends, names, joint_names


# ---------------------------------------------------------------- 适配
def augment_motion_loader(loader, env, body_indexes: torch.Tensor,
                          device: str) -> None:
    """给 PrimebotTech 的 MotionLoader 补上 SuperMimic 要的属性。"""
    # --- motion_ends：单文件就是一条 ---
    total = int(loader.time_step_total)
    if not hasattr(loader, "motion_ends"):
        loader.motion_ends = torch.tensor([total], dtype=torch.long, device=device)

    # --- root_*_w：pelvis 是被跟踪 body 的第 0 个 ---
    # cfg.body_names 的第一项是 pelvis（锚点），find_bodies(preserve_order=True)
    # 保序，所以 body_pos_w[:, 0] 就是 pelvis 的世界位姿
    if not hasattr(loader, "root_pos_w"):
        loader.root_pos_w = loader.body_pos_w[:, 0]
        loader.root_quat_w = loader.body_quat_w[:, 0]
        loader.root_lin_vel_w = loader.body_lin_vel_w[:, 0]
        loader.root_ang_vel_w = loader.body_ang_vel_w[:, 0]

    # --- fk：vendor 的可微 FK ---
    if not hasattr(loader, "fk") or loader.fk is None:
        FK = _load_fk()
        robot = env.scene["robot"]
        loader.fk = FK(env.sim.mj_model, robot.indexing.body_ids,
                       robot.indexing.joint_q_adr, body_indexes, device=device)

    # --- body_state：loader 里已经算好了，直接查表 ---
    if not hasattr(loader, "body_state"):
        def body_state(frames: torch.Tensor):
            return (loader.body_pos_w[frames], loader.body_quat_w[frames],
                    loader.body_lin_vel_w[frames], loader.body_ang_vel_w[frames])
        loader.body_state = body_state


def install_optimizer_fallback() -> None:
    """torch 2.7.1 上没有 `torch.optim.Muon`，且 fused Adam 只在 CUDA 上能用。

    官方 SuperMimic 的 build_optimizers 对隐藏层 Linear 权重用 Muon、其余用
    fused+capturable Adam。这两样在 torch 2.7.1 + 非 CUDA 设备上都不可用
    （Muon 是 torch 2.9 才进的；fused kernel 只有 CUDA 实现）。

    这里做等价降级：隐藏层退回 AdamW，Adam 去掉 fused/capturable。
    **训练动态会与官方有差异**，记为已知偏离——先用能跑通换正确性，
    等 torch_npu 生态跟上再对齐。
    """
    import torch

    from supermimic.learners import learner_utils
    from supermimic.learners import policy_learner, wm_learner

    def build_optimizers(modules, lr, device="cpu", betas=(0.9, 0.99)):
        import torch.nn as nn

        hidden = [
            linear.weight
            for module in modules
            for seq in module.modules()
            if isinstance(seq, nn.Sequential)
            for linear in [m for m in seq if isinstance(m, nn.Linear)][1:-1]
        ]
        hidden_ids = {id(p) for p in hidden}
        rest = [p for m in modules for p in m.parameters() if id(p) not in hidden_ids]
        kw = dict(lr=lr, betas=betas)
        if str(device).startswith("cuda"):
            kw.update(fused=True, capturable=True)
        adam = torch.optim.Adam(rest, **kw)
        if not hidden:
            return [adam]
        if hasattr(torch.optim, "Muon"):
            return [adam, torch.optim.Muon(hidden, lr=lr,
                                           adjust_lr_fn="match_rms_adamw")]
        print("[WARN] torch 无 optim.Muon，隐藏层退回 AdamW（与官方训练动态有差异）",
              flush=True)
        return [adam, torch.optim.AdamW(hidden, **kw)]

    learner_utils.build_optimizers = build_optimizers
    # 两个 learner 是 `from ... import build_optimizers`，得把名字也换掉
    wm_learner.build_optimizers = build_optimizers
    policy_learner.build_optimizers = build_optimizers


def install_packed_motion_support() -> None:
    """给 PrimebotTech 的 MotionLoader 加"读打包目录"的能力（monkey-patch）。

    pack_motions.py 的目录格式：`joint_pos.npy` / `joint_vel.npy` /
    `root_pos_w.npy` / `root_quat_w.npy` / `root_lin_vel_w.npy` /
    `root_ang_vel_w.npy` / `motion_ends.npy` / `joint_names.json`。
    加载后照常算出 body 数组，因此下游 reward 一行不用改。
    """
    import mujoco
    from src.tasks.tracking.mdp.commands import MotionLoader, MotionCommand

    _orig_loader_init = MotionLoader.__init__
    _orig_cmd_init = MotionCommand.__init__

    def _loader_init(self, motion_file, body_indexes, device="cpu",
                     copy_motion_end=False, copy_motion_end_time=4.8):
        if isinstance(motion_file, str) and os.path.isdir(os.path.expanduser(motion_file)):
            _init_from_packed(self, motion_file, body_indexes, device,
                              copy_motion_end, copy_motion_end_time)
            return
        _orig_loader_init(self, motion_file, body_indexes, device=device,
                          copy_motion_end=copy_motion_end,
                          copy_motion_end_time=copy_motion_end_time)

    def _cmd_init(self, cfg, env):
        _orig_cmd_init(self, cfg, env)
        # 打包目录模式下 motion_file 是目录，body_indexes 已由父类算好
        augment_motion_loader(self.motion, env, self.body_indexes, self.device)

    def _init_from_packed(self, root, body_indexes, device,
                          copy_motion_end, copy_motion_end_time):
        fields, motion_ends, names, joint_names = read_packed(root)
        # joint_names 必须和机器人一致（MotionLoader 原有语义）
        T = int(fields["joint_pos"].shape[0])
        self._body_indexes = body_indexes
        self.joint_pos = torch.from_numpy(fields["joint_pos"]).to(
            device=device, dtype=torch.float32)
        self.joint_vel = torch.from_numpy(fields["joint_vel"]).to(
            device=device, dtype=torch.float32)
        self.motion_ends = torch.from_numpy(motion_ends.astype(np.int64)).to(device)
        self.motion_names = names
        self.joint_names = joint_names
        self.time_step_total = T

        # body 位姿：打包目录只给了 root+joints，用 MuJoCo 逐帧 FK 算一遍。
        # 模型从 env 拿不到（loader 里没有 env 引用），所以这里要求调用方
        # 先把 Q1_XML 指到官方 MJCF——与单文件路径用同一份资产。
        from q1_ascend.envs.tracking_env import XML as Q1_XML_PATH
        model = mujoco.MjModel.from_xml_path(Q1_XML_PATH)
        n_body = model.nbody - 1
        pos = np.empty((T, n_body, 3), dtype=np.float32)
        quat = np.empty((T, n_body, 4), dtype=np.float32)
        d = mujoco.MjData(model)
        rp = fields.get("root_pos_w")
        rq = fields.get("root_quat_w")
        if rp is None or rq is None:
            raise ValueError(f"{root} 缺 root_pos_w/root_quat_w，无法 FK")
        for t in range(T):
            d.qpos[:3] = rp[t]
            d.qpos[3:7] = rq[t]
            d.qpos[7:7 + self.joint_pos.shape[1]] = self.joint_pos[t].cpu().numpy()
            mujoco.mj_kinematics(model, d)
            pos[t] = d.xpos[1:]
            quat[t] = d.xquat[1:]
        # 速度：打包目录给了 root 的，关节的没有——用差分补
        lin = np.gradient(pos, axis=0) * 50.0
        # body 角速度由四元数差分近似（so3 中心差分）
        q_prev = np.roll(quat, 1, axis=0)
        q_next = np.roll(quat, -1, axis=0)
        dq = q_next * np.sign(np.sum(q_next * q_prev, axis=-1, keepdims=True)) - q_prev
        ang = 2.0 * dq[..., 1:] * 25.0

        self._body_pos_w = torch.from_numpy(pos).to(device)
        self._body_quat_w = torch.from_numpy(quat).to(device)
        self._body_lin_vel_w = torch.from_numpy(lin.astype(np.float32)).to(device)
        self._body_ang_vel_w = torch.from_numpy(ang.astype(np.float32)).to(device)
        self.body_pos_w = self._body_pos_w[:, body_indexes]
        self.body_quat_w = self._body_quat_w[:, body_indexes]
        self.body_lin_vel_w = self._body_lin_vel_w[:, body_indexes]
        self.body_ang_vel_w = self._body_ang_vel_w[:, body_indexes]

        if copy_motion_end:
            n = int(50.0 * copy_motion_end_time)
            if n > 0:
                for arr_name in ("joint_pos", "joint_vel"):
                    arr = getattr(self, arr_name)
                    setattr(self, arr_name,
                            torch.cat([arr, arr[-1:].repeat(n, 1)], dim=0))
                for arr_name in ("body_pos_w", "body_quat_w",
                                 "body_lin_vel_w", "body_ang_vel_w"):
                    arr = getattr(self, arr_name)
                    setattr(self, arr_name,
                            torch.cat([arr, arr[-1:].repeat(n, 1, 1)], dim=0))
                self.motion_ends = self.motion_ends + n
                self.time_step_total = self.joint_pos.shape[0]

    MotionLoader.__init__ = _loader_init
    MotionCommand.__init__ = _cmd_init
    print("[supermimic-q1] 已给 MotionLoader 装上打包目录支持 + SuperMimic 接口适配")
