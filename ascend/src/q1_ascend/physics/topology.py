"""Static Q1 MuJoCo topology used by batched physics operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

Q1_NQ = 29
Q1_NV = 28
Q1_NUM_ACTUATED_JOINTS = 22
Q1_NUM_ROBOT_BODIES = 26

JOINT_FIXED = 0
JOINT_FREE = 1
JOINT_HINGE = 2
JOINT_SLIDE = 3


@dataclass(frozen=True)
class Q1Topology:
    """Static MuJoCo topology needed by the batched FK kernel."""

    body_ids: tuple[int, ...]
    body_names: tuple[str, ...]
    parents: tuple[int, ...]
    body_pos: np.ndarray
    body_quat: np.ndarray
    joint_types: tuple[int, ...]
    qpos_addresses: tuple[int, ...]
    joint_anchors: np.ndarray
    joint_axes: np.ndarray
    dof_addresses: tuple[int, ...]
    body_mass: np.ndarray
    body_inertia: np.ndarray
    body_ipos: np.ndarray
    body_iquat: np.ndarray
    dof_armature: np.ndarray

    @property
    def num_bodies(self) -> int:
        return len(self.body_ids)

    @classmethod
    def from_model(
        cls,
        model: Any,
        body_ids: tuple[int, ...] | None = None,
    ) -> Q1Topology:
        import mujoco

        if body_ids is None:
            body_ids = tuple(range(1, model.nbody))
        if not body_ids or len(set(body_ids)) != len(body_ids):
            raise ValueError("body_ids 必须是非空且不重复的拓扑序")
        index = {body_id: i for i, body_id in enumerate(body_ids)}
        if 0 in index:
            raise ValueError("body_ids 不应包含 world body")

        parents: list[int] = []
        names: list[str] = []
        joint_types: list[int] = []
        qpos_addresses: list[int] = []
        dof_addresses: list[int] = []
        body_pos = np.zeros((len(body_ids), 3), dtype=np.float32)
        body_quat = np.zeros((len(body_ids), 4), dtype=np.float32)
        body_quat[:, 0] = 1.0
        joint_anchors = np.zeros((len(body_ids), 3), dtype=np.float32)
        joint_axes = np.zeros((len(body_ids), 3), dtype=np.float32)
        body_mass = np.zeros((len(body_ids),), dtype=np.float32)
        body_inertia = np.zeros((len(body_ids), 3), dtype=np.float32)
        body_ipos = np.zeros((len(body_ids), 3), dtype=np.float32)
        body_iquat = np.zeros((len(body_ids), 4), dtype=np.float32)
        body_iquat[:, 0] = 1.0
        dof_armature = np.asarray(model.dof_armature, dtype=np.float32).copy()
        type_map = {
            int(mujoco.mjtJoint.mjJNT_FREE): JOINT_FREE,
            int(mujoco.mjtJoint.mjJNT_HINGE): JOINT_HINGE,
            int(mujoco.mjtJoint.mjJNT_SLIDE): JOINT_SLIDE,
        }

        for i, body_id in enumerate(body_ids):
            parent_id = int(model.body_parentid[body_id])
            if parent_id != 0 and parent_id not in index:
                raise ValueError(f"body {body_id} 的父 body {parent_id} 不在拓扑中")
            if parent_id != 0 and index[parent_id] >= i:
                raise ValueError("body_ids 必须满足父节点在子节点之前")
            parents.append(index[parent_id] if parent_id != 0 else -1)
            names.append(
                str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id))
            )
            body_pos[i] = model.body_pos[body_id]
            body_quat[i] = model.body_quat[body_id]
            body_mass[i] = model.body_mass[body_id]
            body_inertia[i] = model.body_inertia[body_id]
            body_ipos[i] = model.body_ipos[body_id]
            body_iquat[i] = model.body_iquat[body_id]

            joint_count = int(model.body_jntnum[body_id])
            if joint_count == 0:
                joint_types.append(JOINT_FIXED)
                qpos_addresses.append(-1)
                dof_addresses.append(-1)
                continue
            if joint_count != 1:
                raise ValueError(
                    f"body {body_id} 有 {joint_count} 个关节，当前仅支持 0/1"
                )
            joint_id = int(model.body_jntadr[body_id])
            joint_type = int(model.jnt_type[joint_id])
            if joint_type not in type_map:
                raise ValueError(f"body {body_id} 使用不支持的关节类型 {joint_type}")
            joint_types.append(type_map[joint_type])
            qpos_addresses.append(int(model.jnt_qposadr[joint_id]))
            dof_addresses.append(int(model.jnt_dofadr[joint_id]))
            joint_anchors[i] = model.jnt_pos[joint_id]
            joint_axes[i] = model.jnt_axis[joint_id]

        if joint_types.count(JOINT_FREE) != 1:
            raise ValueError(
                f"Q1 拓扑必须恰有一个 free joint，实际 {joint_types.count(JOINT_FREE)}"
            )
        return cls(
            body_ids=tuple(body_ids),
            body_names=tuple(names),
            parents=tuple(parents),
            body_pos=body_pos,
            body_quat=body_quat,
            joint_types=tuple(joint_types),
            qpos_addresses=tuple(qpos_addresses),
            joint_anchors=joint_anchors,
            joint_axes=joint_axes,
            dof_addresses=tuple(dof_addresses),
            body_mass=body_mass,
            body_inertia=body_inertia,
            body_ipos=body_ipos,
            body_iquat=body_iquat,
            dof_armature=dof_armature,
        )
