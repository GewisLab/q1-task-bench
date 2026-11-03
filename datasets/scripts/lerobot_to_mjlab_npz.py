#!/usr/bin/env python3
"""把 LeRobot 格式的 Q1 动作数据集转成 mjlab tracking 可用的 npz（每个 episode 一个文件）。

适用数据：``night-da/primebot-motion-dataset``（LeRobot v3.0，Apache-2.0，
2 episodes：敬礼 / 挥手，60 FPS，852 帧）。这是目前动作库里**许可最干净**的
一批动作（LAFAN1 重定向产物的再分发条款不明），也是 LeRobot → mjlab 链路的验证。

该数据集与 GMR 产物的关键差异，决定了本脚本为什么要自己做 FK：

    LeRobot parquet 只有 ``observation.state``（22 维关节角）与
    ``observation.velocity``（22 维关节角速度），**没有 root 位姿，
    也没有 body 世界位姿**。而 mjlab 的 MotionLoader 需要完整的
    body_pos_w / body_quat_w / body_lin_vel_w / body_ang_vel_w。

因此本脚本：

  1. 从 parquet 取每个 episode 的关节轨迹（按 ``frame_index`` 排序）；
     关节列序按 **info.json 里的名字**映射到 MJCF 的 joint 序，不假设两者相同；
  2. **假设底座固定**：root 位置取原点、姿态取单位四元数，用 MuJoCo FK 出
     全部 body 位姿。这样算出来的脚在 z<0（ pelvis 在 0，腿垂下去）；
  3. 贴地抬升：整体上移使最低点落到 z=0 —— 等价于"按这个腿型把脚放到地面上"，
     由此反推出正确的站立根高（比硬编码 0.48 可靠：MJCF 的 qpos0 膝盖角为 0，
     本身就在关节限位 [0.1, 2.34] 之外，不是真实站立位姿）；
  4. 60 → 50 FPS 重采样（位置/关节角线性，四元数 nlerp）；
  5. 速度由**重采样后**的轨迹差分得到，与参考位置自洽（mjlab 的 tracking
     reward 同时使用位置与速度项）。

底座固定这个假设必须校验，否则静默出错：脚本检查腿+腰关节（MJCF 前 14 个
joint）在整个 episode 里的活动范围，超过 ``--max-leg-motion`` 就拒绝转换
（走路/跑动类动作底座显然在动，固定根假设不成立）。默认 0.5 rad。

依赖：mujoco + (pyarrow 或 pandas)。q1-official 环境有 mujoco 但没有 parquet
读取器；isaaclab venv 两者都有（mujoco 3.15，纯运动学不受版本影响）。
共享的插值/FK/四元数工具从 ``gmr_npz_to_mjlab.py`` 导入，避免重复实现。

用法：
    python3 lerobot_to_mjlab_npz.py /path/to/lerobot_dataset [-o OUT_DIR]
        [--fps 50] [--verify] [--max-leg-motion 0.5] [--episode 0]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# 共享工具（插值 / 四元数 / MuJoCo FK / 模型查找）与 GMR 转换器同源，
# 保证两条链路的数值行为一致。
from gmr_npz_to_mjlab import (  # noqa: E402
    MJLAB_FPS,
    angular_velocity,
    find_q1_xml,
    forward_kinematics,
    nominal_fps,
    nlerp_quat,
    resample,
)
from verify_npz import verify as verify_mjlab_npz  # noqa: E402

#: MJCF 中属于"腿+腰"的关节数（前 14 个：髋 6×2 + 膝 2 + 踝 4×2 + 腰 2）。
#: 这些关节大幅摆动意味着底座在移动，固定根假设失效。
LEG_JOINT_COUNT = 14


# ---------------------------------------------------------------- 读取

def _read_table(path: Path) -> dict[str, list]:
    """读 parquet，返回 {列名: 该列的值列表}。优先 pyarrow（无需 pandas）。"""
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415

        table = pq.read_table(path)
        return {name: table.column(name).to_pylist() for name in table.column_names}
    except ImportError:
        pass
    try:
        import pandas as pd  # noqa: PLC0415
    except ImportError as exc:  # noqa: BLE001
        raise SystemExit(
            "需要 pyarrow 或 pandas 读取 parquet。q1-official 环境两者都没有，"
            "可改用 isaaclab venv：\n"
            "  /root/autodl-tmp/venvs/isaaclab/bin/python "
            "lerobot_to_mjlab_npz.py <dataset_dir>"
        ) from exc
    df = pd.read_parquet(path)
    out: dict[str, list] = {}
    for name in df.columns:
        col = df[name].tolist()
        out[name] = [v.tolist() if hasattr(v, "tolist") else v for v in col]
    return out


def slugify(text: str, max_len: int = 48) -> str:
    """任务描述 → 文件名安全的 slug。"""
    slug = re.sub(r"[^0-9a-zA-Z]+", "_", text).strip("_").lower()
    return slug[:max_len].strip("_") or "motion"


def load_episodes(dataset_dir: Path) -> tuple[float, list[dict], list[str], list[str]]:
    """读取 LeRobot 数据集，返回 (fps, joint_names, body_names, episodes)。

    episodes: [{index, task, joint_pos [T,22], joint_vel [T,22]}]，按 episode_index 排序。
    """
    info = json.loads((dataset_dir / "meta" / "info.json").read_text())
    fps = nominal_fps(float(info["fps"]))
    state_names = info["features"]["observation.state"].get("names")
    if not state_names:
        raise SystemExit("info.json 的 observation.state 没有 names 字段，无法按名对齐关节序")

    data_files = sorted(dataset_dir.glob("data/chunk-*/file-*.parquet"))
    if not data_files:
        raise SystemExit(f"没找到数据文件: {dataset_dir}/data/chunk-*/file-*.parquet")

    # 任务描述（用于输出命名）。tasks.parquet 的任务文本在 **pandas 索引**里，
    # pyarrow 读不到，所以优先用 pandas；读不到就退回 episode 序号。
    task_text: dict[int, str] = {}
    tasks_file = dataset_dir / "meta" / "tasks.parquet"
    if tasks_file.is_file():
        try:
            import pandas as pd  # noqa: PLC0415

            df = pd.read_parquet(tasks_file)
            for text, row in df.iterrows():
                task_text[int(row["task_index"])] = str(text)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] 读取 tasks.parquet 失败（{exc}），输出名退回 episode 序号",
                  file=sys.stderr)

    rows: dict[str, list] = {}
    for f in data_files:
        for k, v in _read_table(f).items():
            rows.setdefault(k, []).extend(v)

    episodes: dict[int, list[int]] = {}
    for i, ep in enumerate(rows["episode_index"]):
        episodes.setdefault(int(ep), []).append(i)

    out = []
    for ep_idx in sorted(episodes):
        idxs = episodes[ep_idx]
        # 按 frame_index 排序，防止 parquet 行序与时间序不一致
        if "frame_index" in rows:
            idxs.sort(key=lambda i: int(rows["frame_index"][i]))
        joint_pos = np.asarray([rows["observation.state"][i] for i in idxs], dtype=np.float64)
        joint_vel = np.asarray([rows["observation.velocity"][i] for i in idxs], dtype=np.float64)
        if joint_pos.ndim != 2 or joint_pos.shape[1] != 22:
            raise SystemExit(f"episode {ep_idx} 的 observation.state 形状异常: {joint_pos.shape}")
        out.append({
            "index": ep_idx,
            "task": task_text.get(int(rows["task_index"][idxs[0]]), f"episode{ep_idx}"),
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
        })
    return fps, state_names, out


# ---------------------------------------------------------------- 转换

def convert_episode(ep: dict, state_names: list[str], info: ModelInfo,
                    dst_fps: float, anchor: bool = True, ground: str = "lift") -> dict:
    """转换单个 episode，返回汇总信息。"""
    joint_pos = _reorder_joints(ep["joint_pos"], state_names, info)

    # ---- 固定底座 FK：root 在原点、单位姿态 ----
    T = len(joint_pos)
    root_pos = np.zeros((T, 3), dtype=np.float64)
    root_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (T, 1))  # wxyz
    body_pos_w, body_quat_w = forward_kinematics(info.xml, root_pos, root_quat, joint_pos)

    # ---- 贴地抬升 + x/y 锚定 ----
    lift = 0.0
    if ground == "lift":
        lift = -float(body_pos_w[..., 2].min())
        body_pos_w[..., 2] += lift
    if anchor:
        body_pos_w[..., :2] -= body_pos_w[0, 0, :2]

    # ---- 重采样 60 → 50 ----
    joint_pos = resample(joint_pos, ep["src_fps"], dst_fps)
    body_pos_w = resample(body_pos_w, ep["src_fps"], dst_fps)
    body_quat_w = nlerp_quat(resample(body_quat_w, ep["src_fps"], dst_fps))

    # ---- 速度：由重采样后的轨迹差分（与参考位置自洽） ----
    dt = 1.0 / dst_fps
    joint_vel = np.gradient(joint_pos, dt, axis=0)
    body_lin_vel_w = np.gradient(body_pos_w, dt, axis=0)
    body_ang_vel_w = angular_velocity(body_quat_w, dst_fps)

    return {
        "joint_pos": joint_pos.astype(np.float32),
        "joint_vel": joint_vel.astype(np.float32),
        "body_pos_w": body_pos_w.astype(np.float32),
        "body_quat_w": body_quat_w.astype(np.float32),
        "body_lin_vel_w": body_lin_vel_w.astype(np.float32),
        "body_ang_vel_w": body_ang_vel_w.astype(np.float32),
        "fps": np.array([dst_fps], dtype=np.float64),
        "joint_names": np.array([str(x) for x in info.joint_names[1:]]),
        "body_names": np.array([str(x) for x in info.body_names[1:]]),
        "lift_m": lift,
        "frames": int(len(joint_pos)),
    }


@dataclass
class ModelInfo:
    """Q1 模型与从 MJCF 读出的名称表（MuJoCo 的 MjModel 是 C 扩展类型，挂不上自定义属性）。"""

    xml: str
    joint_names: list[str]
    body_names: list[str]


def _load_model(xml: str) -> ModelInfo:
    import mujoco  # noqa: PLC0415

    model = mujoco.MjModel.from_xml_path(xml)
    return ModelInfo(
        xml=xml,
        joint_names=[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
                     for i in range(model.njnt)],
        body_names=[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
                    for i in range(model.nbody)],
    )


def _reorder_joints(joint_pos: np.ndarray, state_names: list[str], info: ModelInfo) -> np.ndarray:
    """把 LeRobot 的列序按名字映射到 MJCF 的 joint 序（跳过 floating_base_joint）。"""
    mj_joints = [str(n) for n in info.joint_names[1:]]
    if list(state_names) == mj_joints:
        return joint_pos
    try:
        perm = [list(state_names).index(n) for n in mj_joints]
    except ValueError as exc:
        raise SystemExit(
            f"关节名对不上：LeRobot 有 {state_names}，MJCF 有 {mj_joints}") from exc
    print("[INFO] 关节列序按名字重排（LeRobot 序 → MJCF 序）")
    return joint_pos[:, perm]


def check_fixed_base(ep: dict, state_names: list[str], max_leg_motion: float) -> list[str]:
    """校验"底座固定"假设：腿+腰关节活动范围过大就说明底座在动。"""
    legs = list(range(LEG_JOINT_COUNT))
    rng = ep["joint_pos"][:, legs].max(axis=0) - ep["joint_pos"][:, legs].min(axis=0)
    worst = float(rng.max())
    if worst > max_leg_motion:
        return [f"腿+腰关节活动范围 {worst:.3f} rad > {max_leg_motion}，"
                f"底座可能在移动，固定根假设不成立（需要带 root 轨迹的数据）"]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(
        description="LeRobot 数据集 → mjlab npz（每个 episode 一个文件，固定底座假设）")
    parser.add_argument("dataset", type=Path, help="LeRobot 数据集根目录（含 meta/info.json）")
    parser.add_argument("-o", "--out-dir", type=Path, required=True, help="输出目录")
    parser.add_argument("--fps", type=float, default=MJLAB_FPS, help="目标帧率（mjlab 基准 50）")
    parser.add_argument("--verify", action="store_true", help="转换后校验")
    parser.add_argument("--max-leg-motion", type=float, default=0.5,
                        help="腿+腰关节允许的活动范围（弧度），超过则拒绝转换")
    parser.add_argument("--episode", type=int, default=None, help="只转换指定 episode")
    parser.add_argument("--name", default=None, help="覆盖输出文件名（仅单 episode 时有效）")
    args = parser.parse_args()

    xml = find_q1_xml()
    if xml is None:
        print("[ERROR] 找不到 Q1 模型（q1_v3.xml）。设置 Q1_XML 环境变量。", file=sys.stderr)
        return 2
    info = _load_model(xml)

    fps, state_names, episodes = load_episodes(args.dataset)
    if args.episode is not None:
        episodes = [e for e in episodes if e["index"] == args.episode]
        if not episodes:
            print(f"[ERROR] 没有 episode {args.episode}", file=sys.stderr)
            return 2
    for ep in episodes:
        ep["src_fps"] = fps

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_fail = 0
    for ep in episodes:
        name = args.name if (args.name and len(episodes) == 1) else slugify(ep["task"])
        dst = args.out_dir / f"{name}.npz"

        problems = check_fixed_base(ep, state_names, args.max_leg_motion)
        if problems:
            n_fail += 1
            print(f"[FAIL] episode {ep['index']}（{ep['task']}）")
            for p in problems:
                print(f"    - {p}")
            continue

        data = convert_episode(ep, state_names, info, args.fps)
        np.savez_compressed(dst, **{k: v for k, v in data.items()
                                    if k not in ("lift_m", "frames")})
        print(f"[OK] episode {ep['index']}（{ep['task']}）→ {dst.name}")
        print(f"     {data['frames']} 帧 @ {args.fps}fps, 贴地抬升 {data['lift_m']:.3f} m, "
              f"pelvis 首帧 z = {data['body_pos_w'][0, 0, 2]:.3f} m")

        if args.verify:
            vproblems, notes = verify_mjlab_npz(dst, fk=True)
            if vproblems:
                n_fail += 1
                print("     校验发现问题:")
                for p in vproblems:
                    print(f"       - {p}")
                if any("超限" in p for p in vproblems):
                    print("       · 关节超限通常意味着数据录自 q1_v3_full_range.xml / "
                          "q1_v3_mc.xml（宽限位模型）；标准 q1_v3.xml 环境里该姿势不可达，"
                          "不能直接用于跟踪训练，只能用于格式/可视化验证。")
            else:
                print("     校验: OK")

    print()
    print(f"共 {len(episodes)} 个 episode，失败 {n_fail}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
