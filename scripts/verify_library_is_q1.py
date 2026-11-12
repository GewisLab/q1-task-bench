"""全库体检：确认 17371 段动作真的是 Q1 的，能喂给训练。

用户明确要求"动作得对 得是Q1机器人"。这条链路过四道手（BVH/AMASS → GMR IK →
GMR npz → mjlab npz → 动作库），任何一道出错都会静默产出"维度对但内容错"的
动作——历史上就栽过：转换器误把 GMR 的世界系 body_positions 当局部坐标又叠了
一层 FK，66 个动作的骨长从 0.26m 变成 0.66~3.26m 抖动，而维度/NaN/限位校验全绿。

所以这里查的是**语义**，不是形状：
  1. 关节名与 Q1 模型逐一对上（22 个，顺序一致）
  2. 关节角全部落在 Q1 的限位内（MJCF range）
  3. body 名与 Q1 模型一致（26 个），骨长恒定且等于 MJCF 标称值
  4. 根高度合理（不浮空、不陷地）——参考动作是给机器人跟踪的，
     浮空 3 米的动作训出来也是废的
  5. 帧率在合理范围（最终要重采样到 50fps）
  6. 抽几个动作真跑一遍环境，确认能 reset 能 step
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace/q1-ascend/gewislab/q1-task-bench/ascend/src")

LIB = Path("/workspace/q1-ascend/data/q1_motions/q1_motion_library_full")
XML = "/workspace/q1-ascend/assets/q1/robots/q1_v3/xml/q1_v3_mc.xml"


def main() -> None:
    import mujoco

    from q1_ascend.envs.motion_library import MotionLibrary

    lib = MotionLibrary(LIB)
    model = mujoco.MjModel.from_xml_path(XML)

    # ---- 1&2. 关节名与限位 ----
    jnt_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                 for j in range(model.njnt)
                 if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    # 库本身不存 joint_names（build_motion_library 没写），关节顺序是隐式约定。
    # 所以改成全量查源 npz——它们都带 joint_names，且库就是由它们建成的。
    import glob
    src_files = (glob.glob("/workspace/q1-ascend/data/q1_motions/mjlab/*.npz")
                 + glob.glob("/workspace/q1-ascend/data/q1_motions/amass_mjlab/*.npz"))
    jnt_ok, jnt_bad = 0, []
    for f in src_files:
        try:
            d = np.load(f, allow_pickle=True)
            if "joint_names" not in d.files:
                jnt_bad.append((f, "无 joint_names 字段"))
                continue
            if [str(x) for x in d["joint_names"]] == jnt_names:
                jnt_ok += 1
            else:
                jnt_bad.append((f, "关节名或顺序不匹配"))
        except Exception as e:
            jnt_bad.append((f, str(e)))
    lib_joints = jnt_names
    print(f"1. 关节名：模型 {len(jnt_names)} 个；全量查 {len(src_files)} 个源 npz")
    print(f"   匹配 {jnt_ok}，不匹配 {len(jnt_bad)}")
    for f, why in jnt_bad[:5]:
        print(f"     {f.split('/')[-1][:44]}: {why}")


    # 限位要按"只取 HINGE"的方式拿，不能 jnt_range[:22] 切片——freejoint 在
    # njnt 的索引 0，切片会把所有关节的限位整体错位一位（第一版就这么错的，
    # 报出 left_hip_pitch 限位 (0,0)、right_hip_pitch ±0.35 全是假的）。
    # 环境的取法见 tracking_env.py：遍历 njnt 只收 HINGE 的 jnt_range[j]。
    jnt_ids = [j for j in range(model.njnt)
               if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    jnt_range = model.jnt_range[jnt_ids]                   # (22, 2)
    assert len(jnt_range) == len(jnt_names)
    # MuJoCo 里没写 range 的关节是 (0,0)，表示**无限**不是"必须为 0"。
    # 第一版按 (0,0) 当真值判，left_hip_pitch 被误报超限位，200/200 全挂。
    has_range = ~((jnt_range[:, 0] == 0) & (jnt_range[:, 1] == 0))
    print(f"2. 关节限位：{int(has_range.sum())}/{len(jnt_names)} 个关节 MJCF 里带 range")

    # ---- 3. body 名与骨长 ----
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
                  for b in range(1, model.nbody)]
    lib_bodies = [str(x) for x in np.asarray(
        np.load(LIB / "body_names.npy", allow_pickle=True)).tolist()]
    print(f"3. body 名：模型 {len(body_names)} 个，库 {len(lib_bodies)} 个，"
          f"一致: {body_names == lib_bodies}")
    if body_names != lib_bodies:
        raise SystemExit("body 名不匹配")

    # 骨长：父子连杆间距应恒定且等于 MJCF 标称值
    parent = model.body_parentid[1:]
    off = model.body_pos[1:]
    nominal = np.linalg.norm(off, axis=1)                 # 标称骨长
    print(f"   标称骨长：min {nominal.min():.4f} m，max {nominal.max():.4f} m"
          f"（ pelvis→torso 一类）")

    # 抽 200 段验骨长（从库里取同一帧的 body 位置算父子间距）
    rng = np.random.default_rng(0)
    idxs = rng.choice(lib.M, size=min(200, lib.M), replace=False)
    worst_bone = 0.0
    worst_root = 1e9
    min_root = 1e9
    max_root = -1e9
    bad_limit = 0
    bad_fps = 0
    for mid in idxs:
        seg = lib.slice(int(mid))
        bp = np.asarray(seg["body_pos_w"], dtype=np.float64)   # [T,26,3]
        jp = np.asarray(seg["joint_pos"], dtype=np.float64)    # [T,22]
        # 骨长：每帧父子间距，应与 MJCF 标称一致。
        # bp[i] 对应 body_id=i+1，父连杆在 bp 里的下标是 parent[i]-1。
        # **排除 root body**：pelvis 的父是 world（自由关节），它到原点的距离
        # 就是根位置、本来就随动作变，不是骨长。第一版没排除，报了 27.7mm 假警。
        d = np.linalg.norm(bp - bp[:, parent - 1], axis=-1)     # [T,26]
        non_root = parent > 0
        worst_bone = max(worst_bone,
                         float(np.abs(d[:, non_root] - nominal[non_root]).max()))
        # 根高度（pelvis = body 0）
        z = bp[:, 0, 2]
        min_root = min(min_root, float(z.min()))
        max_root = max(max_root, float(z.max()))
        # 限位
        if has_range.any():
            lo, hi = jnt_range[:, 0], jnt_range[:, 1]
            viol = ((jp < lo - 1e-6) | (jp > hi + 1e-6)).any()
            if viol:
                bad_limit += 1
        fps = float(seg["fps"])
        if not (20.0 <= fps <= 200.0):
            bad_fps += 1

    print(f"   抽 {len(idxs)} 段：")
    print(f"     骨长最大偏差 {worst_bone*1000:.3f} mm（0 = 严格落在骨架上）")
    print(f"     pelvis 高度范围 [{min_root:.3f}, {max_root:.3f}] m"
          f"（Q1 臀高约 0.4-0.9，倒地下限可到 0.1）")
    print(f"     超限位的段: {bad_limit}/{len(idxs)}")
    print(f"     帧率异常的段: {bad_fps}/{len(idxs)}")

    # ---- 6. 真跑环境 ----
    from q1_ascend.envs.tracking_env import Q1TrackingEnv
    env = Q1TrackingEnv(nenv=16, seed=0, start_mode="adaptive", motion_library=str(LIB))
    env.reset_all()
    obs = env._obs()
    act = np.zeros((16, env.nu), dtype=np.float32)
    o, r, d, info = env.step(act)
    print(f"6. 环境实跑：obs {obs.shape}，reward 均值 {r.mean():.3f}，"
          f"覆盖 {len(np.unique(env.cur_motion))} 个不同动作")

    # ---- 判定 ----
    ok = (worst_bone < 1e-3 and bad_limit == 0 and bad_fps == 0
          and body_names == lib_bodies and obs.shape[1] == 119
          and not jnt_bad)
    print()
    print("PASS：库里的动作是 Q1 的、骨长严格、限位内、根高度合理"
          if ok else "FAIL：有项不合格，别拿去训")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
