#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
《机器人控制技术》课程项目 — 参考示例
SO-ARM101 机械臂物品抓取实验（MuJoCo 仿真）

功能：
  1. 加载 MuJoCo Menagerie 官方 SO-101 模型（robotstudio_so101）
  2. 桌面上放置一个 2cm 小立方体（自由体）
  3. 用带姿态约束的雅可比法（DLS，阻尼最小二乘）数值逆解，
     把"两爪指尖中点"对准物块中心，夹爪竖直向下
  4. 执行"接近—对准—闭合—提升—搬运—放下—释放"完整流程
  5. 自动判定抓取是否成功，并保存过程 GIF

关键教学点（仿真与课本公式的差别）：
  * 规划与执行分离：IK 在草稿数据上解算关节角（纯运动学），
    实际动作由位置伺服 + 动力学仿真（mj_step）产生。
    直接改写 qpos"瞬移"会破坏接触约束，物块不会跟随手臂。
  * 伺服能力：官方模型舵机力矩限 ±2.94 N·m，重力下垂会破坏
    对准精度；演示中适当提高伺服增益与力矩上限（并说明原因）。
  * 夹爪几何：SO-101 为单动爪夹爪，闭合时动爪走弧线，
    两爪中点不能用线性模型，必须实时测量。

模型几何关系（由 so101.xml 分析得出）：
  - gripperframe site 的 x 轴 = 夹爪接近轴（指向爪尖）
  - gripperframe site 的 z 轴 = 夹爪开合方向
  - 固定爪尖 ≈ site 位置 + R·(0.003, 0, -0.020)
  - gripper 关节：-0.17 rad 闭合（开口≈4.6mm），1.5 rad 全开（≈118mm）

运行：
  MUJOCO_GL=egl python so101_grasp_demo.py      # NVIDIA 驱动（最快）
  MUJOCO_GL=osmesa python so101_grasp_demo.py   # 纯 CPU 软件渲染
  python so101_grasp_demo.py --viewer           # WSLg/桌面 交互查看
"""
import argparse
import os
import sys

import mujoco
import numpy as np
from mujoco import viewer
import time

MENAGERIE = os.path.join(os.path.dirname(__file__), "mujoco_menagerie", "robotstudio_so101")

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper"]

# 关节限位（弧度），取自 so101.xml
JOINT_LIMITS = np.array([
    [-1.91986, 1.91986],    # shoulder_pan
    [-1.74533, 1.74533],    # shoulder_lift
    [-1.69,    1.69],       # elbow_flex
    [-1.65806, 1.65806],    # wrist_flex
    [-2.74385, 2.74385],    # wrist_roll
])

GRIP_OPEN, GRIP_MID, GRIP_CLOSE = 1.5, 0.4, -0.17

VERT = np.array([0.0, 0.0, -1.0])            # 竖直向下接近
TILT = np.array([0.15, 0.0, -0.989])         # 微倾 8.6°，避开腕关节限位
TILT /= np.linalg.norm(TILT)

# 演示用伺服参数（比官方模型更强，教学用；见文档说明）
SERVO_KP, SERVO_KV, SERVO_FMAX = 3000.0, 30.0, 15.0

SCENE_XML = """
<mujoco model="grasp_scene">
  <include file="so101.xml"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="160" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge"
             rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>

  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
    <camera name="obs" pos="0.55 -0.75 0.55" xyaxes="0.75 0.66 0 -0.32 0.36 0.88"/>

    <!-- 待抓取物块：2cm 立方体、20g（与 LeRobot 仿真惯例一致） -->
    <body name="target_box" pos="{box_pos}">
      <freejoint/>
      <geom name="box" type="box" size="0.01 0.01 0.01" mass="0.02"
            rgba="0.9 0.2 0.2 1" friction="1.5 0.005 0.0005" solref="0.01 1"/>
    </body>

    <!-- 放置区（半透明绿盘，仅视觉，不参与碰撞） -->
    <body name="drop_zone" pos="{drop_pos}">
      <geom type="cylinder" size="0.05 0.002" rgba="0.2 0.8 0.3 0.4" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""


def build_model(box_pos, drop_pos, boost_servo=True):
    xml = SCENE_XML.format(menagerie=MENAGERIE,
                           box_pos=" ".join(f"{v:.4f}" for v in box_pos),
                           drop_pos=" ".join(f"{v:.4f}" for v in drop_pos))
    scene_path = os.path.join(MENAGERIE, "scene_grasp.xml")
    with open(scene_path, "w", encoding="utf-8") as f:
        f.write(xml)
    model = mujoco.MjModel.from_xml_path(scene_path)
    if boost_servo:
        # 位置伺服：force = kp*(ctrl-q) - kv*qdot，并放大力矩上限
        model.actuator_gainprm[:, 0] = SERVO_KP
        model.actuator_biasprm[:, 1] = -SERVO_KP
        model.actuator_biasprm[:, 2] = -SERVO_KV
        model.actuator_forcerange[:] = [[-SERVO_FMAX, SERVO_FMAX]] * model.nu
    return model


def jaw_geom_ids(model):
    """固定爪/移动爪指尖小球几何体的 id。"""
    f = [i for i in range(model.ngeom) if model.geom(i).name.startswith("fixed_jaw_sph_tip")]
    m = [i for i in range(model.ngeom) if model.geom(i).name.startswith("moving_jaw_sph_tip")]
    return f, m


def jaw_midpoint(model, data):
    f_ids, m_ids = jaw_geom_ids(model)
    f = np.mean([data.geom_xpos[i] for i in f_ids], axis=0)
    m = np.mean([data.geom_xpos[i] for i in m_ids], axis=0)
    return (f + m) / 2, f, m


def mid_jacobian(model, data, f_ids, m_ids):
    """两爪指尖中点的位置雅可比：两端雅可比平均（数值上精确）。"""
    jac = np.zeros((3, model.nv))
    j = np.zeros((3, model.nv))
    for i in f_ids + m_ids:
        mujoco.mj_jacGeom(model, data, j, None, i)
        jac += j
    return jac / (len(f_ids) + len(m_ids))


def ik_plan(model, data0, q_arm, tip_target, approach, ko=0.6,
            waypoints=12, steps=500, lam=0.02):
    """运动学规划：DLS + 路径跟踪，返回目标关节角（不修改真实 data）。

    目标：两爪指尖中点到达 tip_target，接近轴（site x）对准 approach。
    教学要点：
      位置误差  e_p = p_des − p_mid
      姿态误差  e_o = a_cur × a_des（轴对齐，占 2 自由度）
      Δq = Jᵀ(JJᵀ + λ²I)⁻¹·[e_p; ko·e_o]     （阻尼最小二乘）
      沿直线分段（路径跟踪）避免大跳变陷入局部极小。
      SO-101 手臂 5 关节 = 位置 3 + 接近轴方向 2，约束恰可求解。
    """
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data0.qpos[:]
    scratch.ctrl[:] = data0.ctrl[:]
    sid = model.site("gripperframe").id
    f_ids, m_ids = jaw_geom_ids(model)
    Jo = np.zeros((3, model.nv))

    mujoco.mj_forward(model, scratch)
    p0, _, _ = jaw_midpoint(model, scratch)

    for wi in range(1, waypoints + 1):
        wp = p0 + (tip_target - p0) * wi / waypoints
        for _ in range(steps):
            mujoco.mj_forward(model, scratch)
            mid, _, _ = jaw_midpoint(model, scratch)
            R = scratch.site_xmat[sid].reshape(3, 3)
            e_p = wp - mid
            e_o = np.cross(R[:, 0], approach)
            if np.linalg.norm(e_p) < 3e-4 and (ko == 0 or np.linalg.norm(e_o) < 1e-3):
                break
            Jp = mid_jacobian(model, scratch, f_ids, m_ids)
            mujoco.mj_jacSite(model, scratch, None, Jo, sid)
            J = np.vstack([Jp[:, q_arm], ko * Jo[:, q_arm]])
            e = np.concatenate([e_p, ko * e_o])
            dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), e)
            scratch.qpos[q_arm] = np.clip(scratch.qpos[q_arm] + dq,
                                          JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
    mujoco.mj_forward(model, scratch)
    mid, _, _ = jaw_midpoint(model, scratch)
    err = float(np.linalg.norm(mid - tip_target))
    return scratch.qpos[q_arm].copy(), err


def execute(model, data, q_arm_idx, c_idx, q_target, grip_cmd, dur=3.0,
            renderer=None, frames=None, fps=15, mviewer=None):
    """动力学执行：用余弦缓动轨迹平滑跟踪到目标关节角。

    教学要点：直接"阶跃"设定目标角度会让位置伺服瞬间输出大力矩，
    机械臂猛然甩动，夹住的物块会被甩飞（惯性效应）。真实机器人必须
    做轨迹规划——这里用最简单的余弦缓动（S 形速度曲线）：
        q_d(t) = q_0 + (q_t - q_0) * 0.5 * (1 - cos(pi * t / T))
    起止速度为零，加速度连续，物块在搬运中保持稳定。
    """
    q0 = data.qpos[q_arm_idx].copy()
    dt = model.opt.timestep
    every = max(1, int(1.0 / (dt * fps)))
    n = int(dur / dt)
    data.ctrl[c_idx[5]] = grip_cmd
    for i in range(n):
        s = 0.5 * (1.0 - np.cos(np.pi * min(i / n, 1.0)))
        data.ctrl[c_idx[:5]] = q0 + (q_target - q0) * s
        mujoco.mj_step(model, data)
        if mviewer:
            mviewer.sync()
        if renderer is not None and frames is not None and i % every == 0:
            renderer.update_scene(data, camera="obs")
            frames.append(renderer.render().copy())
    # 末端收敛
    data.ctrl[c_idx[:5]] = q_target
    for i in range(int(0.5 / dt)):
        mujoco.mj_step(model, data)
        if mviewer:
            mviewer.sync()
        if renderer is not None and frames is not None and i % every == 0:
            renderer.update_scene(data, camera="obs")
            frames.append(renderer.render().copy())
    return dur


def step_for(model, data, dur, renderer=None, frames=None, fps=15,mviewer=None):
    dt = model.opt.timestep
    every = max(1, int(1.0 / (dt * fps)))
    n = int(dur / dt)
    for i in range(n):
        mujoco.mj_step(model, data)
        if mviewer:
            mviewer.sync()
        if renderer is not None and frames is not None and i % every == 0:
            renderer.update_scene(data, camera="obs")
            frames.append(renderer.render().copy())


def main():
    ap = argparse.ArgumentParser(description="SO-ARM101 MuJoCo 抓取演示")
    ap.add_argument("--viewer", action="store_true", help="打开交互查看器（需 WSLg/桌面）")
    ap.add_argument("--box", type=float, nargs=3, default=[0.20, 0.08, 0.01])
    ap.add_argument("--drop", type=float, nargs=3, default=[0.12, -0.16, 0.01])
    ap.add_argument("--save-gif", default="grasp_demo.gif")
    args = ap.parse_args()

    box_pos = np.asarray(args.box, dtype=float)
    drop_pos = np.asarray(args.drop, dtype=float)

    model = build_model(box_pos, drop_pos)
    data = mujoco.MjData(model)
    q_idx = np.array([model.joint(n).qposadr[0] for n in JOINT_NAMES])
    c_idx = np.array([model.actuator(n).id for n in JOINT_NAMES])
    q_arm = q_idx[:5]
    box_body = model.body("target_box")

    renderer = None
    mviewer = None
    frames = [] 

    # 如果有--viewer 参数，则打开viewer窗口演示过程，否则的话保存gif动画
    if args.viewer:
        mviewer = mujoco.viewer.launch_passive(model, data)
    else:
        renderer = mujoco.Renderer(model, height=320, width=480)
    

    home = np.array([0.0, 0.6, -1.2, 0.6, 0.0, GRIP_OPEN])
    data.qpos[q_idx] = home
    data.ctrl[c_idx] = home
    step_for(model, data, 1.0, renderer, frames, mviewer=mviewer)

    print("=" * 66)
    print("SO-ARM101 抓取仿真实验（MuJoCo）")
    print(f"  物块: {box_pos}   放置区: {drop_pos}")
    print("=" * 66)



    # 抓取/搬运关键位置
    above = box_pos + np.array([0.0, 0.0, 0.10])     # 物块上方 10cm
    lift = box_pos + np.array([0.0, 0.0, 0.10])      # 提升高度
    carry = drop_pos + np.array([0.0, 0.0, 0.10])    # 放置区上方
    place = drop_pos.copy()                          # 放置点

    stages = [
        # 注意：下降对准阶段必须"夹爪保持不动"——动爪扫掠会把物块弹飞。
        # 先在物块上方收拢到半开，再保持半开下降对准，最后才渐进闭合。
        ("① 移动到物块上方 (IK)",  above,  VERT, 0.6,  GRIP_MID),
        ("② 下降对准物块 (IK)",    box_pos, VERT, 0.6,  GRIP_MID),
        ("③ 闭合夹爪",             None,   VERT, 0.0,  GRIP_CLOSE),
        ("④ 提升 (IK)",            lift,   TILT, 0.15, GRIP_CLOSE),
        ("⑤ 搬运到放置区 (IK)",    carry,  TILT, 0.15, GRIP_CLOSE),
        ("⑥ 下降到放置区 (IK)",    place,  TILT, 0.15, GRIP_CLOSE),
        ("⑦ 张开释放",             None,   VERT, 0.0,  GRIP_OPEN),
        ("⑧ 撤回收臂 (IK)",        place + np.array([0, 0, 0.10]), VERT, 0.3, GRIP_OPEN),
    ]

    for name, target, approach, ko, grip in stages:
        print(f"\n[{name}]", end=" ")
        if target is not None:
            q_target, err = ik_plan(model, data, q_arm, target, approach, ko)
            print(f"| 规划误差 {err*1000:5.1f} mm", end=" ")
            t = execute(model, data, q_arm, c_idx, q_target, grip,
                        renderer=renderer, frames=frames, mviewer = mviewer)
        else:
            if grip == GRIP_CLOSE:
                # 渐进闭合，避免动爪把物块弹飞
                for gc in np.linspace(data.qpos[q_idx[5]], GRIP_CLOSE, 6):
                    data.ctrl[c_idx[5]] = gc
                    step_for(model, data, 0.25, renderer, frames,mviewer = mviewer)
            else:
                data.ctrl[c_idx[5]] = grip
                step_for(model, data, 0.8, renderer, frames,mviewer = mviewer)
            t = 0.0
        mid, f, m = jaw_midpoint(model, data)
        bz = data.xpos[box_body.id][2]
        print(f"| 物块高度 {bz*1000:4.0f} mm | 开口 {np.linalg.norm(m-f)*1000:4.0f} mm")

    # 稳定后判定
    step_for(model, data, 1.0, renderer, frames, mviewer = mviewer)
    box_final = data.xpos[box_body.id].copy()
    dist_xy = float(np.linalg.norm(box_final[:2] - drop_pos[:2]))
    success = dist_xy < 0.06 and box_final[2] < 0.04

    print("\n" + "=" * 66)
    print(f"结果判定: 物块最终位置 {np.round(box_final, 3)}")
    print(f"          距放置区中心 {dist_xy*100:.1f} cm")
    print(f"          抓取并放置: {'成功 ✓' if success else '失败 ✗'}")
    print("=" * 66)

    if mviewer:
        mviewer.close()
        time.sleep(0.2)

    if frames and not args.viewer:
        try:
            import imageio
            imageio.mimsave(args.save_gif, frames, fps=15)
            print(f"过程记录: {os.path.abspath(args.save_gif)} ({len(frames)} 帧)")
        except ImportError:
            print("（未安装 imageio，跳过 GIF：pip install imageio）")


    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
