#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
《机器人控制技术》课程项目 — 公共库
SO-ARM101 机械臂物品抓取实验（MuJoCo）

本文件提供（学生无需修改）：
  1. 场景构建与模型加载（含物块、放置区、相机、伺服参数）
  2. 运动学查询对象 Kinematics（正运动学 / 爪尖中点 / 雅可比 / 接近轴）
  3. 动力学执行框架（位置伺服 + mj_step + 平滑轨迹采样）
  4. 8 阶段抓取状态机、过程监控、成功判定
  5. GIF 录制、结果记录、命令行参数与 --selftest 逆解自检

学生需要完成的内容在 so101_grasp_template.py 中：
  - ik_solve()：带姿态约束的 DLS 逆解 + 路径跟踪
  - trajectory_sample()：归一化时间的平滑轨迹插值

参考实现见 so101_grasp_demo.py。

设计原则（课程核心）：
  * 规划与执行分离：逆解只在 Kinematics 内部的草稿 MjData 上求解，
    绝不修改真实仿真状态；真实动作只通过 ctrl + mj_step 产生。
  * 手爪工具点是"两爪指尖中点"而非 site 原点；单动爪闭合走弧线，
    中点必须实时测量，不能用固定偏移线性外推。
"""
import argparse
import json
import os
import sys
import threading
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MENAGERIE = os.path.join(HERE, "mujoco_menagerie", "robotstudio_so101")

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper"]
ARM_JOINT_NAMES = JOINT_NAMES[:5]

# 手臂关节限位（弧度），取自 so101.xml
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
TILT = TILT / np.linalg.norm(TILT)

# 演示用伺服参数（比官方模型更强，教学用；见文档说明）
SERVO_KP, SERVO_KV, SERVO_FMAX = 3000.0, 30.0, 15.0

CAMERA = "obs"
HOME = np.array([0.0, 0.6, -1.2, 0.6, 0.0, GRIP_OPEN])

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


# ======================================================================
# 异常类型
# ======================================================================
class TemplateError(ValueError):
    """学生实现/返回值不符合接口约定时抛出的可读错误。"""


class ViewerClosed(RuntimeError):
    """交互查看器被用户关闭。"""


# ======================================================================
# 场景与模型
# ======================================================================
def build_model(box_pos, drop_pos, boost_servo=True):
    """构建场景并加载模型（物块、放置区、伺服增强）。"""
    xml = SCENE_XML.format(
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


def joint_indices(model):
    """返回 (q_idx, c_idx)：6 个关节的 qpos 地址与执行器 id。"""
    q_idx = np.array([model.joint(n).qposadr[0] for n in JOINT_NAMES], dtype=int)
    c_idx = np.array([model.actuator(n).id for n in JOINT_NAMES], dtype=int)
    return q_idx, c_idx


# ======================================================================
# 夹爪几何工具
# ======================================================================
def jaw_geom_ids(model):
    """固定爪/移动爪指尖小球几何体的 id。"""
    f_ids = [i for i in range(model.ngeom)
             if model.geom(i).name.startswith("fixed_jaw_sph_tip")]
    m_ids = [i for i in range(model.ngeom)
             if model.geom(i).name.startswith("moving_jaw_sph_tip")]
    if not f_ids or not m_ids:
        raise RuntimeError("模型中未找到爪尖几何体 fixed/moving_jaw_sph_tip，"
                           "请检查 so101.xml 版本。")
    return f_ids, m_ids


def jaw_midpoint(model, data):
    """两爪指尖中点、固定爪尖中心、移动爪尖中心（世界系）。"""
    f_ids, m_ids = jaw_geom_ids(model)
    f = np.mean([data.geom_xpos[i] for i in f_ids], axis=0)
    m = np.mean([data.geom_xpos[i] for i in m_ids], axis=0)
    return (f + m) / 2.0, f, m


def mid_jacobian(model, data, f_ids=None, m_ids=None):
    """两爪指尖中点的位置雅可比 (3, nv)：两端雅可比平均（数值精确）。"""
    if f_ids is None or m_ids is None:
        f_ids, m_ids = jaw_geom_ids(model)
    jac = np.zeros((3, model.nv))
    j = np.zeros((3, model.nv))
    ids = list(f_ids) + list(m_ids)
    for i in ids:
        j[:] = 0.0
        mujoco.mj_jacGeom(model, data, j, None, i)
        jac += j
    return jac / len(ids)


# ======================================================================
# 运动学查询对象（学生唯一需要使用的运动学接口）
# ======================================================================
class Kinematics:
    """持有独立草稿 MjData 的运动学查询器。

    逆解迭代只写这份草稿，真实仿真的 data 不会被污染。
    学生可用接口：
        kin.arm()                 -> (5,) 当前手臂关节角
        kin.set_arm(q)            -> 写入草稿并 mj_forward
        kin.tip_mid()             -> (3,) 两爪尖中点（世界系）
        kin.tip_jacobian()        -> (3,5) 中点位置雅可比（相对手臂关节）
        kin.site_rot_jacobian()   -> (3,5) site 角速度雅可比（相对手臂关节）
        kin.approach_axis()       -> (3,) gripperframe site 的 x 轴（世界系）
        kin.site_rotation()       -> (3,3) gripperframe site 的姿态矩阵
    """

    def __init__(self, model, data0, q_arm):
        self.model = model
        self.q_arm = np.asarray(q_arm, dtype=int)
        self.scratch = mujoco.MjData(model)
        self.scratch.qpos[:] = data0.qpos[:]
        self.scratch.ctrl[:] = data0.ctrl[:]
        self.site_id = model.site("gripperframe").id
        self.f_ids, self.m_ids = jaw_geom_ids(model)
        self._jac = np.zeros((3, model.nv))
        mujoco.mj_forward(model, self.scratch)

    # ---------- 状态读写 ----------
    def arm(self):
        return self.scratch.qpos[self.q_arm].copy()

    def set_arm(self, q):
        q = _as_arm_vec(q, "set_arm(q)")
        self.scratch.qpos[self.q_arm] = q
        mujoco.mj_forward(self.model, self.scratch)

    # ---------- 正运动学 ----------
    def tip_mid(self):
        """两爪尖中点（直接用草稿数据实时测量）。"""
        f = np.mean([self.scratch.geom_xpos[i] for i in self.f_ids], axis=0)
        m = np.mean([self.scratch.geom_xpos[i] for i in self.m_ids], axis=0)
        return (f + m) / 2.0

    def site_rotation(self):
        return self.scratch.site_xmat[self.site_id].reshape(3, 3).copy()

    def approach_axis(self):
        """夹爪接近轴：site 的 x 轴（指向爪尖）。"""
        return self.site_rotation()[:, 0].copy()

    # ---------- 雅可比 ----------
    def tip_jacobian(self):
        """爪尖中点线速度雅可比的 5 个手臂列 (3,5)。"""
        jac = np.zeros((3, self.model.nv))
        j = np.zeros((3, self.model.nv))
        ids = list(self.f_ids) + list(self.m_ids)
        for i in ids:
            j[:] = 0.0
            mujoco.mj_jacGeom(self.model, self.scratch, j, None, i)
            jac += j
        return (jac / len(ids))[:, self.q_arm].copy()

    def site_rot_jacobian(self):
        """site 角速度雅可比的 5 个手臂列 (3,5)。"""
        jo = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.scratch, None, jo, self.site_id)
        return jo[:, self.q_arm].copy()


# ======================================================================
# 返回值检查（模板自检，学生无需修改）
# ======================================================================
def _as_arm_vec(x, where):
    v = np.asarray(x, dtype=float).reshape(-1)
    if v.shape != (5,):
        raise TemplateError(
            f"{where} 必须返回形状 (5,) 的手臂关节角，当前形状为 {v.shape}")
    if not np.all(np.isfinite(v)):
        raise TemplateError(f"{where} 返回了 NaN/Inf，请检查除零与数值发散")
    return v


def _check_limits(q, where, tol=1e-3):
    # 容差 1e-3 rad：仿真积分后的实际 qpos 可能在限位上越界 1e-6 量级，
    # 这不是学生的错误；真正的越界（如轨迹过冲）会远大于该容差。
    lo, hi = JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]
    bad = np.where((q < lo - tol) | (q > hi + tol))[0]
    if len(bad):
        info = ", ".join(
            f"{ARM_JOINT_NAMES[i]}={q[i]:.3f}（限位 {lo[i]:.3f}~{hi[i]:.3f}）"
            for i in bad)
        raise TemplateError(f"{where} 超出关节限位: {info}")


def check_ik(model, data, q_arm, q_target, target, approach):
    """独立校验逆解结果（不复用学生代码），返回 (位置残差 m, 接近轴偏差 °)。"""
    q = _as_arm_vec(q_target, "ik_solve 的返回值")
    _check_limits(q, "ik_solve 的返回值")
    kin = Kinematics(model, data, q_arm)
    kin.set_arm(q)
    target = np.asarray(target, dtype=float)
    approach = np.asarray(approach, dtype=float)
    pos_err = float(np.linalg.norm(kin.tip_mid() - target))
    axis = kin.approach_axis()
    c = float(np.clip(np.dot(axis, approach / np.linalg.norm(approach)), -1.0, 1.0))
    ang_err = float(np.degrees(np.arccos(c)))
    return pos_err, ang_err


def check_trajectory(trajectory_sample, q0, q1):
    """校验轨迹函数的端点、有限性与关节限位（执行前调用）。"""
    q0 = _as_arm_vec(q0, "execute_stage 的起点")
    q1 = _as_arm_vec(q1, "ik_solve 的返回值")
    for s in np.linspace(0.0, 1.0, 11):
        q = _as_arm_vec(trajectory_sample(q0, q1, float(s)),
                        f"trajectory_sample(q0, q1, s={s:.2f})")
        _check_limits(q, f"trajectory_sample 在 s={s:.2f} 处")
    q_start = _as_arm_vec(trajectory_sample(q0, q1, 0.0), "trajectory_sample(s=0)")
    q_end = _as_arm_vec(trajectory_sample(q0, q1, 1.0), "trajectory_sample(s=1)")
    if not np.allclose(q_start, q0, rtol=0.0, atol=1e-6):
        raise TemplateError("trajectory_sample 在 s=0 处必须精确返回起点 q0")
    if not np.allclose(q_end, q1, rtol=0.0, atol=1e-6):
        raise TemplateError("trajectory_sample 在 s=1 处必须精确返回终点 q1")


# ======================================================================
# 仿真与录制
# ======================================================================
class Sim:
    """封装 mj_step、查看器同步、GIF 帧采集与实时节拍。"""

    def __init__(self, model, data, viewer=False, render=True,
                 fps=15, width=480, height=320, camera=CAMERA):
        self.model = model
        self.data = data
        self.fps = max(1, int(fps))
        self.camera = camera
        self.frames = []
        self.renderer = None
        self.gl_backend = None       # "egl" / "glfw" / "osmesa"，用于退出处理
        self.mviewer = None
        self._viewer_thread = None
        self._closed = False

        self.q_idx, self.c_idx = joint_indices(model)
        self.q_arm, self.c_arm = self.q_idx[:5], self.c_idx[:5]
        self.q_grip = int(self.q_idx[5])
        self.c_grip = int(self.c_idx[5])

        dt = model.opt.timestep
        self._frame_every = max(1, int(1.0 / (dt * self.fps)))
        self._sync_every = max(1, int(0.02 / dt))     # 查看器刷新率 ≈50 Hz
        self._i = 0
        self._t_sim = 0.0
        self._wall0 = time.perf_counter()

        if viewer:
            # 查看器使用 GLFW 窗口，与 MUJOCO_GL=egl/osmesa 无关
            from mujoco.viewer import launch_passive
            threads_before = set(threading.enumerate())
            try:
                self.mviewer = launch_passive(model, data)
            except Exception as e:                     # noqa: BLE001
                print(f"无法打开 MuJoCo 查看器: {e}")
                print("  请在 WSLg/桌面环境运行（DISPLAY 已设置），"
                      "且不要设置 MUJOCO_GL=osmesa。")
                raise
            self._viewer_thread = next(
                iter(set(threading.enumerate()) - threads_before), None)
        elif render:
            self.renderer = mujoco.Renderer(
                model, height=height, width=width)
            try:
                self.gl_backend = type(
                    self.renderer._gl_context).__module__.split(".")[-1]
            except AttributeError:
                self.gl_backend = None

    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            self._i += 1
            self._t_sim += self.model.opt.timestep

            if self.mviewer is not None and self._i % self._sync_every == 0:
                if not self.mviewer.is_running():
                    raise ViewerClosed("查看器窗口已关闭，仿真提前结束。")
                self.mviewer.sync()
                lag = (self._wall0 + self._t_sim) - time.perf_counter()
                if lag > 0:
                    time.sleep(lag)
                elif lag < -1.0:                       # 卡顿超过 1 s 重新对齐
                    self._wall0 = time.perf_counter() - self._t_sim

            if self.renderer is not None and self._i % self._frame_every == 0:
                self.renderer.update_scene(self.data, camera=self.camera)
                self.frames.append(self.renderer.render().copy())

    def advance(self, dur):
        n = max(1, int(dur / self.model.opt.timestep))
        self.step(n)

    def save_gif(self, path):
        if not self.frames:
            return None
        try:
            import imageio
        except ImportError:
            print("（未安装 imageio，跳过 GIF：pip install imageio）")
            return None
        imageio.mimsave(path, self.frames, fps=self.fps)
        return path

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.renderer is not None:
            # 显式释放离屏渲染上下文，避免解释器退出时 EGL/OSMesa
            # 清理顺序问题（WSL 上曾观察到退出时段错误）。
            self.renderer.close()
            self.renderer = None
        if self.mviewer is not None:
            self.mviewer.close()
            # 渲染线程为 daemon；等待其退出可避免 WSLg 上 GLFW 清理竞争
            if self._viewer_thread is not None:
                self._viewer_thread.join(timeout=2.0)
            time.sleep(0.2)
            self.mviewer = None


# ======================================================================
# 抓取阶段表与执行
# ======================================================================
def build_stages(box_pos, drop_pos):
    """8 阶段抓取任务表（与参考实现一致）。

    返回字典列表，字段：
      name     阶段名
      target   None 表示只操作夹爪；否则为期望两爪尖中点世界坐标 (3,)
      approach 期望接近轴（世界系单位向量）
      ko       姿态误差权重
      grip     本阶段夹爪指令（rad）
    """
    box_pos = np.asarray(box_pos, dtype=float)
    drop_pos = np.asarray(drop_pos, dtype=float)
    above = box_pos + np.array([0.0, 0.0, 0.10])     # 物块上方 10cm
    lift = box_pos + np.array([0.0, 0.0, 0.10])      # 提升高度
    carry = drop_pos + np.array([0.0, 0.0, 0.10])    # 放置区上方
    place = drop_pos.copy()                          # 放置点
    return [
        # 注意：下降对准阶段必须"夹爪保持不动"——动爪扫掠会把物块弹飞。
        # 先在物块上方收拢到半开，再保持半开下降对准，最后才渐进闭合。
        dict(name="① 移动到物块上方 (IK)", target=above, approach=VERT,
             ko=0.6, grip=GRIP_MID),
        dict(name="② 下降对准物块 (IK)", target=box_pos, approach=VERT,
             ko=0.6, grip=GRIP_MID),
        dict(name="③ 闭合夹爪", target=None, approach=VERT,
             ko=0.0, grip=GRIP_CLOSE),
        dict(name="④ 提升 (IK)", target=lift, approach=TILT,
             ko=0.15, grip=GRIP_CLOSE),
        dict(name="⑤ 搬运到放置区 (IK)", target=carry, approach=TILT,
             ko=0.15, grip=GRIP_CLOSE),
        dict(name="⑥ 下降到放置区 (IK)", target=place, approach=TILT,
             ko=0.15, grip=GRIP_CLOSE),
        dict(name="⑦ 张开释放", target=None, approach=VERT,
             ko=0.0, grip=GRIP_OPEN),
        dict(name="⑧ 撤回收臂 (IK)", target=place + np.array([0, 0, 0.10]),
             approach=VERT, ko=0.3, grip=GRIP_OPEN),
    ]


def execute_stage(sim, q_target, grip_cmd, trajectory_sample, dur=3.0):
    """动力学执行：用学生轨迹函数平滑跟踪目标关节角。

    每个仿真步调用 trajectory_sample(q0, q_target, s)，s∈[0,1)。
    起止速度为零的平滑轨迹可避免位置伺服瞬间输出大力矩把物块甩飞。
    """
    q_target = _as_arm_vec(q_target, "execute_stage 的目标")
    q0 = sim.data.qpos[sim.q_arm].copy()
    check_trajectory(trajectory_sample, q0, q_target)

    # 夹爪指令在阶段开始时给定，与手臂运动并行
    sim.data.ctrl[sim.c_grip] = grip_cmd

    n = max(1, int(dur / sim.model.opt.timestep))
    for i in range(n):
        s = i / n
        q = _as_arm_vec(trajectory_sample(q0, q_target, s),
                        f"trajectory_sample(q0, q1, s={s:.3f})")
        _check_limits(q, f"trajectory_sample 在 s={s:.3f} 处")
        sim.data.ctrl[sim.c_arm] = q
        sim.step()

    # 末端收敛
    sim.data.ctrl[sim.c_arm] = q_target
    sim.advance(0.5)


def drive_gripper(sim, grip_cmd, gradual=False):
    """夹爪单独动作：闭合建议渐进（避免动爪扫掠弹飞物块）。"""
    if gradual:
        start = float(sim.data.qpos[sim.q_grip])
        for g in np.linspace(start, grip_cmd, 6):
            sim.data.ctrl[sim.c_grip] = g
            sim.advance(0.25)
    else:
        sim.data.ctrl[sim.c_grip] = grip_cmd
        sim.advance(0.8)


# ======================================================================
# 主流程
# ======================================================================
def run_grasp(ik_solve, trajectory_sample, box_pos, drop_pos,
              gif="grasp_demo.gif", viewer=False, render=True,
              fps=15, verbose=True):
    """完整抓取流程。ik_solve / trajectory_sample 由学生文件提供。"""
    box_pos = np.asarray(box_pos, dtype=float)
    drop_pos = np.asarray(drop_pos, dtype=float)

    model = build_model(box_pos, drop_pos)
    data = mujoco.MjData(model)
    sim = Sim(model, data, viewer=viewer, render=render, fps=fps)

    data.qpos[sim.q_idx] = HOME
    data.ctrl[sim.c_idx] = HOME
    try:
        sim.advance(1.0)

        if verbose:
            mode = ("交互查看器" if viewer else
                    ("GIF 录制" if render else "关闭（快速调试）"))
            print("=" * 66)
            print("SO-ARM101 抓取仿真实验（MuJoCo）")
            print(f"  物块: {box_pos}   放置区: {drop_pos}")
            print(f"  渲染: {mode}")
            print("=" * 66)

        box_body = model.body("target_box")
        records = []
        prev_grip = float(HOME[5])       # 用于识别"本阶段夹爪开合是否变化"

        for st in build_stages(box_pos, drop_pos):
            name, target = st["name"], st["target"]
            grip = st["grip"]
            pos_err = ang_err = exec_err = None

            if verbose:
                print(f"\n[{name}]", end=" ")

            try:
                if target is not None:
                    kin = Kinematics(model, data, sim.q_arm)
                    q_target, _ = ik_solve(
                        kin, target, st["approach"], ko=st["ko"])
                    pos_err, ang_err = check_ik(
                        model, data, sim.q_arm, q_target, target,
                        st["approach"])
                    if verbose:
                        print(f"| 规划残差 {pos_err * 1000:5.1f} mm"
                              f" | 接近轴 {ang_err:4.1f}°", end=" ")
                    execute_stage(sim, q_target, grip, trajectory_sample)
                    exec_err = float(np.linalg.norm(
                        jaw_midpoint(model, data)[0] - target))
                else:
                    drive_gripper(sim, grip, gradual=(grip == GRIP_CLOSE))
            except TemplateError as e:
                raise TemplateError(f"[{name}] {e}") from e

            mid, f, m = jaw_midpoint(model, data)
            box_z = float(data.xpos[box_body.id][2])
            opening = float(np.linalg.norm(m - f))
            if verbose:
                print(f"| 物块高度 {box_z * 1000:4.0f} mm"
                      f" | 开口 {opening * 1000:4.0f} mm")
                # 夹爪开合会改变两爪中点位置（单动爪走弧线），
                # 这种阶段的偏差不是手臂执行误差，故不打印。
                if exec_err is not None and grip == prev_grip:
                    print(f"   执行后爪心偏差 {exec_err * 1000:5.1f} mm")

            prev_grip = grip
            records.append(dict(
                stage=name,
                target=None if target is None else target.tolist(),
                plan_err_mm=None if pos_err is None else pos_err * 1000.0,
                approach_err_deg=None if ang_err is None else ang_err,
                exec_err_mm=None if exec_err is None else exec_err * 1000.0,
                box_z_mm=box_z * 1000.0,
                opening_mm=opening * 1000.0,
                grip_cmd=grip,
            ))

        # 稳定后判定
        sim.advance(1.0)
        box_final = data.xpos[box_body.id].copy()
        dist_xy = float(np.linalg.norm(box_final[:2] - drop_pos[:2]))
        success = bool(dist_xy < 0.06 and box_final[2] < 0.04)
    finally:
        sim.close()

    if verbose:
        print("\n" + "=" * 66)
        print(f"结果判定: 物块最终位置 {np.round(box_final, 3)}")
        print(f"          距放置区中心 {dist_xy * 100:.1f} cm")
        print(f"          抓取并放置: {'成功 ✓' if success else '失败 ✗'}")
        print("=" * 66)

    if gif and sim.frames:
        saved = sim.save_gif(gif)
        if saved and verbose:
            print(f"过程记录: {os.path.abspath(saved)} "
                  f"({len(sim.frames)} 帧)")

    result = dict(
        success=success,
        box_pos=box_pos.tolist(),
        drop_pos=drop_pos.tolist(),
        box_final=box_final.tolist(),
        dist_xy_m=dist_xy,
        gl_backend=sim.gl_backend,
        stages=records,
    )
    if gif:
        json_path = os.path.splitext(gif)[0] + "_result.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        if verbose:
            print(f"结果数据: {os.path.abspath(json_path)}")

    return result


# ======================================================================
# 逆解自检（只做运动学，不跑接触仿真）
# ======================================================================
def selftest(ik_solve, box_pos, drop_pos, pos_tol_mm=15.0, ang_tol_deg=12.0):
    """用任务表的全部 IK 目标检验逆解，返回是否全部通过。

    目标按任务顺序串联（每段以上一段解为初值），与真实执行流程一致，
    但不运行动力学——用于快速定位"是逆解写错了还是执行/接触的问题"。
    """
    box_pos = np.asarray(box_pos, dtype=float)
    drop_pos = np.asarray(drop_pos, dtype=float)
    model = build_model(box_pos, drop_pos)
    data = mujoco.MjData(model)
    q_idx, c_idx = joint_indices(model)
    q_arm = q_idx[:5]
    data.qpos[q_idx] = HOME
    data.ctrl[c_idx] = HOME
    mujoco.mj_forward(model, data)

    print("=" * 66)
    print("逆解自检（--selftest：仅运动学，不运行接触仿真）")
    print(f"  判定阈值: 位置残差 < {pos_tol_mm:.0f} mm, "
          f"接近轴偏差 < {ang_tol_deg:.0f}°")
    print("=" * 66)

    all_ok = True
    for st in build_stages(box_pos, drop_pos):
        if st["target"] is None:
            continue
        kin = Kinematics(model, data, q_arm)
        q_target, _ = ik_solve(kin, st["target"], st["approach"], ko=st["ko"])
        pos_err, ang_err = check_ik(
            model, data, q_arm, q_target, st["target"], st["approach"])
        ok = pos_err * 1000.0 < pos_tol_mm and ang_err < ang_tol_deg
        all_ok = all_ok and ok
        print(f"[{st['name']}]  规划残差 {pos_err * 1000:6.2f} mm | "
              f"接近轴 {ang_err:4.1f}°  {'PASS' if ok else 'FAIL'}")
        # 串联：下一段以上一段的目标角为初值（仅运动学）
        data.qpos[q_arm] = q_target
        mujoco.mj_forward(model, data)

    print("=" * 66)
    print(f"自检结果: {'全部通过 ✓' if all_ok else '存在未通过项 ✗'}")
    return all_ok


# ======================================================================
# 命令行入口（模板与参考实现共用）
# ======================================================================
def _print_not_implemented(e, template_name):
    print(f"\n[模板未完成] {e}")
    print(f"  请编辑 {template_name} 中的 ik_solve() / trajectory_sample()，"
          "完成 TODO 后再运行。")


def main(ik_solve, trajectory_sample, default_gif,
         template_name="so101_grasp_template.py", argv=None):
    ap = argparse.ArgumentParser(
        description="SO-ARM101 MuJoCo 抓取实验（模板：需实现逆解与轨迹）")
    ap.add_argument("--viewer", action="store_true",
                    help="打开 MuJoCo 交互查看器（需 WSLg/桌面）")
    ap.add_argument("--box", type=float, nargs=3,
                    default=[0.20, 0.08, 0.01], metavar=("X", "Y", "Z"),
                    help="物块位置（米），默认 0.20 0.08 0.01")
    ap.add_argument("--drop", type=float, nargs=3,
                    default=[0.12, -0.16, 0.01], metavar=("X", "Y", "Z"),
                    help="放置区位置（米），默认 0.12 -0.16 0.01")
    ap.add_argument("--gif", default=default_gif,
                    help=f"过程 GIF 路径（默认 {default_gif}）")
    ap.add_argument("--no-render", action="store_true",
                    help="关闭渲染，只跑控制逻辑（快速调试用）")
    ap.add_argument("--fps", type=int, default=15,
                    help="GIF 录制帧率（默认 15）")
    ap.add_argument("--selftest", action="store_true",
                    help="只运行逆解自检，不跑接触仿真")
    args = ap.parse_args(argv)

    box_pos = np.asarray(args.box, dtype=float)
    drop_pos = np.asarray(args.drop, dtype=float)

    try:
        if args.selftest:
            ok = selftest(ik_solve, box_pos, drop_pos)
            return 0 if ok else 1
        result = run_grasp(
            ik_solve, trajectory_sample, box_pos, drop_pos,
            gif=args.gif, viewer=args.viewer,
            render=not args.no_render, fps=args.fps)
    except NotImplementedError as e:
        _print_not_implemented(e, template_name)
        return 1
    except TemplateError as e:
        print(f"\n[模板检查未通过] {e}")
        return 1
    except ViewerClosed as e:
        print(f"\n{e}")
        return 1

    rc = 0 if result["success"] else 1
    # WSL2 + EGL：部分 NVIDIA 驱动在解释器退出阶段会段错误（GIF/JSON
    # 其实已经保存成功）。直接结束进程，避免把成功运行报告成 exit 139。
    if result.get("gl_backend") == "egl" and not args.viewer:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
    return rc


if __name__ == "__main__":
    print("这是公共库，不直接运行。请运行 so101_grasp_demo.py "
          "或 so101_grasp_template.py。")
    sys.exit(0)