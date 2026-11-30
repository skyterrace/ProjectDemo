#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
《机器人控制技术》课程项目二 — 参考实例（库文件）
LeKiwi 三轮全向移动底盘：场景构建 + 运动学（几何推导）+ 位姿读取 + 轨迹生成

LeKiwi 模型来源：Ekumen-OS/lekiwi（Hugging Face LeRobot 生态官方仿真）。
注意：官方仓库自带的运动学参数（轮半径 0.05、底盘半径 0.125、轮位 ±30°）
与模型实际几何（胶囊半径 0.051、轮心距 0.1108、轮位 ±60°）不符，
本文件从模型几何自动推导运动学矩阵（见 derive_kinematics）。
"""
import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(HERE, "lekiwi_base")
WHEEL_NAMES = ["base_left_wheel", "base_right_wheel", "base_back_wheel"]

V_MAX = 0.30        # 底盘最大线速度 (m/s)
OMEGA_MAX = 1.2     # 最大自转角速度 (rad/s)
WHEEL_MAX = 20.0    # 轮速限幅 (rad/s)


# ---------------------------------------------------------------- 运动学
def derive_kinematics(model, data):
    """从模型几何推导全向底盘运动学矩阵（正解 F：轮角速度 -> 车体速度）。

    每个麦克纳姆/全向轮给出一个无滑移约束（滚动方向）：
        a_y·vx − a_x·vy − (a·p)·Ω = r·ω_i
    其中 a 为轮轴水平方向（世界系单位向量）、p 为轮心相对底盘中心的位置、
    r 为轮半径。三个约束写成  A·[vx, vy, Ω]ᵀ = r·ω，于是
        正运动学  v = r·A⁻¹·ω  := F·ω
        逆运动学  ω = F⁻¹·v
    三轮三约束恰定，矩阵恒可逆（只要轮轴不共点共向）。
    """
    data.qpos[:7] = [0, 0, 0.055, 1, 0, 0, 0]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    base_xy = data.qpos[:2].copy()

    rows, r = [], None
    for n in WHEEL_NAMES:
        j = model.joint(n + "_joint")
        bid = int(np.asarray(j.bodyid).item())
        xmat = np.array(data.body(bid).xmat).reshape(3, 3)
        a3 = xmat @ np.asarray(j.axis)
        a = a3[:2] / np.linalg.norm(a3[:2])          # 轮轴水平方向
        p = np.array(data.body(bid).xpos)[:2] - base_xy
        rows.append([a[1], -a[0], -float(np.dot(a, p))])
        if r is None:
            for gi in range(model.ngeom):
                g = model.geom(gi)
                if "collision" in g.name and n.split("_")[1] in g.name:
                    r = float(np.asarray(g.size)[0])  # 碰撞胶囊半径
    A = np.array(rows)
    F = r * np.linalg.inv(A)
    return F, np.linalg.inv(F), r


def wrap_angle(a):
    """角度归一化到 (-pi, pi]。"""
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- 场景构建
# 货架布局：左右两排、上下各一对（模拟仓库货架区），中央留出纵向通道。
# 货架占地：x∈[±0.32, ±0.68], y∈[±0.42, ±0.58]（中心±0.5，半尺寸0.18×0.08）
SHELVES = [(-0.5, 0.5), (0.5, 0.5), (-0.5, -0.5), (0.5, -0.5)]
SHELF_HALF = (0.18, 0.08, 0.18)     # 货架半尺寸 (x, y, z)


def build_scene(path_pts=None, start_pose=None):
    """构建模拟仓库场景。

    path_pts: 可选，(N,2) 轨迹点，用于在地面铺设"面包屑"可视化
    start_pose: 可选，(x, y, yaw) 起点标记
    """
    shelves = ""
    for i, (sx, sy) in enumerate(SHELVES):
        shelves += (f'\n    <body name="shelf_{i}" pos="{sx} {sy} {SHELF_HALF[2]}">\n'
                    f'      <geom type="box" size="{SHELF_HALF[0]} {SHELF_HALF[1]} {SHELF_HALF[2]}"'
                    f' rgba="0.55 0.42 0.25 0.9" mass="8"/>\n'
                    f'      <geom type="box" size="{SHELF_HALF[0]*0.9} {SHELF_HALF[1]*0.9} 0.008"'
                    f' pos="0 0 {SHELF_HALF[2]*0.45}" rgba="0.75 0.62 0.4 1" mass="1"/>\n'
                    f'    </body>')

    crumbs = ""
    if path_pts is not None:
        crumbs = '\n    <body name="path_marks">'
        step = max(1, len(path_pts) // 260)          # 面包屑数量上限
        for k in range(0, len(path_pts), step):
            px, py = path_pts[k]
            crumbs += (f'\n      <geom type="cylinder" size="0.012 0.002" '
                       f'pos="{px:.3f} {py:.3f} 0.002" rgba="0.15 0.45 0.85 0.55" '
                       f'contype="0" conaffinity="0"/>')
        crumbs += '\n    </body>'

    start_mark = ""
    if start_pose is not None:
        sx, sy = start_pose[0], start_pose[1]
        start_mark = (f'\n    <geom type="cylinder" size="0.06 0.003" '
                      f'pos="{sx:.3f} {sy:.3f} 0.003" rgba="0.1 0.8 0.3 0.7" '
                      f'contype="0" conaffinity="0"/>')

    xml = f'''<mujoco model="lekiwi_warehouse">
  <include file="{BASE_DIR}/lekiwi_base.xml"/>

  <statistic center="0 0 0.2" extent="1.3"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global azimuth="0" elevation="-90" offwidth="960" offheight="760"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.4 0.6 0.8" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge"
             rgb1="0.72 0.74 0.76" rgb2="0.58 0.62 0.66" markrgb="0.9 0.9 0.9"
             width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="10 10" reflectance="0.05"/>
  </asset>

  <worldbody>
    <light pos="0 0 2.2" dir="0 0 -1" directional="true"/>
    <geom name="floor" pos="0 0 0" size="0 0 0.05" type="plane" material="groundplane"/>
    <camera name="top" pos="0 0 2.35" euler="0 0 0" fovy="62"/>{shelves}{crumbs}{start_mark}
  </worldbody>
</mujoco>'''
    scene_path = os.path.join(BASE_DIR, "scene_warehouse.xml")
    with open(scene_path, "w") as f:
        f.write(xml)
    return mujoco.MjModel.from_xml_path(scene_path)


def get_pose(data):
    """读取底盘位姿 [x, y, yaw]（freejoint 四元数 -> 航向角）。"""
    q = data.qpos[:7]
    qw, qx, qy, qz = q[3], q[4], q[5], q[6]
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return np.array([q[0], q[1], yaw])


def get_body_velocity(data):
    """车体系速度 [vx, vy, omega]（freejoint 广义速度）。"""
    v = data.qvel[:6]
    return np.array([v[0], v[1], v[5]])


# ---------------------------------------------------------------- 轨迹库
def _line(p0, p1, ds=0.01):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(2, int(np.linalg.norm(p1 - p0) / ds))
    return [p0 + (p1 - p0) * t / n for t in range(n + 1)]


def _arc(center, radius, a0, a1, ds=0.01):
    n = max(2, int(abs(a1 - a0) * radius / ds))
    c = np.asarray(center, float)
    return [c + radius * np.array([np.cos(a), np.sin(a)])
            for a in np.linspace(a0, a1, n + 1)]


class Path:
    """由稠密点列表示的参考路径（含弧长参数化与切向）。

    闭环路径把点列"双倍展开"（重复一圈），使跨首尾衔接的邻域搜索
    也能用普通的一维窗口完成；对外接口统一返回 [0, length) 内的弧长。
    """

    def __init__(self, pts, closed=False):
        pts = np.asarray(pts, float)
        # 去除相邻重复点（直线段与圆弧段衔接处端点重合，会产生零长度段，
        # 使曲率计算发散——曾导致 3×10⁹ 的伪曲率与失控自旋）
        keep = [0]
        for i in range(1, len(pts)):
            if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1e-6:
                keep.append(i)
        pts = pts[keep]
        if closed:
            pts = np.vstack([pts, pts[:1]])          # 首尾相接
        self.closed = closed
        self.pts = pts
        d = np.diff(pts, axis=0)
        seg = np.linalg.norm(d, axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        self.length = float(s[-1])                   # 单圈长度
        if closed:
            self.pts = np.vstack([pts, pts])         # 双倍展开
            self.s = np.concatenate([s, s[1:] + self.length])
        else:
            self.s = s
        tang = d / np.maximum(seg[:, None], 1e-9)
        tangent = np.vstack([tang, tang[-1:]])
        curvature = np.zeros(len(pts))
        for i in range(1, len(pts) - 1):
            da = wrap_angle(np.arctan2(*tang[i][::-1]) - np.arctan2(*tang[i - 1][::-1]))
            curvature[i] = da / max(seg[i - 1], 1e-9)
        if closed:
            self.tangent = np.vstack([tangent, tangent])
            self.curvature = np.concatenate([curvature, curvature])
        else:
            self.tangent = tangent
            self.curvature = curvature

    def _mod(self, s):
        return s % self.length if self.closed else float(np.clip(s, 0, self.length))

    def at(self, s):
        """弧长 s 处的插值位置。"""
        s = self._mod(s)
        i = np.clip(np.searchsorted(self.s, s) - 1, 0, len(self.pts) - 2)
        t = (s - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-9)
        return self.pts[i] + t * (self.pts[i + 1] - self.pts[i])

    def tangent_at(self, s):
        s = self._mod(s)
        i = np.clip(np.searchsorted(self.s, s) - 1, 0, len(self.tangent) - 1)
        return self.tangent[i]

    def curvature_at(self, s):
        s = self._mod(s)
        i = np.clip(np.searchsorted(self.s, s) - 1, 0, len(self.curvature) - 1)
        return self.curvature[i]

    def nearest_s(self, p, s_hint=0.0, window=0.6):
        """在 s_hint 附近窗口内搜索离 p 最近的弧长（单调前进假设）。

        闭环路径搜索范围可越过 length（双倍点列），结果取模返回。
        """
        lo = s_hint - 0.05
        hi = s_hint + window
        if not self.closed:
            lo, hi = max(0.0, lo), min(self.length, hi)
        i0 = max(0, int(np.searchsorted(self.s, lo)))
        i1 = min(len(self.pts), int(np.searchsorted(self.s, hi)) + 1)
        if i1 <= i0:
            return self._mod(s_hint)
        d = np.linalg.norm(self.pts[i0:i1] - p, axis=1)
        return self._mod(self.s[i0 + int(np.argmin(d))])


def make_ring():
    """仓库环形巡逻路线：绕货架区外围的圆角矩形（逆时针）。

    通道参数经碰撞校核：直线段与货架间距 ≥ 0.14 m，圆角段与货架角
    间距 ≥ 0.15 m，均大于底盘外接圆半径（≈0.13 m）。
    """
    x, y, r = 1.0, 0.85, 0.35
    pts = []
    pts += _line([x, -y + r], [x, y - r])                       # 右通道上行
    pts += _arc([x - r, y - r], r, 0, np.pi / 2)                # 右上圆角
    pts += _line([x - r, y], [-x + r, y])                       # 上通道左行
    pts += _arc([-x + r, y - r], r, np.pi / 2, np.pi)           # 左上圆角
    pts += _line([-x, y - r], [-x, -y + r])                     # 左通道下行
    pts += _arc([-x + r, -y + r], r, np.pi, 3 * np.pi / 2)      # 左下圆角
    pts += _line([-x + r, -y], [x - r, -y])                     # 下通道右行
    pts += _arc([x - r, -y + r], r, 3 * np.pi / 2, 2 * np.pi)   # 右下圆角
    return Path(pts, closed=True)


def make_eight():
    """∞ 字形路线（伯努利双纽线），穿行于货架区之间的空地。"""
    A = 0.80
    ts = np.linspace(0, 2 * np.pi, 420)
    den = 1 + np.sin(ts) ** 2
    pts = np.stack([A * np.cos(ts) / den, A * np.sin(ts) * np.cos(ts) / den], axis=1)
    return Path(pts, closed=True)


def make_pick_route():
    """模拟拣选路线（开放路径）：左通道上行 → 顶部横移 → 中央通道下行
    → 底部横移 → 右通道上行。中央通道穿行于两排货架之间。"""
    ax, ay, r = 0.95, 0.85, 0.25
    pts = []
    pts += _line([-ax, -ay], [-ax, ay - r])                     # 左通道上行
    pts += _arc([-ax + r, ay - r], r, np.pi, np.pi / 2)         # 左上圆角
    pts += _line([-ax + r, ay], [-r, ay])                       # 顶部横移（至中央）
    pts += _arc([-r, ay - r], r, np.pi / 2, 0)                  # 转入中央通道
    pts += _line([0, ay - r], [0, -ay + r])                     # 中央通道下行
    pts += _arc([r, -ay + r], r, np.pi, 3 * np.pi / 2)          # 转出中央通道
    pts += _line([r, -ay], [ax - r, -ay])                       # 底部横移（至右）
    pts += _arc([ax - r, -ay + r], r, -np.pi / 2, 0)            # 右下圆角
    pts += _line([ax, -ay + r], [ax, ay])                       # 右通道上行
    return Path(pts, closed=False)


PATHS = {
    "ring":  ("仓库环形巡逻", make_ring),
    "eight": ("∞字穿梭", make_eight),
    "pick":  ("模拟拣选路线", make_pick_route),
}
