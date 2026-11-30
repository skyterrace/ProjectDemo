#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
《机器人控制技术》课程项目 — 参考实现
SO-ARM101 机械臂物品抓取实验（MuJoCo 仿真）

本文件只包含两个核心算法的参考实现，其余基础设施在 so101_grasp_lib.py：
  1. ik_solve()          带姿态约束的 DLS 逆解 + 12 段路径跟踪
  2. trajectory_sample() 余弦缓动轨迹

学生模板见 so101_grasp_template.py。建议先自己实现，再对照本文件。

运行：
  MUJOCO_GL=egl    python3 so101_grasp_demo.py          # NVIDIA 驱动
  MUJOCO_GL=osmesa python3 so101_grasp_demo.py          # 纯 CPU 软件渲染
  python3 so101_grasp_demo.py --viewer                  # WSLg/桌面 交互查看
  python3 so101_grasp_demo.py --selftest                # 只做逆解自检
  python3 so101_grasp_demo.py --no-render               # 快速调试
"""
import sys

import numpy as np

import so101_grasp_lib as lib


def ik_solve(kin, target, approach, ko=0.6,
             waypoints=12, steps=500, lam=0.02):
    """运动学规划：DLS + 路径跟踪（只在 kin 的草稿数据上求解）。

    目标：两爪指尖中点到达 target，接近轴（site x）对准 approach。
      位置误差  e_p = p_des − p_mid
      姿态误差  e_o = a_cur × a_des（轴对齐，占 2 自由度）
      Δq = Jᵀ(JJᵀ + λ²I)⁻¹·[e_p; ko·e_o]     （阻尼最小二乘）
    SO-101 手臂 5 关节 = 位置 3 + 接近轴方向 2，约束恰可求解。
    """
    target = np.asarray(target, dtype=float)
    approach = np.asarray(approach, dtype=float)
    lo, hi = lib.JOINT_LIMITS[:, 0], lib.JOINT_LIMITS[:, 1]

    q = kin.arm().copy()
    p0 = kin.tip_mid()

    # 沿直线分 12 段逐段收敛：每段距离短，上一段的解就是下一段的好初值
    for wi in range(1, waypoints + 1):
        wp = p0 + (target - p0) * wi / waypoints
        for _ in range(steps):
            kin.set_arm(q)
            mid = kin.tip_mid()
            e_p = wp - mid
            e_o = np.cross(kin.approach_axis(), approach)
            if np.linalg.norm(e_p) < 3e-4 and \
                    (ko == 0.0 or np.linalg.norm(e_o) < 1e-3):
                break
            J = np.vstack([kin.tip_jacobian(),
                           ko * kin.site_rot_jacobian()])
            e = np.concatenate([e_p, ko * e_o])
            dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
            q = np.clip(q + dq, lo, hi)

    kin.set_arm(q)
    err = float(np.linalg.norm(kin.tip_mid() - target))
    return q, err


def trajectory_sample(q0, q1, s):
    """余弦缓动轨迹：起止速度为零、加速度连续。

        q_d(s) = q_0 + (q_1 − q_0)·(1 − cos(πs))/2
    """
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    s = float(np.clip(s, 0.0, 1.0))
    a = 0.5 * (1.0 - np.cos(np.pi * s))
    return q0 + (q1 - q0) * a


def main(argv=None):
    return lib.main(ik_solve, trajectory_sample,
                    default_gif="grasp_demo.gif", argv=argv)


if __name__ == "__main__":
    sys.exit(main())