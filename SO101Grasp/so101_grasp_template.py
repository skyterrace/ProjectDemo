#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
《机器人控制技术》课程项目 — SO-ARM101 抓取控制（模板文件）

本文件已提供（无需修改）：
  1. 场景构建、模型加载、运动学查询（见 so101_grasp_lib.py）
  2. 动力学执行框架：位置伺服 + mj_step + 平滑轨迹采样
  3. 8 阶段抓取状态机、过程监控、成功判定、GIF 录制
  4. 逆解自检（--selftest）与命令行参数

你需要完成（仅此两处，请勿修改函数签名）：
  - ik_solve()         带姿态约束的 DLS 逆解 + 路径跟踪
  - trajectory_sample() 归一化时间的平滑轨迹插值

运行：
  # 先做逆解自检（只算运动学，秒级完成）
  python3 so101_grasp_template.py --selftest

  # 快速跑完整流程（不渲染，便于反复调试）
  python3 so101_grasp_template.py --no-render

  # 录制 GIF（无 NVIDIA 显卡时用 OSMesa）
  MUJOCO_GL=osmesa python3 so101_grasp_template.py

  # 实时查看（需 WSLg/桌面）
  python3 so101_grasp_template.py --viewer

说明：
  - 未实现时会抛出 NotImplementedError，主程序会给出提示并退出；
  - 参考资料：《机械臂物品抓取实验-项目要求与模板说明.md》
             《关键步骤实现方法详解-模板版.md》第 2、3 节；
  - 逆解必须对任意可达目标通用，禁止硬编码关节角或物块位置；
  - 规划与执行分离：逆解只在 kin 的草稿数据上迭代，不要修改真实仿真。

可用的运动学接口（ik_solve 的 kin 参数）：
    kin.arm()                 -> (5,) 当前手臂关节角
    kin.set_arm(q)            -> 把 q 写入草稿并执行 mj_forward
    kin.tip_mid()             -> (3,) 两爪指尖中点（世界系）
    kin.tip_jacobian()        -> (3,5) 中点位置雅可比（相对 5 个手臂关节）
    kin.site_rot_jacobian()   -> (3,5) site 角速度雅可比（相对 5 个手臂关节）
    kin.approach_axis()       -> (3,) 夹爪接近轴（site 的 x 轴，世界系）
    kin.site_rotation()       -> (3,3) site 姿态矩阵（列为 site 的 x/y/z 轴）
"""
import sys

import numpy as np

import so101_grasp_lib as lib


# ======================================================================
# TODO 1：带姿态约束的数值逆解
# ======================================================================
def ik_solve(kin, target, approach, ko=0.6,
             waypoints=12, steps=500, lam=0.02):
    """把夹爪两爪尖中点移动到 target，并使接近轴对准 approach。

    ============================ 输入 ============================
    kin : so101_grasp_lib.Kinematics
        运动学查询对象（内部是独立草稿数据，不会污染真实仿真）。
        可用方法见文件头注释。

    target : np.ndarray, shape (3,)
        期望的"两爪指尖中点"世界坐标（米）。

    approach : np.ndarray, shape (3,)
        期望接近轴（世界系单位向量），例如竖直向下 (0,0,-1)。

    ko : float
        姿态误差权重。位置误差有 3 个约束，接近轴方向有 2 个约束，
        手臂恰好 5 个关节，不要额外约束绕接近轴的旋转。

    waypoints : int
        路径跟踪分段数：把当前爪心到 target 的直线均分为若干段，
        逐段求解，避免远距离目标陷入局部极小或撞关节限位。

    steps : int
        每段最大迭代次数。

    lam : float
        阻尼最小二乘（DLS）的阻尼系数 λ。

    ============================ 输出 ============================
    q_target : np.ndarray, shape (5,)
        目标手臂关节角，必须位于 so101_grasp_lib.JOINT_LIMITS 内。
    err : float
        你自测的最终位置残差（米），仅用于你自己调试；主程序会用
        独立正运动学重新测量，不信任该返回值。

    ============================ 要求 ============================
    1. 位置误差      e_p = target - kin.tip_mid()
    2. 姿态误差      e_o = kin.approach_axis() × approach
    3. 组合雅可比    J = [Jp; ko·Jo]，误差 e = [e_p; ko·e_o]
    4. DLS 更新      Δq = Jᵀ(JJᵀ + λ²I)⁻¹ e
    5. 更新后裁剪到关节限位；每段迭代前调用 kin.set_arm(q) 刷新状态
    6. 返回值必须为有限数值；不得修改 kin 之外的任何状态

    收敛容差建议：‖e_p‖ < 0.3 mm 且 ‖e_o‖ < 1e-3。
    推导与物理解释见《关键步骤实现方法详解-模板版.md》第 2 章。
    """
    # ↓↓↓ 在此处编写你的代码 ↓↓↓


    # ↑↑↑ TODO 1 结束 ↑↑↑
    raise NotImplementedError(
        "ik_solve() 尚未实现：请完成 TODO 1 后删除本 raise，"
        "返回 (q_target, err)")


# ======================================================================
# TODO 2：平滑轨迹插值
# ======================================================================
def trajectory_sample(q0, q1, s):
    """归一化时间 s∈[0,1] 的关节轨迹插值。

    ============================ 输入 ============================
    q0 : np.ndarray, shape (5,)
        阶段起始关节角。
    q1 : np.ndarray, shape (5,)
        阶段目标关节角（由 ik_solve 给出）。
    s : float
        归一化时间，主循环传入 0, 1/n, 2/n, ...（n 为阶段总步数）。

    ============================ 输出 ============================
    q : np.ndarray, shape (5,)
        该时刻的位置伺服目标角（弧度）。

    ============================ 要求 ============================
    1. s=0 必须精确返回 q0，s=1 必须精确返回 q1；
    2. 起止速度为零、全程连续（避免伺服瞬间输出大力矩甩飞物块）；
    3. 所有分量必须是有限数值，且不得超出关节限位；
    4. 实现方式不限：余弦缓动、梯形速度、最小 jerk 均可。

    参考：余弦缓动 q(s) = q0 + (q1-q0)·(1-cos(πs))/2，
    详见《关键步骤实现方法详解-模板版.md》3.3 节。
    """
    # ↓↓↓ 在此处编写你的代码 ↓↓↓


    # ↑↑↑ TODO 2 结束 ↑↑↑
    raise NotImplementedError(
        "trajectory_sample() 尚未实现：请完成 TODO 2 后删除本 raise，"
        "返回形状 (5,) 的关节角")


# ======================================================================
# 主程序（无需修改）
# ======================================================================
def main(argv=None):
    return lib.main(ik_solve, trajectory_sample,
                    default_gif="grasp_template.gif", argv=argv)


if __name__ == "__main__":
    sys.exit(main())