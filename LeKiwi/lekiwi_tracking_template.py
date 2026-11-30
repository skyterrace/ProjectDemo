#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
《机器人控制技术》课程项目二 — 学生模板（轨迹跟踪控制器）

LeKiwi 全向移动机器人：仓库环境轨迹跟踪

本文件已提供（无需修改）：
  1. 场景构建、三轮全向底盘运动学自动推导（见 lekiwi_lib.py）
  2. 仿真主循环：控制 -> 逆运动学 -> 轮速指令 -> mj_step
  3. 评价指标（横向误差/航向误差/碰撞/用时）、误差数据保存
  4. 俯视 GIF 录制与 MuJoCo 实时查看器

你需要完成（仅此一处）：
  - tracking_control() 中 TODO 1 / TODO 2 标出的控制算法
  - 输入/输出约定见该函数 docstring，请勿修改函数签名

运行：
  python lekiwi_tracking_template.py --path ring --viewer          # 实时查看（需 WSLg/桌面）
  MUJOCO_GL=egl python lekiwi_tracking_template.py --path ring     # 无窗口，录制 GIF
  python lekiwi_tracking_template.py --path ring --no-render       # 快速调试
  可选轨迹：ring（仓库环形）/ eight（∞字）/ pick（模拟拣选路线）

提示：
  - 未实现 tracking_control() 时程序会给出提示并退出，不会空跑；
  - 建议先用 --path eight --no-render 验证算法不发散，再跑仓库场景；
  - 三种路径至少各完成 1 圈/1 次且零碰撞，并保存过程录像。
"""
import argparse
import os
import sys
import threading
import time

import mujoco
import numpy as np

from lekiwi_lib import (PATHS, WHEEL_MAX, WHEEL_NAMES, build_scene,
                        derive_kinematics, get_body_velocity, get_pose,
                        wrap_angle)

# ---------------- 控制参数（可自行修改或增加） ----------------
LOOKAHEAD = 0.22        # 前视距离 Ld (m)
V_REF = 0.18            # 参考线速度 (m/s)


def nearest_on_path(path, p, s_hint, window=0.8):
    """返回 (最近弧长, 最近点, 位置偏差向量)。路径查询工具，可直接使用。"""
    s = path.nearest_s(p, s_hint, window)
    q = path.at(s)
    return s, q, p - q


def tracking_control(path, pose, s_hint, v_ref=V_REF):
    """轨迹跟踪控制器 —— 由你实现。

    ============================ 输入 ============================
    path : lekiwi_lib.Path
        参考路径。可用接口：
          path.length                 路径总弧长（m）
          path.closed                 是否闭环（True/False）
          path.at(s)                  弧长 s 处的位置 (2,)，世界系
          path.tangent_at(s)          弧长 s 处的单位切向 (2,)，世界系
          path.curvature_at(s)        弧长 s 处的曲率（1/m）
          path.nearest_s(p, s_hint, window)
                                      在 s_hint 附近搜索最近点弧长
    pose : np.ndarray, shape (3,)
        当前底盘位姿 [x, y, yaw]，单位 m, m, rad。
    s_hint : float
        上一控制周期的最近弧长（m），作为最近点搜索的提示。
    v_ref : float
        参考线速度（m/s），可由命令行 --speed 修改。

    ============================ 输出 ============================
    v_cmd : np.ndarray, shape (3,)
        期望车体速度 [vx, vy, omega]：
          vx    : 沿车头方向的速度（m/s，正为前进）
          vy    : 车体横向速度（m/s，正为向左）
          omega : 角速度（rad/s，正为逆时针）
        主循环会通过逆运动学把它映射为三个轮的角速度并限幅，
        你不需要自己做轮速解算。
    s_near : float
        本周期路径最近弧长（m），将作为下一周期的 s_hint。
        请保持其为路径查询得到的真实值，不要伪造/跳变。

    ============================ 要求 ============================
    1. 返回值必须是有限数值（不得出现 NaN/Inf）；
    2. 不要修改 path、pose 或任何全局状态；
    3. 控制算法可以完全不同于参考实例（纯跟踪、Stanley、PID、
       LQR、MPC 等均可），但必须是反馈控制，不能开环播放轮速序列。
    """
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    p = np.array([x, y])

    # ---------------- 路径查询（已提供，可直接使用） ----------------
    s_near, q_near, e_vec = nearest_on_path(path, p, s_hint)

    # 前视参考点：沿路径向前推进 LOOKAHEAD（闭环取模，开环截断）
    s_ref = (s_near + LOOKAHEAD) % path.length if path.closed \
        else min(s_near + LOOKAHEAD, path.length)
    p_ref = path.at(s_ref)                        # 前视点位置（世界系）
    tan = path.tangent_at(s_ref)                  # 前视点切向（世界系，单位向量）
    theta_t = float(np.arctan2(tan[1], tan[0]))   # 前视点切向角（rad）
    kappa = float(path.curvature_at(s_ref))       # 前视点曲率（1/m）

    # ==================================================================
    # TODO 1：把切向与位置偏差变换到车体系
    #
    # 提示：车体系旋转矩阵（yaw 为机器人航向）
    #   c, s_ = np.cos(yaw), np.sin(yaw)
    #   R = np.array([[c, -s_], [s_, c]])
    # 则：
    #   tan_b = R.T @ tan                 # 切向在车体系下的分量
    #   e_b   = R.T @ (q_near - p)        # 路径最近点相对机器人的偏差（车体系）
    #   e_lat = e_b[1]                    # 横向误差（垂直于车头方向）
    #
    # 也可以直接使用 e_vec（世界系位置偏差）自行变换。
    # ==================================================================
    # ↓↓↓ 在此处编写你的代码 ↓↓↓


    # ↑↑↑ TODO 1 结束 ↑↑↑

    # ==================================================================
    # TODO 2：设计控制律，计算 v_cmd = [vx, vy, omega]（车体系）
    #
    # 可用的中间量：tan_b、e_b、e_lat、theta_t、kappa、v_ref
    # 参考思路（三选一或自行设计）：
    #   a) 纯跟踪：沿切向按 v_ref 前进；用 vy 消除横向误差；
    #      omega 让航向对齐切向角，可加入曲率前馈 v_ref*kappa；
    #   b) Stanley：前轮/车头对准前视点 + 横向误差的非线性项；
    #   c) 现代控制：以 [e_lat, e_yaw] 为状态设计 LQR / MPC。
    #
    # 注意：
    #   - v_cmd 是车体系速度，不是世界系；
    #   - 若角速度指令过大，主循环会做轮速限幅，可能导致跟踪变差；
    #   - 建议先让 v_cmd 全零验证接口，再逐项加入控制量并观察效果。
    # ==================================================================
    # ↓↓↓ 在此处编写你的代码 ↓↓↓


    # ↑↑↑ TODO 2 结束 ↑↑↑

    # ---- 实现完成后，删除下面的 raise，改为返回你的控制量 ----
    raise NotImplementedError(
        "tracking_control() 尚未实现：请完成 TODO 1 / TODO 2，"
        "并将末尾的 raise 替换为 return v_cmd, s_near")


def _check_command(v_cmd, s_near):
    """控制器输出格式自检（主循环调用，学生无需修改）。"""
    v = np.asarray(v_cmd, dtype=float).reshape(-1)
    if v.shape != (3,):
        raise ValueError(
            f"tracking_control 必须返回形状 (3,) 的 v_cmd=[vx,vy,omega]，"
            f"当前形状为 {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError("tracking_control 返回了 NaN/Inf，请检查控制律与除零")
    return v, float(s_near)


def run_path(path_name, laps=1, v_ref=V_REF, dt_record=0.1,
             gif="lekiwi_tracking_template.gif", render=True, verbose=True,
             viewer=False):
    make = PATHS[path_name][1]
    path = make()

    model = build_scene(path_pts=path.pts)
    data = mujoco.MjData(model)
    F, F_inv, r_wheel = derive_kinematics(model, data)

    # ---- 起始位姿：路径起点、切向对齐 ----
    p0 = path.at(0.0)
    tan0 = path.tangent_at(0.0)
    yaw0 = np.arctan2(tan0[1], tan0[0])
    data.qpos[:7] = [p0[0], p0[1], 0.028, np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)

    # ---- 控制器接口自检：在创建渲染器/查看器之前先调用一次 ----
    _check_command(*tracking_control(path, get_pose(data), 0.0, v_ref))

    # 货架几何体集合（用于碰撞检测）
    shelf_geoms = {i for i in range(model.ngeom)
                   if "shelf" in model.body(int(np.asarray(model.geom(i).bodyid).item())).name}

    acts = [model.actuator(n).id for n in WHEEL_NAMES]
    dt = model.opt.timestep

    # ---- 交互查看器（WSLg / 桌面）：实时播放，按墙钟节拍刷新 ----
    mviewer = None
    mviewer_thread = None
    if viewer:
        if os.environ.get("MUJOCO_GL", "").lower() in ("egl", "osmesa"):
            print("提示: 查看器使用 GLFW 窗口，与 MUJOCO_GL=egl/osmesa 无关。")
            print("      若窗口打不开，请去掉 MUJOCO_GL 前缀后重试。")
        try:
            from mujoco.viewer import launch_passive
            threads_before = set(threading.enumerate())
            mviewer = launch_passive(model, data)
            mviewer_thread = next(
                iter(set(threading.enumerate()) - threads_before), None)
        except Exception as e:
            print(f"无法打开 MuJoCo 查看器: {e}")
            print("  请在 WSLg/桌面环境运行（DISPLAY 已设置），"
                  "且不要设置 MUJOCO_GL=osmesa。")
            raise
        render = False                 # 查看器模式不再做离屏渲染（GL 后端可能冲突）

    renderer = mujoco.Renderer(model, height=400, width=520) if render else None
    frames = []

    # ---- 记录缓冲区 ----
    t = 0.0
    s_hint = 0.0
    completed = 0.0                     # 已完成弧长（累计，含圈数）
    rec = {"t": [], "x": [], "y": [], "yaw": [], "e_lat": [], "e_yaw": [],
           "v": [], "s_ref": []}
    collisions = 0
    had_contact = False

    total_s = path.length * laps
    record_every = max(1, int(dt_record / dt))
    frame_every = max(1, int(0.2 / dt))

    if verbose:
        print("=" * 66)
        print(f"LeKiwi 仓库轨迹跟踪（学生模板）  |  路径: {PATHS[path_name][0]}  "
              f"|  圈数: {laps}  | v_ref={v_ref} m/s")
        print(f"  路径长度 {path.length:.2f} m  |  轮半径 {r_wheel:.3f} m  "
              f"|  Ld={LOOKAHEAD} m")
        print("=" * 66)

    i = 0
    wall0 = time.perf_counter()            # 实时播放的墙钟基准
    sync_every = max(1, int(0.02 / dt))    # 查看器刷新率 ≈50 Hz
    try:
        while (completed < total_s and t < 300.0
               and (mviewer is None or mviewer.is_running())):
            pose = get_pose(data)
            v_cmd, s_near = _check_command(
                *tracking_control(path, pose, s_hint, v_ref))

            # ---- 逆运动学：车体速度 -> 轮角速度 ----
            w = F_inv @ v_cmd
            w = np.clip(w, -WHEEL_MAX, WHEEL_MAX)
            data.ctrl[acts[0]], data.ctrl[acts[1]], data.ctrl[acts[2]] = w
            s_hint = s_near

            mujoco.mj_step(model, data)
            t += dt
            i += 1

            # 弧长进度（单调累加，跨圈处理）
            s_wrap = s_near
            progress = s_wrap - (completed % path.length)
            if progress < -path.length / 2:        # 跨过首尾衔接
                progress += path.length
            if progress > 0:
                completed += progress

            # 碰撞检测（机器人-货架；排除货架与地面的常态接触）
            for ci in range(data.ncon):
                g1, g2 = data.contact[ci].geom1, data.contact[ci].geom2
                shelf_hit = (g1 in shelf_geoms) != (g2 in shelf_geoms)
                floor_hit = model.geom(g1).name == "floor" or model.geom(g2).name == "floor"
                if shelf_hit and not floor_hit:
                    if not had_contact:
                        collisions += 1
                        had_contact = True
                    break
            else:
                had_contact = False

            # 记录
            if i % record_every == 0:
                p = pose[:2]
                s_n, q_n, e_vec = nearest_on_path(path, p, s_hint)
                v_now = np.linalg.norm(get_body_velocity(data)[:2])
                tan = path.tangent_at(s_n)
                e_yaw = wrap_angle(np.arctan2(tan[1], tan[0]) - pose[2])
                cross2 = tan[0] * (q_n - p)[1] - tan[1] * (q_n - p)[0]
                e_lat = float(np.sign(cross2) * np.linalg.norm(e_vec)) \
                    if np.linalg.norm(e_vec) > 1e-4 else 0.0
                rec["t"].append(t)
                rec["x"].append(p[0]); rec["y"].append(p[1])
                rec["yaw"].append(pose[2])
                rec["e_lat"].append(e_lat); rec["e_yaw"].append(e_yaw)
                rec["v"].append(v_now); rec["s_ref"].append(s_n)

            # GIF 帧
            if renderer is not None and i % frame_every == 0:
                renderer.update_scene(data, camera="top")
                frames.append(renderer.render().copy())

            # 实时节拍：每 ~20 ms 同步画面，并睡到与仿真时间对齐
            if mviewer is not None and i % sync_every == 0:
                mviewer.sync()
                lag = (wall0 + t) - time.perf_counter()
                if lag > 0:
                    time.sleep(lag)
                elif lag < -1.0:           # 卡顿超过 1 s 则重新对齐，避免"追帧"
                    wall0 = time.perf_counter() - t
    finally:
        # 无论正常结束还是控制器报错，都要正确关闭查看器
        if mviewer is not None:
            if not mviewer.is_running() and verbose:
                print("\n查看器窗口已关闭，提前结束仿真。")
            mviewer.close()
            # launch_passive 的渲染线程是 daemon 线程；若不等它退出就结束进程，
            # GLFW 的 atexit 清理会与渲染线程竞争，在 WSLg 上触发段错误。
            if mviewer_thread is not None:
                mviewer_thread.join(timeout=2.0)

    # ---- 汇总 ----
    e = np.array(rec["e_lat"])
    e_yaw = np.array(rec["e_yaw"])
    rmse = float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan")
    stats = {
        "path": PATHS[path_name][0],
        "length_m": path.length,
        "time_s": t,
        "completed_m": completed,
        "e_lat_max_mm": float(np.max(np.abs(e)) * 1000) if len(e) else float("nan"),
        "e_lat_mean_mm": float(np.mean(np.abs(e)) * 1000) if len(e) else float("nan"),
        "e_lat_rmse_mm": rmse * 1000,
        "e_yaw_max_deg": float(np.max(np.abs(e_yaw)) * 180 / np.pi) if len(e_yaw) else float("nan"),
        "collisions": collisions,
        "mean_speed": float(np.mean(rec["v"])) if rec["v"] else 0.0,
    }

    if verbose:
        print(f"\n跟踪完成: 用时 {t:.1f} s  累计行程 {completed:.2f}/{total_s:.2f} m")
        print(f"  横向误差: 最大 {stats['e_lat_max_mm']:.1f} mm | "
              f"均值 {stats['e_lat_mean_mm']:.1f} mm | RMSE {stats['e_lat_rmse_mm']:.1f} mm")
        print(f"  航向误差最大 {stats['e_yaw_max_deg']:.1f}°  "
              f"| 碰撞 {collisions} 次  | 平均速度 {stats['mean_speed']:.2f} m/s")

    if frames:
        try:
            import imageio
            imageio.mimsave(gif, frames, fps=8)
            if verbose:
                print(f"  过程记录: {os.path.abspath(gif)} ({len(frames)} 帧)")
        except ImportError:
            pass

    np.savez(gif.replace(".gif", "_data.npz"), **{k: np.array(v) for k, v in rec.items()})
    return stats, rec, frames


def main():
    ap = argparse.ArgumentParser(
        description="LeKiwi 仓库轨迹跟踪（学生模板：需实现 tracking_control）")
    ap.add_argument("--path", choices=list(PATHS.keys()), default="ring")
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--speed", type=float, default=V_REF)
    ap.add_argument("--gif", default="lekiwi_tracking_template.gif")
    ap.add_argument("--no-render", action="store_true",
                    help="关闭渲染，只跑控制逻辑（快速调试用）")
    ap.add_argument("--viewer", action="store_true",
                    help="打开 MuJoCo 交互查看器，按真实时间实时演示（需 WSLg/桌面）")
    args = ap.parse_args()

    try:
        run_path(args.path, laps=args.laps, v_ref=args.speed, gif=args.gif,
                 render=not args.no_render, viewer=args.viewer)
    except NotImplementedError as e:
        print(f"\n[模板未完成] {e}")
        print("  请编辑 lekiwi_tracking_template.py 中的 tracking_control()，"
              "完成 TODO 1 / TODO 2 后再运行。")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())