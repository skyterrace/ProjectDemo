#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
《机器人控制技术》课程项目二 — 参考实例（主程序）
LeKiwi 全向移动机器人：仓库环境轨迹跟踪（纯跟踪控制）

功能：
  1. 加载 LeKiwi 官方底盘模型（Ekumen-OS/lekiwi，MuJoCo Menagerie 之外
     的 LeRobot 生态模型）+ 自建模拟仓库场景（货架、通道、面包屑路径）
  2. 从模型几何自动推导三轮全向底盘运动学矩阵（正/逆运动学）
  3. 纯跟踪（Pure Pursuit）控制器：前馈沿切向速度 + 横向比例纠偏
     + 航向反馈（全向底盘可独立控制航向）
  4. 评价指标：横向误差（最大/均值/RMSE）、航向误差、碰撞次数、跟踪时长
  5. 保存俯视视角全过程 GIF 与误差数据

运行：
  python lekiwi_tracking_demo.py --path ring --viewer           # WSLg/桌面实时查看
  MUJOCO_GL=egl python lekiwi_tracking_demo.py --path ring      # 无窗口，录制 GIF
  MUJOCO_GL=osmesa python lekiwi_tracking_demo.py --path ring   # CPU 软渲染
  可选轨迹：ring（仓库环形）/ eight（∞字）/ pick（模拟拣选路线）
"""
import argparse
import os
import sys
import threading
import time

import mujoco
import numpy as np

from lekiwi_lib import (BASE_DIR, OMEGA_MAX, PATHS, V_MAX, WHEEL_MAX,
                        WHEEL_NAMES, build_scene, derive_kinematics,
                        get_body_velocity, get_pose, wrap_angle)

# ---------------- 纯跟踪控制参数 ----------------
LOOKAHEAD = 0.22        # 前视距离 Ld (m)
K_LAT = 3.5             # 横向纠偏增益 (1/s)
K_YAW = 6.0             # 航向对齐增益 (1/s)
V_REF = 0.18            # 参考线速度 (m/s)
OMEGA_SAT = 2.5         # 角速度指令饱和 (rad/s)，防止弯道航向指令爆量


def nearest_on_path(path, p, s_hint, window=0.8):
    """返回 (最近弧长, 最近点, 横向误差向量)。"""
    s = path.nearest_s(p, s_hint, window)
    q = path.at(s)
    return s, q, p - q


def pure_pursuit(path, pose, s_hint, v_ref=V_REF):
    """全向底盘纯跟踪控制律。

    输入：参考路径、当前位姿、上次弧长；输出：期望车体速度 [vx, vy, ω] 与更新后的弧长。

    控制律（车体系）：
      1) 前馈：沿参考点切向以 v_ref 行进，切向角速度 ω_ff = v_ref·κ(s)
      2) 横向纠偏：v_lat = −K_LAT·e_lat（e_lat 为车体系下当前位置到
         路径最近点的偏差，投影到垂直于切向的分量）
      3) 航向对齐：ω = ω_ff + K_YAW·wrap(θ_tangent − θ)
      前视距离 Ld 体现为弧长推进：参考点 = s + Ld，保证弯道提前量。
    """
    x, y, yaw = pose
    p = np.array([x, y])

    s_near, q_near, e_vec = nearest_on_path(path, p, s_hint)
    s_ref = (s_near + LOOKAHEAD) % path.length if path.closed \
        else min(s_near + LOOKAHEAD, path.length)
    p_ref = path.at(s_ref)
    tan = path.tangent_at(s_ref)
    theta_t = np.arctan2(tan[1], tan[0])
    kappa = path.curvature_at(s_ref)

    c, s_ = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s_], [s_, c]])
    tan_b = R.T @ tan                          # 切向（车体系）
    e_b = R.T @ (q_near - p)                   # 指向路径的误差（车体系）
    e_lat = e_b[1]                             # 垂直于前进方向的横向误差

    v_body = v_ref * tan_b
    v_body[1] += K_LAT * e_lat                 # 横向纠偏（指向路径一侧为正）
    omega = v_ref * kappa + K_YAW * wrap_angle(theta_t - yaw)
    omega = float(np.clip(omega, -OMEGA_SAT, OMEGA_SAT))

    v_cmd = np.array([v_body[0], v_body[1], omega])
    return v_cmd, s_near


def run_path(path_name, laps=1, v_ref=V_REF, dt_record=0.1, gif="tracking_demo.gif",
             render=True, verbose=True, viewer=False):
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
        print(f"LeKiwi 仓库轨迹跟踪  |  路径: {PATHS[path_name][0]}  "
              f"| 圈数: {laps}  | v_ref={v_ref} m/s")
        print(f"  路径长度 {path.length:.2f} m  |  轮半径 {r_wheel:.3f} m  "
              f"|  Ld={LOOKAHEAD} m")
        print("=" * 66)

    i = 0
    wall0 = time.perf_counter()            # 实时播放的墙钟基准
    sync_every = max(1, int(0.02 / dt))    # 查看器刷新率 ≈50 Hz
    while (completed < total_s and t < 300.0
           and (mviewer is None or mviewer.is_running())):
        pose = get_pose(data)
        v_cmd, s_near = pure_pursuit(path, pose, s_hint, v_ref)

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
    ap = argparse.ArgumentParser(description="LeKiwi 仓库轨迹跟踪（纯跟踪控制）")
    ap.add_argument("--path", choices=list(PATHS.keys()), default="ring")
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--speed", type=float, default=V_REF)
    ap.add_argument("--gif", default="tracking_demo.gif")
    ap.add_argument("--no-render", action="store_true",
                    help="关闭渲染，只跑控制逻辑（快速调试用）")
    ap.add_argument("--viewer", action="store_true",
                    help="打开 MuJoCo 交互查看器，按真实时间实时演示（需 WSLg/桌面）")
    args = ap.parse_args()
    run_path(args.path, laps=args.laps, v_ref=args.speed, gif=args.gif,
             render=not args.no_render, viewer=args.viewer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
