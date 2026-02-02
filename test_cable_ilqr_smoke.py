# test_cable_ilqr_smoke.py
import os
import sys
import numpy as np
import jax
import jax.numpy as jnp

# # 保证能找到本目录模块（按需调整）
# THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# if THIS_DIR not in sys.path:
#     sys.path.append(THIS_DIR)

from ddp_vmap_jax import ilqr_ddp_batched, ILQRConfig

# 关键：从 Kinodynamic… 导入包含你 JAX 函数的类
# 如果你的类名不是 MPC_Planner，请改成实际名字；或用 `import Kinodynamic_... as kin; kin.MPC_Planner`
from Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd import MPC_Planner

def main():
    # --- 1) 构造一个最小规划器实例（数值任意即可用于冒烟） ---
    # sysm_para 的排列顺序与你原工程一致：[ml, rl, Jl_diag(3), rg(3), nq, cl0, rq, ro, mi]
    sysm_para = np.array([
        1.0,        # ml
        0.20,       # rl
        0.08, 0.08, 0.10,  # Jl 对角
        0.0, 0.0, 0.0,     # rg
        2,          # nq (两架用于批量=2的冒烟)
        1.0,        # cl0
        0.10,       # rq
        0.20,       # ro
        0.60        # mi
    ], dtype=np.float32)

    dt = 0.02
    N  = 20
    planner = MPC_Planner(sysm_para, dt_ctrl=dt, horizon=N)

    # --- 2) batched 输入（B=2），维度与你的 JAX 动力学/代价一致：x[13], u[6] ---
    B, nx, nu = 2, 13, 6
    # 初始状态：位置/速度/角速为0，四元数设为单位 (q0=1)
    x0_b = jnp.zeros((B, nx), dtype=jnp.float32).at[:, 6].set(1.0)
    # 控制初值：全0
    u_init_b = jnp.zeros((B, N, nu), dtype=jnp.float32)

    # 代价权重（最小可用版）
    Q  = jnp.diag(jnp.ones((nx,), dtype=jnp.float32))
    Qf = jnp.diag(jnp.ones((nx,), dtype=jnp.float32))
    R  = jnp.diag(1e-2 * jnp.ones((nu,), dtype=jnp.float32))

    # --- 3) batched 参数 PyTree（显式提供以避免依赖 self 上的形状差异） ---
    params_b = dict(
        dt   = jnp.ones((B,), dtype=jnp.float32) * dt,
        ml   = jnp.ones((B,), dtype=jnp.float32) * 1.0,
        rg   = jnp.zeros((B, 3), dtype=jnp.float32),                 # (B,3)
        Jl   = jnp.tile(jnp.eye(3, dtype=jnp.float32)[None, :, :], (B,1,1)),
        g    = jnp.ones((B,), dtype=jnp.float32) * 9.81,
        Q    = jnp.tile(Q[None, :, :],  (B,1,1)),
        R    = jnp.tile(R[None, :, :],  (B,1,1)),
        Qf   = jnp.tile(Qf[None, :, :], (B,1,1)),
        x_ref   = jnp.zeros((B, nx), dtype=jnp.float32).at[:, 6].set(1.0),
        x_ref_T = jnp.zeros((B, nx), dtype=jnp.float32).at[:, 6].set(1.0),
        # 如需验证 ADMM 软约束项，可按需再加 p1/sc_x/sc_u...
    )

    cfg = ILQRConfig(
        max_iters   = 10,
        tol_g_norm  = 1e-4,
        reg_init    = 1e-6,
        reg_mult_inc= 2.0,
        reg_mult_dec= 0.5,
    )

    # --- 4) 调用你在 Kinodynamic… 中的 JAX 三个方法 ---
    res = ilqr_ddp_batched(
        x0_b        = x0_b,
        u_init_b    = u_init_b,
        params_b    = params_b,
        dynamics_fn = lambda x,u,p: planner.jax_cable_dynamics_single(x, u, p),
        cost_fn     = lambda x,u,p: planner.jax_cable_stage_cost(x, u, p),
        term_cost_fn= lambda x,p:   planner.jax_cable_terminal_cost(x, p),
        cfg      = cfg,
    )

    xs, us = jax.device_get(res.xs), jax.device_get(res.us)
    print("Shapes:", xs.shape, us.shape)
    print("Batch 0 final pos:", xs[0, -1, 0:3])
    print("Batch 1 final pos:", xs[1, -1, 0:3])

    # 在脚本末尾加

    us = np.asarray(us)
    print("mean |u| per batch:", np.linalg.norm(us, axis=2).mean(axis=1))


if __name__ == "__main__":
    main()
