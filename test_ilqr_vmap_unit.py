#测试 ilqr是否用vmap并行求解，已成功
import jax, jax.numpy as jnp
from ddp_vmap_jax import ilqr_ddp_batched, ILQRConfig

# 线性系统：x_{k+1} = A x_k + B u_k
A = jnp.array([[1.0, 0.1],
               [0.0, 1.0]], dtype=jnp.float32)
B = jnp.array([[0.0],
               [0.1]], dtype=jnp.float32)

def dyn(x,u,p):
    return A @ x + B @ u

def stage_cost(x,u,p):
    Q = p["Q"]
    R = p["R"]
    e = x - p["x_ref"]
    return 0.5*(e @ (Q @ e) + u @ (R @ u))

def term_cost(x,p):
    Qf = p["Qf"]
    eT = x - p["x_ref_T"]
    return 0.5*(eT @ (Qf @ eT))

def main():
    B = 3         # 三个并行问题
    T = 20
    nx, nu = 2, 1

    x0_b = jnp.stack([
        jnp.array([1.0+i, 0.0], dtype=jnp.float32)  # 每个 batch 初始状态不同
        for i in range(B)
    ], axis=0)                                      # [B, nx]

    u_init_b = jnp.zeros((B, T, nu), dtype=jnp.float32)  # [B, T, nu]

    Q  = jnp.eye(nx, dtype=jnp.float32)
    Qf = jnp.eye(nx, dtype=jnp.float32)
    R  = jnp.eye(nu, dtype=jnp.float32) * 1e-2

    params_b = dict(
        Q = jnp.tile(Q[None,:,:],  (B,1,1)),   # [B, nx, nx]
        Qf= jnp.tile(Qf[None,:,:], (B,1,1)),   # [B, nx, nx]
        R = jnp.tile(R[None,:,:],  (B,1,1)),   # [B, nu, nu]
        x_ref   = jnp.zeros((B, nx), dtype=jnp.float32),
        x_ref_T = jnp.zeros((B, nx), dtype=jnp.float32),
    )

    cfg = ILQRConfig(max_iters=50, tol_g_norm=1e-5,
                     reg_init=1e-6, reg_mult_inc=2.0, reg_mult_dec=0.5)

    res = ilqr_ddp_batched(
        x0_b=x0_b, u_init_b=u_init_b, params_b=params_b,
        dynamics_fn=dyn, cost_fn=stage_cost, term_cost_fn=term_cost,
        cfg=cfg
    )

    xs, us = jax.device_get(res.xs), jax.device_get(res.us)  # [B,T+1,nx], [B,T,nu]
    print("Shapes:", xs.shape, us.shape)
    print("Batch 0 final x:", xs[0,-1])
    print("Batch 1 final x:", xs[1,-1])
    print("Batch 2 final x:", xs[2,-1])
    assert xs.shape == (B, T+1, nx) and us.shape == (B, T, nu)
    # 不同 batch 的终点不应完全相同，证明不是共享一份 params
    assert jnp.any(jnp.abs(xs[0,-1] - xs[1,-1]) > 1e-6)

if __name__ == "__main__":
    main()
