# """
# This file defines the class of neural network that parameterizes the hyperparameters
# ------------------------------------------------------------------------------------
# Wang, Bingheng, 1st version: 13, May., 2025 at Control and Simulation Lab, ECE Dept. NUS
# """

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.nn.utils import spectral_norm
# import numpy as np

# """
# [3] Bartlett, P.L., Foster, D.J. and Telgarsky, M.J., 2017.
#     Spectrally-normalized margin bounds for neural network.
#     Advances in neural information processing systems, 30.
# """

# class Net(nn.Module):
#     def __init__(self, D_in, D_h1, D_h2, D_out):
#         # D_in : dimension of input layer
#         # D_h  : dimension of hidden layer
#         # D_out: dimension of output layer
#         super(Net, self).__init__()
#         self.linear1 = spectral_norm(nn.Linear(D_in, D_h1)) # spectral normalization can stabilize DNN training and improve generalization to unseen data [3]
#         # self.linear1 = nn.Linear(D_in, D_h1)
#         self.linear2 = spectral_norm(nn.Linear(D_h1, D_h2))
#         self.linear3 = spectral_norm(nn.Linear(D_h2, D_out))
        

#     def forward(self, input):
#         # convert the state input to a tensor
#         S  = torch.tensor(input, dtype=torch.float) # column 2D tensor
#         z1 = self.linear1(S.t()) # linear function requires the input to be a row tensor
#         z2 = F.relu(z1) # hidden layer 1
#         z3 = self.linear2(z2)
#         z4 = F.relu(z3) # hidden layer 2
#         z5 = self.linear3(z4) 
#         z6 = torch.sigmoid(z5) # output layer (a row tensor)
#         return z6.t()
    
#     def myloss(self, para, dp):
#         # convert a np.array to a tensor, para is the network's output which is a column tensor (z6.t())
#         Dp = torch.tensor(dp, dtype=torch.float) # row 2D tensor, dp = dlids@Xi_pi or dp = dllds@Xl_pl, a row vector
#         loss_nn = torch.matmul(Dp, para) # a scalar
#         return loss_nn



# neural_network_jax.py
# Minimal MLP in JAX with optional Spectral Normalization to match the Torch version.
# Input:  D_in  → hidden D_h1 → hidden D_h2 → output D_out (sigmoid)
# Author: ported from Torch Net (Learning_to_Coordinate_1)

# neural_network_jax.py
import jax
import jax.numpy as jnp
from typing import Dict, Tuple, Any
import optax
from functools import partial
from jax import jit

PyTree = Dict[str, Dict[str, jnp.ndarray]]

# ---------- functional core (跟我之前给你的一致) ----------
def glorot_uniform(key, fan_in, fan_out):
    lim = jnp.sqrt(6.0 / (fan_in + fan_out))
    return jax.random.uniform(key, (fan_out, fan_in), minval=-lim, maxval=+lim)

def _zeros(fan_out): return jnp.zeros((fan_out,))

def _spectral_norm_svd(W: jnp.ndarray, eps: float = 1e-12) -> jnp.ndarray:
    sigma = jnp.linalg.svd(W, compute_uv=False).max()
    sigma = jnp.maximum(sigma, eps)
    return W / sigma

def init_params(key: jax.random.PRNGKey,
                D_in: int, D_h1: int, D_h2: int, D_out: int) -> PyTree:
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "linear1": {"W": glorot_uniform(k1, D_in,  D_h1), "b": _zeros(D_h1)},
        "linear2": {"W": glorot_uniform(k2, D_h1, D_h2),   "b": _zeros(D_h2)},
        "linear3": {"W": glorot_uniform(k3, D_h2, D_out),  "b": _zeros(D_out)},
    }

def _linear(W, b, x_):
    return x_ @ W.T + b  # (N,Din)@(Dout,Din)^T -> (N,Dout)

# @partial(jit,static_argnames=['use_spectral_norm'])
def forward_fn(params: PyTree, x: jnp.ndarray, use_spectral_norm: bool = True) -> jnp.ndarray:
    W1, b1 = params["linear1"]["W"], params["linear1"]["b"]
    W2, b2 = params["linear2"]["W"], params["linear2"]["b"]
    W3, b3 = params["linear3"]["W"], params["linear3"]["b"]
    if use_spectral_norm:
        W1 = _spectral_norm_svd(W1); W2 = _spectral_norm_svd(W2); W3 = _spectral_norm_svd(W3)
    x2d = x[None, :] if x.ndim == 1 else x
    z1 = _linear(W1, b1, x2d); h1 = jax.nn.relu(z1)
    z2 = _linear(W2, b2, h1);  h2 = jax.nn.relu(z2)
    z3 = _linear(W3, b3, h2)
    y  = jax.nn.sigmoid(z3)
    return jnp.where(x.ndim == 1, y[0], y)
    # return y[0] if x.ndim == 1 else y

def myloss_fn(params: PyTree, x: jnp.ndarray, dp: jnp.ndarray, use_spectral_norm: bool = True) -> jnp.ndarray:
    y = forward_fn(params, x, use_spectral_norm=use_spectral_norm)
    return jnp.vdot(dp.reshape(-1), y.reshape(-1))

# ---------- compatibility shim: class Net ----------
class Net:
    """
    兼容 Torch 的 Net 接口：
      nn = Net(D_in, D_h1, D_h2, D_out, use_spectral_norm=True, seed=0)
      y  = nn.forward(x)        # x: numpy 或 jax 数组，(Din,) 或 (N,Din)
      L  = nn.myloss(x, dp)     # dp: 与输出同形或可展平的权重
    内部是纯 JAX；没有 .parameters()/.to(device) 等 Torch 特性。
    """
    def __init__(self, D_in: int, D_h1: int, D_h2: int, D_out: int,
                 use_spectral_norm: bool = True, seed: int = 0):
        self.D_in, self.D_h1, self.D_h2, self.D_out = D_in, D_h1, D_h2, D_out
        self.use_spectral_norm = use_spectral_norm
        key = jax.random.PRNGKey(seed)
        self.params: PyTree = init_params(key, D_in, D_h1, D_h2, D_out)

        def __call__(self, x):
            return self.forward(x)
        
    # 允许 numpy/torch 张量输入；统一转 jnp
    @staticmethod
    def _to_jnp(arr: Any) -> jnp.ndarray:
        import numpy as _np
        if hasattr(arr, "detach"):  # torch.Tensor
            arr = arr.detach().cpu().numpy()
        return jnp.asarray(_np.asarray(arr))

    def forward(self, x) -> jnp.ndarray:
        
        x = jnp.asarray(x, dtype=jnp.float32)
        if x.ndim == 1:
            x = x[None, :]  # (D_in,) -> (1, D_in)
        if x.shape[-1] != self.D_in:
            raise ValueError(
                f"[Net.forward] expected last dim D_in={self.D_in}, got {x.shape[-1]}. "
                f"Please check how nn_input is constructed."
            )
        return forward_fn(self.params, x, use_spectral_norm=self.use_spectral_norm)

    def myloss(self, x, dp) -> jnp.ndarray:
        x  = self._to_jnp(x)
        dp = self._to_jnp(dp)
        return myloss_fn(self.params, x, dp, use_spectral_norm=self.use_spectral_norm)

    # 可选：提供一个简单的 in-place “训练步”（需要 optax）
    # def make_trainer(self, lr: float = 1e-3):
    #     import optax
    #     opt = optax.adam(lr)
    #     opt_state = opt.init(self.params)

    #     @jax.jit
    #     def step(params, opt_state, x, dp):
    #         loss, grads = jax.value_and_grad(myloss_fn)(params, x, dp, self.use_spectral_norm)
    #         updates, opt_state = opt.update(grads, opt_state, params)
    #         params = optax.apply_updates(params, updates)
    #         return params, opt_state, loss

    #     def update(x, dp):
    #         x  = self._to_jnp(x); dp = self._to_jnp(dp)
    #         self.params, opt_state, loss = step(self.params, opt_state, x, dp)
    #         return float(loss)

    #     return update
    #10-27改，加入新的Net里面的para接口
    def make_trainer(self,
                     lr: float = 1e-3,
                     weight_decay: float = 1e-4,
                     betas=(0.9, 0.999)):
        """
        返回一个函数 trainer(x, dp)：
        - 计算当前 loss（基于 myloss_fn）
        - 对 self.params 求梯度
        - 用 AdamW( lr, weight_decay, betas ) 更新 self.params
        - 返回 float(loss)

        这等价于原来的:
            optimizer = torch.optim.AdamW(..., lr=lr, weight_decay=..., betas=...)
            loss.backward()
            optimizer.step()
        """



        b1, b2 = betas

        # 组装 AdamW 变换
        opt = optax.adamw(learning_rate=lr,
                          b1=b1,
                          b2=b2,
                          weight_decay=weight_decay)

        # 优化状态保存在闭包里
        opt_state = opt.init(self.params)

        @partial(jax.jit, static_argnums=(4,))
        def step(params, opt_state, x, dp, use_sn: bool):
            # loss_fn: 计算标量损失
            def loss_fn(p):
                return myloss_fn(p, x, dp, use_spectral_norm=use_sn)

            loss_val, grads = jax.value_and_grad(loss_fn)(params)
            updates, opt_state_new = opt.update(grads, opt_state, params)
            params_new = optax.apply_updates(params, updates)
            return params_new, opt_state_new, loss_val

        def trainer(x, dp):
            # 转成 jnp（支持 numpy / torch.Tensor）
            x_j  = self._to_jnp(x)
            dp_j = self._to_jnp(dp)
            nonlocal opt_state
            # 一步 AdamW
            new_params, new_state, loss_val = step(
                self.params, opt_state, x_j, dp_j, self.use_spectral_norm
            )
            # 写回
            self.params = new_params
            opt_state   = new_state
            return float(loss_val)

        return trainer
