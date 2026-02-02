"""
Main function of the load planner (Tension Dynamic Allocation)
------------------------------------------------------
1st version, Dr. Wang Bingheng, 07-Mar-2024
"""

from casadi import *
import numpy as np
from numpy import linalg as LA
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import Dynamics_load_cable_autotuning_2nd
import Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd
import math
import time as TM
from scipy.spatial.transform import Rotation as Rot
import os
import Neural_network
import pickle  



#10.12 第一版GPT第一步
import jax
import jax.numpy as jnp
import jaxopt
import optax
from functools import partial
jax.config.update("jax_enable_x64", False)
from ddp_vmap_jax import ilqr_ddp_batched, ILQRConfig
# from jaxopt import AugmentedLagrangian
# 你在上一步创建的 JAX 适配器（把你的 UAV/子系统动力学与代价写成纯 JAX 函数）

#用来导入Net的屎山代码
import sys
from pathlib import Path
PROJECT_ROOT = Path("/home/flora/code/Learning_to_Coordinate_1-main").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from Neural_network import Net


def to_f32_jnp(x):
    """把 numpy/列表/torch.Tensor 统一成 jax.numpy float64，避免 dtype 混乱,函数名懒得改了"""
    import numpy as _np
    if hasattr(x, "detach"):   # torch tensor
        x = x.detach().cpu().numpy()
    return jnp.array(x, dtype=jnp.float32)
    

def check_shape(name, arr, shape_prefix):
    """简单形状检查：arr 前缀形状应为 shape_prefix。"""
    s = arr.shape
    if s[:len(shape_prefix)] != tuple(shape_prefix):
        raise ValueError(f"{name} shape {s} does not start with {shape_prefix}")
#10.12 GPT第一步改动


print("=============================================")
print("Main code for training or evaluating Automultilift")
print("Please choose mode")
mode = input("enter 't' or 'e' without the quotation mark:")
if mode =='t':
    print("Please choose weight_mode")
    weight_mode = input("enter 'n' or 'f' without the quotation mark:")
print("=============================================")
# try to reduce randomness
# torch.manual_seed(42)
# random.seed(42)
# torch.set_num_threads(1)
# torch.set_num_interop_threads(1)
# np.random.seed(42)
"""--------------------------------------Load Environment---------------------------------------"""
sysm_para = np.array([3, 0.25, 0.25,0.25,0.25, 0,0.001,0, 6, 1.25, 0.125, 0.5, 1]) 
# the larger the rg, the larger the deviation of the 5th quadrotor away from the center will be
# the last one is the quadrotor mass
# for a load with a biased CoM, different quadrotors need different weights
dt        = 0.04 # step size 0.1s
ml        = sysm_para[0]
rl        = sysm_para[1]
rg        = np.reshape(np.array([[sysm_para[5],sysm_para[6],sysm_para[7]]]).T,(3,1))
rq        = sysm_para[10]
ro        = sysm_para[11]
nq        = int(sysm_para[8])
cl0       = sysm_para[9] # cable length
sysm      = Dynamics_load_cable_autotuning_2nd.multilift_model(sysm_para,dt)
sysm.model()
nxl       = sysm.nxl # dimension of the load's state
nul       = sysm.nul # dimension of the load's control
nxi       = sysm.nxi # dimension of the cable's state
nui       = sysm.nui # dimension of the cable's control
##10.12 chatGPT第二步
nx = 4    # 例如：平面双积分器 [px, py, vx, vy]；若你适配器定义不同，请同步修改
nu = 2    # 例如：加速度控制 [ax, ay]
T  = 50   # iLQR 控制步数（可以与 horizon 不同，不影响原 ADMM 流程）

"""--------------------------------------Define Planner---------------------------------------"""
horizon   = 100
pob1, pob2 = np.array([[1.5,1.3]]).T, np.array([[0.4,2.9]]).T  # planar positions of the two obstacle in the world frame
MPC_load  = Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd.MPC_Planner(sysm_para,dt,horizon)
MPC_load.SetStateVariables(sysm.xl,sysm.xi)
MPC_load.SetCtrlVariables(sysm.ul,sysm.ui)
MPC_load.SetDyns(sysm.model_l,sysm.model_i)
MPC_load.SetWeightPara()
MPC_load.SetPayloadCostDyn()
MPC_load.SetCableCostDyn()
MPC_load.SetConstriants(pob1,pob2)
MPC_load.SetADMMSubP2_SoftCost_k()
MPC_load.SetADMMSubP2_SoftCost_N()
# MPC_load.ADMM_SubP2_Init()
# MPC_load.ADMM_SubP2_N_Init()
MPC_load.Load_derivatives_DDP_ADMM()
MPC_load.Cable_derivatives_DDP_ADMM()
MPC_load.system_derivatives_SubP2_ADMM_k()
MPC_load.system_derivatives_SubP2_ADMM_N()
MPC_load.system_derivatives_SubP3_ADMM()

npl       = MPC_load.npl
npi       = MPC_load.npi
npauto    = MPC_load.n_Pauto

D_inl, D_h1l, D_h2l, D_outl = 2, 16, 32, MPC_load.npl 
def convert_nn_l(nn_l_outcolumn):
    # convert a column tensor to a row np.array
    nn_l_row = np.zeros((1,D_outl))
    for i in range(D_outl):
        nn_l_row[0,i] = nn_l_outcolumn[i,0]
    return nn_l_row

D_ini, D_h1i, D_h2i, D_outi = 2, 10, 20, MPC_load.npi
# def convert_nn_i(nn_i_outcolumn):
#     # convert a column tensor to a row np.array
#     nn_i_row = np.zeros((1,D_outi))
#     for i in range(D_outi):
#         nn_i_row[0,i] = nn_i_outcolumn[i,0]
#     return nn_i_row
def convert_nn_l(y):
    y = np.asarray(y)
    if y.ndim == 1:            # (D_out,)
        return y[None, :]      # (1, D_out)
    elif y.ndim == 2 and y.shape[0] == 1:
        return y               # already (1, D_out)
    else:
        raise ValueError(f"nn_l output unexpected shape {y.shape}")

def convert_nn_i(y):
    y = np.asarray(y)
    if y.ndim == 1:
        return y[None, :]
    elif y.ndim == 2 and y.shape[0] == 1:
        return y
    else:
        raise ValueError(f"nn_i output unexpected shape {y.shape}")


num_task  = 10
rg_task   = np.load('trained_data_meta/rg_task.npy')

# parameters of ADAM
lr0       = 0.25 # 1.8 works for sigmoid
lr_nn     = 0.001 # even reducing the learning rate to 0.1 cannot stabilize the training process with the pair (0.01, 0.02)
coefficient = 1e2 # reduced for the multi-agent system, unit: cm * note that if 1e3 is used, some initial model will lead to very biased weights which are diffcult to train
epsilon   = 1e-8
m0        = np.zeros(MPC_load.n_Pauto)
v0        = np.zeros(MPC_load.n_Pauto)
beta1     = 0.95 # should be small
beta2     = 0.999 # should be large! a very large beta2 like 0.9999 can smooth the loss trajectory to some degree but is not effective in improving the quality of the optimal trajectory!!!

"""--------------------------------------Define Gradient Solver--------------------------------------"""
Grad_Solver   = Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd.Gradient_Solver(sysm_para, horizon, MPC_load.xl, MPC_load.ul, MPC_load.scxl, MPC_load.scul, MPC_load.xi, MPC_load.ui, MPC_load.scxi, MPC_load.scui, MPC_load.P_auto, MPC_load.para_l, MPC_load.para_i)


"""--------------------------------------Define Load Reference---------------------------------------"""
Coeffx        = np.zeros((2,8))
Coeffy        = np.zeros((2,8))
Coeffz        = np.zeros((2,8))
for k in range(2):
    Coeffx[k,:] = np.load('Reference_traj_4/coeffx'+str(k+1)+'.npy')
    Coeffy[k,:] = np.load('Reference_traj_4/coeffy'+str(k+1)+'.npy')
    Coeffz[k,:] = np.load('Reference_traj_4/coeffz'+str(k+1)+'.npy')
Ref_xl = np.zeros(nxl*(horizon+1))
Ref_ul = np.zeros(nul*horizon)
Ref_pl = np.zeros((3,horizon+1))
Time   = []
time   = 0
# DI     = np.load('Planning_plots/cable_direction.npy')
# TI     = np.load('Planning_plots/tension_magnitude.npy')
ref_xc = [np.zeros((horizon+1)*nxi) for _ in range(nq)]
for k in range(horizon):
    Time  += [time]
    ref_xl, ref_ul, ref_p, ref_xq, ref_uq = sysm.minisnap_load_circle(Coeffx,Coeffy,Coeffz,time)
    Ref_xl[k*nxl:(k+1)*nxl] = ref_xl
    Ref_ul[k*nul:(k+1)*nul] = ref_ul
    Ref_pl[:,k:k+1] = ref_p
    time += dt
    # for i in range(nq):
    #     ref_di_k = np.reshape(DI[i][:,k],(3,1))
    #     ref_wi = np.zeros((3,1))
    #     ref_ti_k = np.reshape(TI[i,k],(1,1))
    #     ref_xi_k = np.reshape(np.vstack((ref_di_k,ref_wi,ref_ti_k)),nxi)
    #     ref_xc[i][k*nxi:(k+1)*nxi] = ref_xi_k

# Time  += [time]
ref_xl, ref_ul, ref_p, ref_xq, ref_uq = sysm.minisnap_load_circle(Coeffx,Coeffy,Coeffz,time)
for i in range(nq):
    ref_xc[i][horizon*nxi:(horizon+1)*nxi]=ref_xq[i*nxi:(i+1)*nxi]
Ref_xl[horizon*nxl:(horizon+1)*nxl] = ref_xl
Ref_pl[:,horizon:horizon+1] = ref_p

############10.12 chatGPT第三步###################

# 选择 batch 大小（演示：一次并行 B 个实例）
# 你可以用 num_task 进行“不同任务参数”的并行，也可以用 nq 做“多机独立子问题”的并行
B = min(8,  max(1,  getattr(globals(), "num_task", 8)))  # 小示例：取 8

# 1) 初始状态批量化：用载荷的平面位置 + 0 速度，演示构造 [px,py,vx,vy]
#    你可以改为“每架 UAV 的初值”，或你的子系统初值
x0_list = []
for i in range(B):
    px0 = float(np.random.uniform(-0.5, 0.5))
    py0 = float(np.random.uniform(-0.5, 0.5))
    vx0, vy0 = 0.0, 0.0
    x0_list.append([px0, py0, vx0, vy0])
x0_b = to_f32_jnp(np.asarray(x0_list))            # [B, nx]
check_shape("x0_b", x0_b, [B, nx])

# 2) 初始控制序列：全 0 或者你已有的 warm start
u_init_b = jnp.zeros((B, T, nu), dtype=jnp.float32)  # [B, T, nu]

# 3) 目标状态批量化：用 Ref_pl（payload 参考）平面位置 + 0 速度，演示构造 target
#    你也可以改为“每架 UAV 的参考/目标”
x_ref_list = []
for i in range(B):
    # 取参考末端的平面点（Ref_pl 是 3×(horizon+1)）
    px_ref = float(Ref_pl[0, -1])
    py_ref = float(Ref_pl[1, -1])
    vx_ref, vy_ref = 0.0, 0.0
    x_ref_list.append([px_ref, py_ref, vx_ref, vy_ref])
x_ref_b = to_f32_jnp(np.asarray(x_ref_list))      # [B, nx]
check_shape("x_ref_b", x_ref_b, [B, nx])

# 4) 代价权重（可一机一权重，也可广播）
Q_single  = jnp.diag(jnp.array([1.0, 1.0, 0.1, 0.1], dtype=jnp.float32))
R_single  = 0.01 * jnp.eye(nu, dtype=jnp.float32)
Qf_single = 10.0 * jnp.eye(nx, dtype=jnp.float32)

Q_b  = jnp.tile(Q_single[None, ...],  (B, 1, 1))  # [B, nx, nx]
R_b  = jnp.tile(R_single[None, ...],  (B, 1, 1))  # [B, nu, nu]
Qf_b = jnp.tile(Qf_single[None, ...], (B, 1, 1))  # [B, nx, nx]
dt_b = jnp.full((B,), float(dt), dtype=jnp.float32)  # 复用你系统的步长 dt

# 5) PyTree 参数（JAX 会自动按 batch 叶子分配给各实例）
params_b = {
    "x_ref": x_ref_b,  # [B, nx]
    "Q": Q_b,          # [B, nx, nx]
    "R": R_b,          # [B, nu, nu]
    "Qf": Qf_b,        # [B, nx, nx]
    "dt": dt_b         # [B,]
}
#########10.12 chatGPT第三步###########

# initial palyload's state (randomly initialized, so the training results can be different even with the same network model!)
x0         = np.random.normal(0,0.01)
y0         = np.random.normal(0,0.01)
z0         = np.random.normal(0.5,0.01) 
pl         = np.array([[x0,y0,z0]]).T 
vl         = np.reshape(np.random.normal(0,0.01,3),(3,1)) # initial velocity of CO in {Bl}
Eulerl     = np.clip(np.reshape(np.random.normal(0,0.01,3),(3,1)),-1/57.3,1/57.3)
Rl0        = sysm.dir_cosine(Eulerl)
r          = Rot.from_matrix(Rl0)  
# quaternion in the format of x, y, z, w 
# (https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.as_quat.html)
ql0        = r.as_quat() 
ql         = np.array([[ql0[3], ql0[0], ql0[1], ql0[2]]]).T
wl         = np.reshape(np.random.normal(0,0.01,3),(3,1))
xl_init    = np.reshape(np.vstack((pl,vl,ql,wl)),nxl)
np.save('trained_data_multiagent_meta/xl_init',xl_init)
# xl_init = np.load('trained_data_multiagent_meta/xl_init.npy')



# initial cables' states
alpha  = 2*np.pi/nq
beta   = np.random.normal(1/2*np.pi,0.01) # need to be collision-free
d_quad = (rl+cl0*math.cos(beta))*alpha
while d_quad<(2*rq+0.125):
    beta  -= 0.01
    d_quad = (rl+cl0*math.cos(beta))*alpha

# xq_init = np.zeros(nq*nxi) # in the world frame
# for j in range(nq):
#     di_init   = np.array([[math.cos(beta)*math.cos(j*alpha),math.cos(beta)*math.sin(j*alpha),math.sin(beta)]]).T # reference direction vector
#     wi_init   = np.zeros((3,1))
#     ti_init   = np.array([[TI[j,0]]])
#     xi_init   = np.reshape(np.vstack((di_init,wi_init,ti_init)),nxi)
#     xq_init[j*nxi:(j+1)*nxi] = xi_init


# MPC parameters
# MPC weights (learnable parameters, now manually tuned)
tunable_para0 = np.random.normal(0,0.2,npauto) # initialization

# #10.12 chatGPT第四步 ======
# RUN_JAX_DDP_DEMO = False  # 想要演示就 True，不想跑就 False

# if RUN_JAX_DDP_DEMO:
#     cfg = ILQRConfig(
#         max_iters=40,
#         tol_g_norm=1e-5,
#         reg_init=1e-6,
#         line_search_alphas=(1.0, 0.5, 0.25, 0.1, 0.05)
#     )

#     print("[JAX-DDP] running batched iLQR with B =", B, " T =", T)
#     res = ilqr_ddp_batched(
#         x0_b, u_init_b, params_b,
#         dynamics_fn, stage_cost_fn, terminal_cost_fn,
#         cfg
#     )

#     # 结果（不回写任何原 ADMM 变量；你也可以在此把 us/xs 作为 warm-start 导出）
#     xs_b = res.xs  # [B, T+1, nx]
#     us_b = res.us  # [B, T,   nu]
#     print("[JAX-DDP] iters:",      np.array(res.iters))
#     print("[JAX-DDP] converged:",  np.array(res.converged))
#     print("[JAX-DDP] last pos:",   np.array(xs_b[:, -1, :2]))
# ####chatGPT第四步####

# 确保在文件头部导入了 optax
import optax 

# 定义端到端 Loss 函数 (放在 train 外面或者内部都可以)
# 为了 JIT 编译，建议放在 train 外面，作为独立函数
@partial(jax.jit, static_argnames=['mpc_planner_static', 'sysm_para_tuple'])
def end_to_end_loss(params_l, params_i, 
                    nn_input, 
                    mpc_planner_static, 
                    Ref_xl, Ref_ul, ref_xc_flat, ref_uc_flat, 
                    xl_init, xq_init, 
                    pl_min, pi_min, 
                    sysm_para_tuple): # sysm_para 需要转 tuple 才能 hash
    
    # 1. 神经网络前向 (得到权重)
    # nn_input shape (2,) -> (1, 2)
    nn_input_2d = nn_input[None, :] 
    
    # forward_fn 来自 Neural_network.py
    nn_l_out = Neural_network.forward_fn(params_l, nn_input_2d, use_spectral_norm=True)
    nn_i_out = Neural_network.forward_fn(params_i, nn_input_2d, use_spectral_norm=True)
    
    # 映射到物理权重 (参考 Grad_Solver 逻辑)
    # 这里需要您确认物理含义，假设输出直接经过 Sigmoid 映射
    p_min, p_max = 0.01, 1000.0
    
    def map_weight(nn_out, lower_bound):
        # 模拟 Set_Parameters 逻辑: lower + (upper - lower) * sigmoid(x)
        # 注意: nn_out 可能已经是 sigmoid 过的 (取决于 Net 定义)，如果是，则直接用
        # 假设 forward_fn 输出已经是 Sigmoid 结果 (0~1)
        # 如果 forward_fn 最后一层是 Sigmoid:
        return lower_bound + (p_max - lower_bound) * nn_out
        # 如果 forward_fn 最后一层是 Linear:
        # return lower_bound + (p_max - lower_bound) * jax.nn.sigmoid(nn_out)

    P_weight1 = map_weight(nn_l_out.flatten(), pl_min)
    P_weight2 = map_weight(nn_i_out.flatten(), pi_min)

    # 2. 运行 MPC (JAX)
    # ref_xc 是扁平数组, ref_uc 也是扁平数组
    opt_sol, _, _, _, _, _ = mpc_planner_static.ADMM_forward_MPC(
        Ref_xl, Ref_ul, 
        [ref_xc_flat], # 注意 ADMM 接口可能需要 list? 稍后确认接口
        # 修正: 原接口 ref_xc 是 list of arrays. 
        # 为了 JIT，我们需要重构 ADMM 接口让它接受 array。
        # 暂时假设我们修改了 ADMM 接口，或者在这里做适配。
        # 鉴于改动量，我们这里先假定 ref_xc 是标准 array
        ref_uc_flat, 
        xl_init, xq_init, 
        P_weight1, P_weight2
    )
    
    # 3. 计算 Loss
    xl_traj = opt_sol['xl_traj']
    
    # Reshape Ref
    N = xl_traj.shape[0] - 1
    # 假设 Ref_xl 是 (N+1)*13
    Ref_xl_mat = Ref_xl.reshape(N+1, -1)
    
    # Tracking Error
    diff = xl_traj - Ref_xl_mat
    loss = jnp.mean(diff**2)
    
    return loss

# ----------------------------------------------------------------------

# ==============================================================================
# [修正版] 纯 JAX 实现的 ADMM 前向传播逻辑
# ==============================================================================
def pure_jax_admm_loop(planner, Ref_xl, Ref_ul, ref_xc_flat, ref_uc_flat, 
                       xl_init, xq_init, P_weight1, P_weight2, 
                       rg_current):
    """
    完全使用 jax.numpy 重写的 ADMM 前向过程，确保梯度可以传导。
    """
    N = planner.N
    nxl, nul = planner.nxl, planner.nul
    nxi, nui = planner.nxi, planner.nui
    nq = int(planner.nq)
    
    # --- 1. 初始化变量 (JAX Array) ---
    scxl_traj = jnp.zeros((N+1, nxl))
    scul_traj = jnp.zeros((N, nul))
    scxL_traj = jnp.zeros((N+1, nxl))
    scuL_traj = jnp.zeros((N, nul))
    
    # Cable 变量堆叠处理 (nq, N+1, nxi)
    scxc_stack = jnp.zeros((nq, N+1, nxi))
    scuc_stack = jnp.zeros((nq, N, nui))
    scxC_stack = jnp.zeros((nq, N+1, nxi))
    scuC_stack = jnp.zeros((nq, N, nui))

    # --- 2. 预处理参考轨迹 ---
    ref_xc_stack = ref_xc_flat.reshape(nq, N+1, nxi)
    ref_uc_stack = ref_uc_flat.reshape(nq, N, nui)

    # --- 3. ADMM 循环 ---
    max_iter = 2
    
    for _ in range(max_iter):
        # ================= [Subproblem 1: Load] =================
        params_l = {
            'dt': jnp.array([planner.dt]),
            'ml': jnp.array([planner.ml]),
            'Jl': jnp.array(planner.Jlcom)[None, ...],
            'rg': rg_current.reshape(1, 3), 
            'g':  jnp.array([9.81]),
            'Q':  jnp.diag(P_weight1[0:nxl])[None, ...],
            'Qf': jnp.diag(P_weight1[nxl:2*nxl])[None, ...],
            'R':  jnp.diag(P_weight1[2*nxl:2*nxl+nul])[None, ...],
            'x_ref':   Ref_xl.reshape(N+1, nxl)[0:1], 
            'x_ref_T': Ref_xl.reshape(N+1, nxl)[-1:][0:1],
            'u_ref':   Ref_ul.reshape(N, nul)[0:1],
            'p1':    P_weight1[-1:], 
            'sc_x':  scxl_traj.reshape(1, N+1, nxl),
            'sc_xL': scxL_traj.reshape(1, N+1, nxl),
            'sc_u':  scul_traj.reshape(1, N, nul),
            'sc_uL': scuL_traj.reshape(1, N, nul),
        }
        
        x0_l = xl_init[None, :]
        u_init_l = scul_traj[None, :, :]
        
        res_l = planner._load_solver_jit(x0_l, u_init_l, params_l)
        xl_new = res_l.xs[0] 
        ul_new = res_l.us[0] 

        # ================= [Subproblem 1: Cable] =================
        params_c = {
            'dt': jnp.full((nq,), planner.dt),
            'Q':  jnp.tile(jnp.diag(P_weight2[0:nxi])[None, ...], (nq, 1, 1)),
            'Qf': jnp.tile(jnp.diag(P_weight2[nxi:2*nxi])[None, ...], (nq, 1, 1)),
            'R':  jnp.tile(jnp.diag(P_weight2[2*nxi:2*nxi+nui])[None, ...], (nq, 1, 1)),
            'x_ref':   ref_xc_stack[:, 0, :],   
            'x_ref_T': ref_xc_stack[:, -1, :],  
            'u_ref':   ref_uc_stack[:, 0, :],   
            'p1':    jnp.full((nq,), P_weight2[-1]),
            'sc_x':  scxc_stack, 
            'sc_xL': scxC_stack,
            'sc_u':  scuc_stack,
            'sc_uL': scuC_stack
        }
        
        x0_c = xq_init.reshape(nq, nxi)
        u_init_c = scuc_stack 
        
        res_c = planner._cable_solver_jit(x0_c, u_init_c, params_c)
        xc_new = res_c.xs 
        uc_new = res_c.us 

        # ================= [Subproblem 2: Consensus] =================
        # 展平数据以适配 ADMM_SubP2 接口 (将 nq 维合并到 batch 或 flatten)
        xc_flat_T = xc_new.transpose(1, 0, 2).reshape(N+1, nq*nxi)
        uc_flat_T = uc_new.transpose(1, 0, 2).reshape(N, nq*nui)
        scxC_flat_T = scxC_stack.transpose(1, 0, 2).reshape(N+1, nq*nxi)
        scuC_flat_T = scuC_stack.transpose(1, 0, 2).reshape(N, nq*nui)
        ref_xc_flat_T = ref_xc_stack.transpose(1, 0, 2).reshape(N+1, nq*nxi)
        ref_uc_flat_T = ref_uc_stack.transpose(1, 0, 2).reshape(N, nq*nui)

        para2_dict = {
            'xl': xl_new, 'ul': ul_new, 'scxL': scxL_traj, 'scuL': scuL_traj,
            'xc': xc_flat_T, 'uc': uc_flat_T, 'scxC': scxC_flat_T, 'scuC': scuC_flat_T,
            'ref_xc': ref_xc_flat_T, 'ref_uc': ref_uc_flat_T,
            'p': P_weight1[-1], 'pi': P_weight2[-1]
        }
        
        # 调用子问题2求解器
        opt_sol2 = planner._subp2_jit(para2_dict)
        
        # [核心修复点] 使用 jnp.stack 替代 reshape
        # ------------------------------------------------------------------
        # 1. Load (已经是 Array)
        scxl_traj = opt_sol2['scxl_opt']
        scul_traj = opt_sol2['scul_opt'][:N, :]
        
        # 2. Cable (opt_sol2['scxc_opt'] 是 list，包含 nq 个 (N+1, nxi) 的数组)
        # 使用 jnp.stack 将其堆叠为 (nq, N+1, nxi)
        scxc_stack = jnp.stack(opt_sol2['scxc_opt'])
        
        # 3. Cable Control (同样是 list，先堆叠再切片)
        # 堆叠后形状: (nq, N+1, nui) -> 切片为 (nq, N, nui)
        scuc_stack_full = jnp.stack(opt_sol2['scuc_opt'])
        scuc_stack = scuc_stack_full[:, :N, :]
        # ------------------------------------------------------------------

        # ================= [Subproblem 3: Dual Update] =================
        p_val = P_weight1[-1]
        pi_val = P_weight2[-1]
        
        scxL_traj = scxL_traj + p_val * (xl_new - scxl_traj)
        scuL_traj = scuL_traj + p_val * (ul_new - scul_traj)
        
        scxC_stack = scxC_stack + pi_val * (xc_new - scxc_stack)
        scuC_stack = scuC_stack + pi_val * (uc_new - scuc_stack)

    # 返回最终轨迹用于 Loss 计算
    return xl_new

# ==============================================================================
# [新增] 端到端 Loss 函数
# ==============================================================================
def end_to_end_loss(params_l, params_i, 
                    nn_input, 
                    mpc_planner, 
                    Ref_xl, Ref_ul, ref_xc_flat, ref_uc_flat, 
                    xl_init, xq_init, 
                    pl_min, pi_min, 
                    rg_current): # 传入当前任务的 rg
    
    # 1. 神经网络前向
    nn_input_2d = nn_input[None, :] 
    nn_l_out = Neural_network.forward_fn(params_l, nn_input_2d, use_spectral_norm=True)
    nn_i_out = Neural_network.forward_fn(params_i, nn_input_2d, use_spectral_norm=True)
    
    # 映射权重 (Sigmoid -> [min, max])
    p_max = 1000.0
    def map_weight(nn_out, lower_bound):
        return lower_bound + (p_max - lower_bound) * nn_out # 假设 forward_fn 已包含 sigmoid

    P_weight1 = map_weight(nn_l_out.flatten(), pl_min)
    P_weight2 = map_weight(nn_i_out.flatten(), pi_min)

    # 2. 运行纯 JAX ADMM 循环
    xl_traj_opt = pure_jax_admm_loop(
        mpc_planner, Ref_xl, Ref_ul, ref_xc_flat, ref_uc_flat, 
        xl_init, xq_init, P_weight1, P_weight2, rg_current
    )
    
    # 3. 计算 Loss (Tracking Error)
    # Ref_xl: (N+1, 13) or flat
    target = Ref_xl.reshape(xl_traj_opt.shape)
    loss = jnp.mean((xl_traj_opt - target)**2)
    
    return loss

# ==============================================================================
# [替换] 全新 JAX End-to-End Train 函数
# ==============================================================================
def train(m0, v0, lr0, lr_nn, tunable_para0):
    # 1. 路径与初始化
    if not os.path.exists("trained_data_multiagent_meta"):
        os.makedirs("trained_data_multiagent_meta")
        
    print(">>> Initializing JAX Planner & Environment...")
    
    # 初始化 Planner (只需初始化一次，后续在循环中复用编译好的 JAX 函数)
    MPC_load_task = Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd.MPC_Planner(sysm_para, dt, horizon)
    
    # 必要的预计算 (维度初始化)
    # 虽然 JAX Loop 不依赖这些 Set 函数，但为了保持类内部变量的一致性，建议运行
    tmp_model = Dynamics_load_cable_autotuning_2nd.multilift_model(sysm_para, dt)
    tmp_model.model()
    MPC_load_task.SetStateVariables(tmp_model.xl, tmp_model.xi)
    MPC_load_task.SetCtrlVariables(tmp_model.ul, tmp_model.ui)
    MPC_load_task.SetConstriants(pob1, pob2)
    
    print(">>> Initializing Networks & Optimizer...")
    # 初始化神经网络
    nn_l = Neural_network.Net(D_inl, D_h1l, D_h2l, D_outl, seed=0)
    nn_i = Neural_network.Net(D_ini, D_h1i, D_h2i, D_outi, seed=0)
    
    # 初始化优化器 (Optax AdamW)
    schedule = optax.exponential_decay(init_value=lr_nn, transition_steps=50, decay_rate=0.99)
    optimizer = optax.adamw(learning_rate=schedule, weight_decay=1e-4)
    
    opt_state_l = optimizer.init(nn_l.params)
    opt_state_i = optimizer.init(nn_i.params)
    params_l = nn_l.params
    params_i = nn_i.params

    # 训练超参数
    pl_min = 0.5 
    pi_min = 0.5
    loss_train_log = []
    
    # ==========================================================================
    # 定义单步训练函数 (JIT Compiled)
    # 注意：MPC_load_task 作为 static 参数传入，或者依赖闭包
    # 为了安全起见，我们将其作为参数传入 end_to_end_loss，并依靠 partial 或 static_argnames
    # ==========================================================================
    @jax.jit
    def train_step(p_l, p_i, opt_s_l, opt_s_i, 
                   nn_inp, 
                   r_xl, r_ul, r_xc_flat, r_uc_flat, 
                   x0_l, x0_c, 
                   pl_m, pi_m, rg_curr):
        
        # 1. 计算 Loss 和 梯度 (自动微分)
        # jax.value_and_grad 会自动对 argnums 指定的参数求导 (这里是 p_l, p_i)
        loss_val, grads = jax.value_and_grad(end_to_end_loss, argnums=(0, 1))(
            p_l, p_i, nn_inp, 
            MPC_load_task, # 这里的 planner 实例通常被视为 Static，因为它没有注册为 Pytree
            r_xl, r_ul, r_xc_flat, r_uc_flat, 
            x0_l, x0_c, 
            pl_m, pi_m, rg_curr
        )
        
        grads_l, grads_i = grads
        
        # 2. 更新参数 (Optax)
        updates_l, new_opt_s_l = optimizer.update(grads_l, opt_s_l, p_l)
        new_p_l = optax.apply_updates(p_l, updates_l)
        
        updates_i, new_opt_s_i = optimizer.update(grads_i, opt_s_i, p_i)
        new_p_i = optax.apply_updates(p_i, updates_i)
        
        return new_p_l, new_p_i, new_opt_s_l, new_opt_s_i, loss_val

    # ==========================================================================
    # 训练主循环
    # ==========================================================================
    print(">>> Start Training Loop...")
    start_time = TM.time()
    
    for epoch in range(1, 101): # 1 to 100 epochs
        epoch_start = TM.time()
        epoch_loss = 0.0
        
        for t_idx in range(num_task):
            # --- 1. 数据准备 (Minisnap 生成参考轨迹) ---
            # 更新当前任务的参数 (重心 rg)
            sysm_para_task = sysm_para.copy()
            sysm_para_task[5:7] = rg_task[t_idx]
            
            # 生成参考轨迹容器
            Ref_xl = np.zeros(nxl*(horizon+1))
            Ref_ul = np.zeros(nul*horizon)
            Ref_uq_list = [np.zeros(nui*horizon) for _ in range(nq)]
            ref_xc = [np.zeros((horizon+1)*nxi) for _ in range(nq)]
            
            # 加载预计算的方向和张力数据
            DI = np.load('Planning_plots_meta/cable_direction_'+str(t_idx)+'.npy')
            TI = np.load('Planning_plots_meta/tension_magnitude_'+str(t_idx)+'.npy')
            
            sysm_task = Dynamics_load_cable_autotuning_2nd.multilift_model(sysm_para_task, dt)
            sysm_task.model()
            
            time_t = 0
            # 循环填充前 horizon 步
            for k in range(horizon):
                r_xl, r_ul, _, _, r_uq = sysm_task.minisnap_load_circle(Coeffx,Coeffy,Coeffz,time_t)
                Ref_xl[k*nxl:(k+1)*nxl] = r_xl
                Ref_ul[k*nul:(k+1)*nul] = r_ul
                
                # 填充 Cable Control Ref
                for i in range(nq):
                    Ref_uq_list[i][k*nui:(k+1)*nui] = r_uq[i*nui:(i+1)*nui]
                    
                    # 填充 Cable State Ref (基于几何关系构造)
                    ref_di = DI[i][:,k].reshape(3,1)
                    ref_ti = TI[i,k].reshape(1,1)
                    # 拼凑: [di (3), wi (3), ti (1), dti (1)] -> 8维
                    ref_xi = np.vstack((ref_di, np.zeros((3,1)), ref_ti, np.zeros((1,1)))).flatten()
                    ref_xc[i][k*nxi:(k+1)*nxi] = ref_xi
                    
                time_t += dt
            
            # ================= [关键修复] Terminal Step =================
            # 之前这里混用了 r_uq 和 r_xq，导致 shape mismatch
            r_xl, _, _, r_xq, r_uq = sysm_task.minisnap_load_circle(Coeffx,Coeffy,Coeffz,time_t)
            
            Ref_xl[horizon*nxl:] = r_xl
            for i in range(nq):
                # 正确使用 r_xq (State) 而不是 r_uq (Control)
                # r_xq 是所有 cable 状态的拼接，需要切片
                ref_xc[i][horizon*nxi:] = r_xq[i*nxi : (i+1)*nxi]
            # ==========================================================

            # --- 2. 提取初始状态 (从参考轨迹的第一帧获取，保证物理一致性) ---
            xl_init = Ref_xl[0:nxl].copy()
            # 兜底：如果全是0，给予一个合法的初始高度和四元数
            if np.all(xl_init == 0): 
                xl_init[2], xl_init[6] = 0.5, 1.0
            
            xq_init = np.zeros(nq * nxi)
            for i in range(nq):
                xq_init[i*nxi : (i+1)*nxi] = ref_xc[i][0:nxi]

            # --- 3. 转换为 JAX 数组 (Formatting) ---
            # NN Input
            j_inp = jnp.array(coefficient * rg_task[t_idx], dtype=jnp.float32)
            
            # Trajectories
            j_Ref_xl = jnp.array(Ref_xl, dtype=jnp.float32)
            j_Ref_ul = jnp.array(Ref_ul, dtype=jnp.float32)
            
            # Flatten Lists -> JAX Array
            j_ref_xc_flat = jnp.concatenate([jnp.array(x, dtype=jnp.float32) for x in ref_xc])
            j_ref_uc_flat = jnp.concatenate([jnp.array(u, dtype=jnp.float32) for u in Ref_uq_list])
            
            # Initial States
            j_xl_init = jnp.array(xl_init, dtype=jnp.float32)
            j_xq_init = jnp.array(xq_init, dtype=jnp.float32)
            
            # Task Parameter (RG: 3D)
            rg_3d = np.array([rg_task[t_idx][0], rg_task[t_idx][1], sysm_para[7]])
            j_rg = jnp.array(rg_3d, dtype=jnp.float32)

            # --- 4. 执行训练步 ---
            params_l, params_i, opt_state_l, opt_state_i, loss = train_step(
                params_l, params_i, opt_state_l, opt_state_i, j_inp,
                j_Ref_xl, j_Ref_ul, j_ref_xc_flat, j_ref_uc_flat,
                j_xl_init, j_xq_init,
                pl_min, pi_min, j_rg
            )
            epoch_loss += loss
            
        # Logging
        avg = epoch_loss/num_task
        epoch_end = TM.time()
        epoch_duration = epoch_end - epoch_start
        print(f"Epoch {epoch} | Avg Loss: {avg:.4f} | Time: {epoch_duration:.4f}s")
        print(f"Epoch {epoch} | Avg Loss: {avg:.4f}")
        loss_train_log.append(avg)

    # --- 收尾工作 ---
    total_time = TM.time() - start_time
    print(f"Training Finished in {total_time:.2f}s")
    
    # 保存结果
    with open("trained_data_multiagent_meta/trained_nn_l_params.pkl", "wb") as f: 
        pickle.dump(params_l, f)
    with open("trained_data_multiagent_meta/trained_nn_i_params.pkl", "wb") as f: 
        pickle.dump(params_i, f)
        
    plt.figure(figsize=(6,4), dpi=300)
    plt.plot(loss_train_log)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.savefig('trained_data_multiagent_meta/loss_train.png')
    plt.close()
    
    return loss_train_log[-1]






#     if not os.path.exists("trained_data_multiagent_meta"):
#         os.makedirs("trained_data_multiagent_meta")
#     tunable_para = tunable_para0
#     i_iter = 1
#     loss_max   = 10
#     i_max      = 100
#     delta_loss = 1e2
#     loss0      = 1e2
#     epi        = 1e-1
#     xl_train   = []
#     Kfbl_train = []
#     scxl_train = []
#     xc_train   = []
#     uc_train   = []
#     scxc_train = []
#     loss_train = []
#     iter_train = []
#     start_time1= TM.time()
#     v          = v0
#     m          = m0
# # 10-27改，pytorch保存可能变慢，换成了pickle
#     # PATHl_init = "trained_data_multiagent_meta/initial_nn_l.pt"
#     # PATHi_init = "trained_data_multiagent_meta/initial_nn_i.pt"
#     # nn_l = Neural_network.Net(D_inl,D_h1l,D_h2l,D_outl)
#     # torch.save(nn_l,PATHl_init)
#     # nn_i = Neural_network.Net(D_ini,D_h1i,D_h2i,D_outi)
#     # torch.save(nn_i,PATHi_init)
#     # # use the saved initial model for training
#     # # nn_l       = torch.load(PATHl_init)
#     # # nn_i       = torch.load(PATHi_init)
#     # pl_min = Grad_Solver.p_min
#     # pi_min = Grad_Solver.p_min
#     # p_min  = Grad_Solver.p_min
#     # norm_dldw = 0
#     # avg_loss  = 500
#     # # optimizer_l= torch.optim.AdamW(nn_l.parameters(),lr=lr_nn,weight_decay=1e-4,betas=(beta1, beta2)) # can also lead to an increase of the loss
#     # # optimizer_i= torch.optim.AdamW(nn_i.parameters(),lr=lr_nn,weight_decay=1e-4,betas=(beta1, beta2))
#     # # [JAX CHANGE] 使用 make_trainer() 代替 torch.optim.AdamW(...)
#     # trainer_l = nn_l.make_trainer(lr=lr_nn, weight_decay=1e-4,betas=(beta1, beta2),)
#     # trainer_i = nn_i.make_trainer(lr=lr_nn, weight_decay=1e-4, betas=(beta1, beta2),)
#     PATHl_init = "trained_data_multiagent_meta/initial_nn_l_params.pkl"
#     PATHi_init = "trained_data_multiagent_meta/initial_nn_i_params.pkl"

#     nn_l = Net(D_inl, D_h1l, D_h2l, D_outl, use_spectral_norm=True, seed=0)
#     nn_i = Net(D_ini, D_h1i, D_h2i, D_outi, use_spectral_norm=True, seed=0)

# # 保存初始参数
#     with open(PATHl_init, "wb") as f:
#         pickle.dump(nn_l.params, f)
#     with open(PATHi_init, "wb") as f:
#         pickle.dump(nn_i.params, f)

#     trainer_l = nn_l.make_trainer(lr=lr_nn, weight_decay=1e-4, betas=(beta1, beta2),)
#     trainer_i = nn_i.make_trainer(lr=lr_nn, weight_decay=1e-4, betas=(beta1, beta2),)

# # [修改] 调大初始权重下界，防止 Forward MPC 发散
#     # 原来的 Grad_Solver.p_min (通常是 0.01) 太小，导致约束太软，轨迹容易爆炸
#     safe_init_min = 0.5  # 建议尝试 0.1 到 0.5 之间的值
#     pl_min     = safe_init_min   
#     pi_min     = safe_init_min
#     p_min      = Grad_Solver.p_min   # (用于手动权重模式 'f')
#     norm_dldw  = 0.0                 # 用来判断梯度是否爆炸
#     avg_loss   = 500.0               # 初始很大，后面更新


#     #1.移出实例化，防止重复编译
#     print("Initializing Planner & Gradient Solver (Compiling JAX functions)...")
#     # 1. 使用全局 sysm_para 初始化 MPC，确保只编译一次
#     MPC_load_task = Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd.MPC_Planner(sysm_para, dt, horizon)
#     # 创建一个临时的动力学模型，用于提取符号变量
#     sysm_init = Dynamics_load_cable_autotuning_2nd.multilift_model(sysm_para, dt)
#     sysm_init.model()
    
#     # 执行 MPC 的所有 Set 函数来初始化内部变量
#     MPC_load_task.SetStateVariables(sysm_init.xl, sysm_init.xi)
#     MPC_load_task.SetCtrlVariables(sysm_init.ul, sysm_init.ui)
#     MPC_load_task.SetDyns(sysm_init.model_l, sysm_init.model_i)
#     MPC_load_task.SetWeightPara()
#     MPC_load_task.SetPayloadCostDyn()
#     MPC_load_task.SetCableCostDyn()
#     MPC_load_task.SetConstriants(pob1, pob2)
#     MPC_load_task.SetADMMSubP2_SoftCost_k()
#     MPC_load_task.SetADMMSubP2_SoftCost_N()
#     # MPC_load_task.ADMM_SubP2_Init()
#     # MPC_load_task.ADMM_SubP2_N_Init()
#     MPC_load_task.Load_derivatives_DDP_ADMM()
#     MPC_load_task.Cable_derivatives_DDP_ADMM()
#     MPC_load_task.system_derivatives_SubP2_ADMM_k()
#     MPC_load_task.system_derivatives_SubP2_ADMM_N()
#     MPC_load_task.system_derivatives_SubP3_ADMM()
#     # -----------------------------------------------------------
#     # 2. 初始化 Gradient Solver (依赖 MPC 的成员变量)
#     Grad_Solver_task = Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd.Gradient_Solver(
#         sysm_para, horizon, 
#         MPC_load_task.xl, MPC_load_task.ul, 
#         MPC_load_task.scxl, MPC_load_task.scul, 
#         MPC_load_task.xi, MPC_load_task.ui, 
#         MPC_load_task.scxi, MPC_load_task.scui, 
#         MPC_load_task.P_auto, MPC_load_task.para_l, MPC_load_task.para_i
#     )
#     # ================= [新增] 1. 在主循环外初始化 Planner (复用 JAX 编译) =================
#     print("Initializing Planner (Compiling JAX functions)...")
#     # 使用通用参数初始化，后续会在循环中更新 rg
#     MPC_load_task = Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd.MPC_Planner(sysm_para, dt, horizon)
#     print("Planner Initialized.")
#     # ================================================================================
#     while delta_loss>epi and i_iter<=i_max:
#         # optimizer_l= torch.optim.Adam(nn_l.parameters(),lr=lr_nn) # can also lead to an increase of the loss
#         # optimizer_i= torch.optim.Adam(nn_i.parameters(),lr=lr_nn)
#         # optimizer_l= torch.optim.Adam(nn_l.parameters(),lr=lr_nn, betas=(beta1, beta2)) 
#         # optimizer_i= torch.optim.Adam(nn_i.parameters(),lr=lr_nn, betas=(beta1, beta2)) # the Adam can introduce random results even with fixed betas, which might be caused by floating-point accumulation
#         task_loss  = 0
#         task_grad  = np.zeros(int(npauto))
#         task_loss_nnl = 0
#         task_loss_nni = 0
#         xl_task    = []
#         Kfbl_task  = []
#         scxl_task  = []
#         xc_task    = []
#         uc_task    = []
#         scxc_task  = []
#         for task_idx in range(num_task):
#             sysm_para_task = sysm_para.copy()
#             sysm_para_task[5:7] = rg_task[task_idx]

#             #可以保留
#             sysm_task      = Dynamics_load_cable_autotuning_2nd.multilift_model(sysm_para_task,dt)
#             sysm_task.model()
#             MPC_load_task.rg = np.reshape(sysm_para_task[5:8], (3, 1))
#             """--------------------------------------Redefine Planner---------------------------------------"""
#             MPC_load_task.SetStateVariables(sysm_task.xl,sysm_task.xi)
#             MPC_load_task.SetCtrlVariables(sysm_task.ul,sysm_task.ui)
#             MPC_load_task.SetDyns(sysm_task.model_l,sysm_task.model_i)
#             MPC_load_task.SetWeightPara()
#             MPC_load_task.SetPayloadCostDyn()
#             MPC_load_task.SetCableCostDyn()
#             MPC_load_task.SetConstriants(pob1,pob2)
#             MPC_load_task.SetADMMSubP2_SoftCost_k()
#             MPC_load_task.SetADMMSubP2_SoftCost_N()
#             # MPC_load_task.ADMM_SubP2_Init()
#             # MPC_load_task.ADMM_SubP2_N_Init()
#             MPC_load_task.Load_derivatives_DDP_ADMM()
#             MPC_load_task.Cable_derivatives_DDP_ADMM()
#             MPC_load_task.system_derivatives_SubP2_ADMM_k()
#             MPC_load_task.system_derivatives_SubP2_ADMM_N()
#             MPC_load_task.system_derivatives_SubP3_ADMM()
            
#             """--------------------------------------Redefine Gradient Solver---------------------------------------"""
#             # 移出实例化
#             Grad_Solver_task   = Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd.Gradient_Solver(sysm_para_task, horizon, MPC_load_task.xl, MPC_load_task.ul, 
#                                                                                                    MPC_load_task.scxl, MPC_load_task.scul, MPC_load_task.xi, MPC_load_task.ui, MPC_load_task.scxi, MPC_load_task.scui, MPC_load_task.P_auto, MPC_load_task.para_l, MPC_load_task.para_i)
#             if hasattr(Grad_Solver_task, 'sysm_para'):
#                 Grad_Solver_task.sysm_para = sysm_para_task
#             Ref_xl = np.zeros(nxl*(horizon+1))
#             Ref_ul = np.zeros(nul*horizon)
#             Ref_pl = np.zeros((3,horizon+1))
#             Ref_uq_list = [np.zeros(nui*horizon) for _ in range(nq)]
#             Time   = []
#             time   = 0
#             DI     = np.load('Planning_plots_meta/cable_direction_'+str(task_idx)+'.npy')
#             TI     = np.load('Planning_plots_meta/tension_magnitude_'+str(task_idx)+'.npy')
#             ref_xc = [np.zeros((horizon+1)*nxi) for _ in range(nq)]
#             for k in range(horizon):
#                 Time  += [time]
#                 ref_xl, ref_ul, ref_p, ref_xq, ref_uq = sysm_task.minisnap_load_circle(Coeffx,Coeffy,Coeffz,time)
#                 Ref_xl[k*nxl:(k+1)*nxl] = ref_xl
#                 Ref_ul[k*nul:(k+1)*nul] = ref_ul
#                 Ref_pl[:,k:k+1] = ref_p
#                 # [新增 2] 将当前时刻的 ref_uq 存入列表
#                 # ref_uq 是所有缆索当前时刻的控制 [u1; u2; ...; u6]
#                 for i in range(nq):
#                     # 提取第 i 根缆索的控制
#                     u_i_now = ref_uq[i*nui : (i+1)*nui]
#                     # 存入对应时间步
#                     Ref_uq_list[i][k*nui : (k+1)*nui] = u_i_now
#                 time += dt
#                 for i in range(nq):
#                     ref_di_k = np.reshape(DI[i][:,k],(3,1))
#                     ref_wi = np.zeros((3,1))
#                     ref_ti_k = np.reshape(TI[i,k],(1,1))
#                     ref_dti_k= np.zeros((1,1))
#                     ref_xi_k = np.reshape(np.vstack((ref_di_k,ref_wi,ref_ti_k,ref_dti_k)),nxi)
#                     ref_xc[i][k*nxi:(k+1)*nxi] = ref_xi_k
#             ref_xl, ref_ul, ref_p, ref_xq, ref_uq = sysm_task.minisnap_load_circle(Coeffx,Coeffy,Coeffz,time)
#             for i in range(nq):
#                 ref_xc[i][horizon*nxi:(horizon+1)*nxi]=ref_xq[i*nxi:(i+1)*nxi]
#             Ref_xl[horizon*nxl:(horizon+1)*nxl] = ref_xl
#             Ref_pl[:,horizon:horizon+1] = ref_p
#             xq_init = np.zeros(nq*nxi) # in the world frame
#             for j in range(nq):
#                 di_init   = np.array([[math.cos(beta)*math.cos(j*alpha),math.cos(beta)*math.sin(j*alpha),math.sin(beta)]]).T # reference direction vector
#                 wi_init   = np.zeros((3,1))
#                 ti_init   = np.array([[TI[j,0]]])
#                 dti_init  = np.zeros((1,1))
#                 xi_init   = np.reshape(np.vstack((di_init,wi_init,ti_init,dti_init)),nxi)
#                 xq_init[j*nxi:(j+1)*nxi] = xi_init
#             # rg_task_idx= rg_task[task_idx]
#             # radius     = coefficient*np.sqrt(rg_task_idx[0]**2+rg_task_idx[1]**2) # unit mm
#             # generate the corresponding hyperparameters, given the task rg
#             if weight_mode == 'n':
#     # 神经网络输入：任务的 rg 偏置（2维），放缩后喂给两个网络
#                 nn_input_vec = (coefficient * rg_task[task_idx]).astype(np.float32).reshape(2,)  # (2,)
#                 # NN_l 负责 payload 相关代价权重
#                 nn_l_raw          = nn_l.forward(nn_input_vec)            # (D_outl,)
#                 nn_l_output_task  = convert_nn_l(nn_l_raw)                # (1, D_outl)
#                 # NN_i 负责 cable 相关代价权重
#                 nn_i_raw          = nn_i.forward(nn_input_vec)            # (D_outi,)
#                 nn_i_output_task  = convert_nn_i(nn_i_raw)                # (1, D_outi)
#                 # 用当前的 pl_min / pi_min 生成这一次ADMM要用的代价权重
#                 P_weight1 = Grad_Solver_task.Set_Parameters_nn_l(nn_l_output_task, pl_min)
#                 P_weight2 = Grad_Solver_task.Set_Parameters_nn_i(nn_i_output_task, pi_min)

#                 print('iter_train=',i_iter,'task_idx=',task_idx,'pl_min=',pl_min,'pi_min=',pi_min)
#                 np.save('trained_data_multiagent_meta/pl_min',pl_min)
#                 np.save('trained_data_multiagent_meta/pi_min',pi_min)


#                 #10.27 改
#                 # nn_input         = np.reshape(coefficient*rg_task[task_idx],(2,1)) # unit cm, or mm
#                 # # nn_input         = np.reshape(radius,(1,1))
#                 # nn_l_output_task = convert_nn_l(nn_l(nn_input))
#                 # if norm_dldw>=loss_max: # a heuristic method to enhance learning stability
#                 #     pl_min = np.clip(pl_min+1e-3,Grad_Solver.p_min,1e-1) # 1e-2, 2e-1 work well!
#                 #     pi_min = np.clip(pi_min+1e-3,Grad_Solver.p_min,1e-1)
#                 # P_weight1  = Grad_Solver_task.Set_Parameters_nn_l(nn_l_output_task,pl_min)
#                 # nn_i_output_task = convert_nn_i(nn_i(nn_input))
        
#             else:
#                 if norm_dldw>=loss_max:
#                     p_min  = np.clip(p_min+1e-3,Grad_Solver.p_min,1e-1)
#                 weight     = Grad_Solver_task.Set_Parameters(tunable_para,p_min)
#                 P_weight1  = weight[0:npl]
#                 P_weight2  = weight[npl:npauto]
#                 print('iter_train=',i_iter,'task_idx=',task_idx,'p_min=',p_min)
#                 np.save('trained_data_multiagent_meta/p_min',p_min)

#             print('iter_train=',i_iter,'task_idx=',task_idx,'Ql=',P_weight1[0:nxl],'QlN=',P_weight1[nxl:2*nxl],'Rl=',P_weight1[2*nxl:2*nxl+nul],'p=',P_weight1[-1],'lr_nn=',lr_nn)
#             print('iter_train=',i_iter,'task_idx=',task_idx,'Qi=',P_weight2[0:nxi],'QiN=',P_weight2[nxi:2*nxi],'Ri=',P_weight2[2*nxi:2*nxi+nui],'pi=',P_weight2[-1])
#             start_time = TM.time()
#             opt_sol, Opt_Sol1_l, Opt_Sol1_cddp, Opt_Sol1_c, Opt_Sol2, Opt_Sol3 = MPC_load_task.ADMM_forward_MPC(Ref_xl,Ref_ul,ref_xc,ref_uq,xl_init,xq_init,P_weight1,P_weight2)
#             mpctime    = (TM.time() - start_time)*1000
#             print("forward mpc:--- %s ms ---" % format(mpctime,'.2f'))
#             start_time = TM.time()
#             Grad_Out1l, Grad_Out1c, Grad_Out2, Grad_Out3 = MPC_load_task.ADMM_Gradient_Solver(Opt_Sol1_l, Opt_Sol1_cddp, Opt_Sol1_c, Opt_Sol2, Opt_Sol3, Ref_xl, Ref_ul, ref_xc, ref_uq, P_weight1, P_weight2)
#             gradtime    = (TM.time() - start_time)*1000
#             print("backward:--- %s ms ---" % format(gradtime,'.2f'))
#             dldw, loss  = Grad_Solver_task.ChainRule(Opt_Sol1_l,Opt_Sol1_c,Opt_Sol2,Ref_xl,ref_xc,Grad_Out1l,Grad_Out1c,Grad_Out2)
#             task_loss  += loss[0]
#             norm_dldw   = LA.norm(dldw)

#             if norm_dldw>=loss_max: # to enhence trainnig stability
#                 dldw = dldw/norm_dldw*loss_max
#             norm_dldw_new = LA.norm(dldw)
#             print('iter_train=',i_iter,'task_idx=',task_idx,'norm_dldw=',norm_dldw,'norm_dldw_new=',norm_dldw_new,'loss_max=',loss_max)
           
#                 # ===== [STEP 4] 自适应安全下界更新（必须放在拿到 dldw 之后） =====
#             if weight_mode == 'n':
#                 # 学习网络权重时：分别更新 payload/cable 的安全下界
#                 if norm_dldw >= loss_max:
#                     pl_min = np.clip(pl_min + 1e-3, Grad_Solver.p_min, 1e-1)
#                     pi_min = np.clip(pi_min + 1e-3, Grad_Solver.p_min, 1e-1)
#             else:
#                 # 手调权重模式：统一的 p_min
#                 if norm_dldw >= loss_max:
#                     p_min  = np.clip(p_min + 1e-3, Grad_Solver.p_min, 1e-1)
#             # ===============================================================


#                 # dldpl        = np.reshape(dldwl@dwdpl,(1,npl))
#                 # loss_nn_l    = nn_l.myloss(nn_l(nn_input),dldpl)
#                 # task_loss_nnl += loss_nn_l
#                 # dldpl        = np.reshape(dldpl,npl)
#                 # dwdpi        = Grad_Solver_task.ChainRule_Gradient_nn_i(nn_i_output_task,pi_min)
#                 # dldwi        = np.reshape(dldw[0,npl:npauto],(1,npi))
#                 # dldpi        = np.reshape(dldwi@dwdpi,(1,npi))
#                 # loss_nn_i    = nn_i.myloss(nn_i(nn_input),dldpi)
#                 # task_loss_nni += loss_nn_i
#     #10-27改
#                 # dldwl = np.reshape(dldw[0, 0:npl],       (1, npl))       # 对 payload 权重的梯度
#                 # dldwi = np.reshape(dldw[0, npl:npauto],  (1, npi))       # 对 cable  权重的梯度

#                 # # 把 "对物理权重的梯度" 反传成 "对神经网络输出的梯度"
#                 # dwdpl = Grad_Solver_task.ChainRule_Gradient_nn_l(nn_l_output_task, pl_min)  # [npl, npl? or mapping Jacobian]
#                 # dwdpi = Grad_Solver_task.ChainRule_Gradient_nn_i(nn_i_output_task, pi_min)

#                 # # 组合链式法则，得到神经网络输出层对应的损失梯度 d(ld)/d(p_pred)
#                 # dldpl = (dldwl @ dwdpl).reshape(1, npl).astype(np.float32)  # payload net gradient signal
#                 # dldpi = (dldwi @ dwdpi).reshape(1, npi).astype(np.float32)  # cable   net gradient signal

#                 # # 用 trainer_* 执行 "loss计算+反传+AdamW更新"，并拿到这步的 loss 值
#                 # loss_l_val = trainer_l(nn_input_vec, dldpl)
#                 # loss_i_val = trainer_i(nn_input_vec, dldpi)

#                 # task_loss_nnl += loss_l_val
#                 # task_loss_nni += loss_i_val

#                 # # 把两个分量拼回去，继续保留给 ADAM on tunable_para 的那条逻辑
#                 # dldpl_flat = np.reshape(dldpl, npl)
#                 # dldpi_flat = np.reshape(dldpi, npi)
#                 # dldp       = np.append(dldpl_flat, dldpi_flat)
#                 # task_grad += dldp

#             # else:
#             #     dwdp        = Grad_Solver_task.ChainRule_Gradient(tunable_para,p_min)
#             #     dldp        = np.reshape(dldw@dwdp,npauto)
#             #     task_grad  += dldp
#             xl_task    += [opt_sol['xl_traj']]
#             Kfbl_task  += [opt_sol['Kfbl_traj']]
#             scxl_task  += [opt_sol['scxl_traj']]
#             xc_task    += [opt_sol['xc_traj']]
#             uc_task    += [opt_sol['uc_traj']]
#             scxc_task  += [opt_sol['scxc_traj']]

#         if weight_mode == 'n':
#                 avg_loss_nn_l = task_loss_nnl / num_task
#                 avg_loss_nn_i = task_loss_nni / num_task
#                 avg_grad      = task_grad / num_task
#             # optimizer_l.zero_grad()
#             # avg_loss_nn_l = task_loss_nnl/num_task
#             # avg_loss_nn_l.backward()
#             # for p in nn_l.parameters():
#             #     if p.grad is not None:
#             #         p.grad += 0.01 * torch.randn_like(p.grad)  # noise scale can be tuned
#             # torch.nn.utils.clip_grad_norm_(nn_l.parameters(), 3.0)
#             # optimizer_l.step()
#             # optimizer_i.zero_grad()
#             # avg_loss_nn_i = task_loss_nni/num_task
#             # avg_loss_nn_i.backward()
#             # for p in nn_i.parameters():
#             #     if p.grad is not None:
#             #         p.grad += 0.02 * torch.randn_like(p.grad)  # noise scale can be tuned
#             # torch.nn.utils.clip_grad_norm_(nn_i.parameters(), 3.0)
#             # optimizer_i.step()
#             # avg_grad    = task_grad/num_task
#             # # if avg_loss<=10:
#             # #     lr_nn = np.clip(lr_nn*0.995,0.1,0.25)
#             # # loss_max = np.clip(loss_max*0.8,0.1,100)
#         else:
#             avg_grad    = task_grad/num_task
#             # ADAM adaptive learning
#             for k in range(int(npauto)):
#                 m[k]    = beta1*m[k] + (1-beta1)*dldp[k]
#                 m_hat   = m[k]/(1-beta1**i_iter)
#                 v[k]    = beta2*v[k] + (1-beta2)*dldp[k]**2
#                 v_hat   = v[k]/(1-beta2**i_iter)
#                 lr      = lr0/(np.sqrt(v_hat+epsilon))
#                 tunable_para[k] = tunable_para[k] - lr*m_hat
#             # lr0    = np.clip(lr0*0.995,0.1,0.25)
#             # loss_max = np.clip(loss_max*0.8,0.1,100)
#         avg_loss    = task_loss/num_task
#         loss_train += [avg_loss]
#         xl_train   += [xl_task]
#         Kfbl_train += [Kfbl_task]
#         scxl_train += [scxl_task]
#         xc_train   += [xc_task]
#         uc_train   += [uc_task]
#         scxc_train += [scxc_task]
#         iter_train += [i_iter]
#         if i_iter==1:
#             epi = 1e-5*avg_loss
#         if i_iter>2:
#             delta_loss = abs(avg_loss-loss0)
        
#         loss0      = avg_loss
#         dldp1      = avg_grad[0:npl]
#         dldp2      = avg_grad[npl:npauto]
#         print('iter_train=',i_iter,'loss=',avg_loss,'dldpQl=',dldp1[0:nxl],'dldpRl=',dldp1[2*nxl:2*nxl+nul],'dldpp=',dldp1[-1])
#         print('iter_train=',i_iter,'dldpQi=',dldp2[0:nxi],'dldpRi=',dldp2[2*nxi:2*nxi+nui],'dldppi=',dldp2[-1])
#         i_iter += 1
#         # below is the code for saving the trajectory optimization results using the last updated neural network (through lines 380 & 384)
#         if delta_loss <=epi or i_iter>i_max:
#             task_loss  = 0
#             task_grad  = 0
#             task_loss_nnl = 0
#             task_loss_nni = 0
#             xl_task    = []
#             Kfbl_task  = []
#             scxl_task  = []
#             xc_task    = []
#             uc_task    = []
#             scxc_task  = []
#              #1.移出实例化，防止重复编译
#             print("Initializing Planner & Gradient Solver (Compiling JAX functions)...")
#             # 1. 使用全局 sysm_para 初始化 MPC，确保只编译一次
#             MPC_load_task = Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd.MPC_Planner(sysm_para, dt, horizon)
#             # 创建一个临时的动力学模型，用于提取符号变量
#             sysm_init = Dynamics_load_cable_autotuning_2nd.multilift_model(sysm_para, dt)
#             sysm_init.model()
            
#             # 执行 MPC 的所有 Set 函数来初始化内部变量
#             MPC_load_task.SetStateVariables(sysm_init.xl, sysm_init.xi)
#             MPC_load_task.SetCtrlVariables(sysm_init.ul, sysm_init.ui)
#             MPC_load_task.SetDyns(sysm_init.model_l, sysm_init.model_i)
#             MPC_load_task.SetWeightPara()
#             MPC_load_task.SetPayloadCostDyn()
#             MPC_load_task.SetCableCostDyn()
#             MPC_load_task.SetConstriants(pob1, pob2)
#             MPC_load_task.SetADMMSubP2_SoftCost_k()
#             MPC_load_task.SetADMMSubP2_SoftCost_N()
#             # MPC_load_task.ADMM_SubP2_Init()
#             # MPC_load_task.ADMM_SubP2_N_Init()
#             MPC_load_task.Load_derivatives_DDP_ADMM()
#             MPC_load_task.Cable_derivatives_DDP_ADMM()
#             MPC_load_task.system_derivatives_SubP2_ADMM_k()
#             MPC_load_task.system_derivatives_SubP2_ADMM_N()
#             MPC_load_task.system_derivatives_SubP3_ADMM()
#             # -----------------------------------------------------------
#             # 2. 初始化 Gradient Solver (依赖 MPC 的成员变量)
#             Grad_Solver_task = Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd.Gradient_Solver(
#                 sysm_para, horizon, 
#                 MPC_load_task.xl, MPC_load_task.ul, 
#                 MPC_load_task.scxl, MPC_load_task.scul, 
#                 MPC_load_task.xi, MPC_load_task.ui, 
#                 MPC_load_task.scxi, MPC_load_task.scui, 
#                 MPC_load_task.P_auto, MPC_load_task.para_l, MPC_load_task.para_i
#             )
#             print("Initialization Done.")
#             for task_idx in range(num_task):
#                 sysm_para_task = sysm_para.copy()
#                 sysm_para_task[5:7] = rg_task[task_idx]
#                 sysm_task      = Dynamics_load_cable_autotuning_2nd.multilift_model(sysm_para_task,dt)
#                 sysm_task.model()
#                 """--------------------------------------Redefine Planner---------------------------------------"""
#                 # 尝试性移出实例化，疑似这里可能还会重复编译
#                 # MPC_load_task  = Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd.MPC_Planner(sysm_para_task,dt,horizon)
#                 MPC_load_task.rg = np.reshape(sysm_para_task[5:8], (3, 1))
#                 MPC_load_task.SetStateVariables(sysm_task.xl,sysm_task.xi)
#                 MPC_load_task.SetCtrlVariables(sysm_task.ul,sysm_task.ui)
#                 MPC_load_task.SetDyns(sysm_task.model_l,sysm_task.model_i)
#                 MPC_load_task.SetWeightPara()
#                 MPC_load_task.SetPayloadCostDyn()
#                 MPC_load_task.SetCableCostDyn()
#                 MPC_load_task.SetConstriants(pob1,pob2)
#                 MPC_load_task.SetADMMSubP2_SoftCost_k()
#                 MPC_load_task.SetADMMSubP2_SoftCost_N()
#                 # MPC_load_task.ADMM_SubP2_Init()
#                 # MPC_load_task.ADMM_SubP2_N_Init()
#                 MPC_load_task.Load_derivatives_DDP_ADMM()
#                 MPC_load_task.Cable_derivatives_DDP_ADMM()
#                 MPC_load_task.system_derivatives_SubP2_ADMM_k()
#                 MPC_load_task.system_derivatives_SubP2_ADMM_N()
#                 MPC_load_task.system_derivatives_SubP3_ADMM()
#                 """--------------------------------------Redefine Gradient Solver---------------------------------------"""
#                 # Grad_Solver_task   = Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd.Gradient_Solver(sysm_para_task, horizon, MPC_load_task.xl, MPC_load_task.ul, 
#                 #                                                                                      MPC_load_task.scxl, MPC_load_task.scul, MPC_load_task.xi, MPC_load_task.ui, MPC_load_task.scxi, MPC_load_task.scui, MPC_load_task.P_auto, MPC_load_task.para_l, MPC_load_task.para_i)
#                 if hasattr(Grad_Solver_task, 'sysm_para'):
#                     Grad_Solver_task.sysm_para = sysm_para_task
#                 Ref_xl = np.zeros(nxl*(horizon+1))
#                 Ref_ul = np.zeros(nul*horizon)
#                 Ref_pl = np.zeros((3,horizon+1))
#                 Time   = []
#                 time   = 0
#                 DI     = np.load('Planning_plots_meta/cable_direction_'+str(task_idx)+'.npy')
#                 TI     = np.load('Planning_plots_meta/tension_magnitude_'+str(task_idx)+'.npy')
#                 ref_xc = [np.zeros((horizon+1)*nxi) for _ in range(nq)]
#                 for k in range(horizon):
#                     Time  += [time]
#                     ref_xl, ref_ul, ref_p, ref_xq, ref_uq = sysm_task.minisnap_load_circle(Coeffx,Coeffy,Coeffz,time)
#                     Ref_xl[k*nxl:(k+1)*nxl] = ref_xl
#                     Ref_ul[k*nul:(k+1)*nul] = ref_ul
#                     Ref_pl[:,k:k+1] = ref_p
#                     time += dt
#                     for i in range(nq):
#                         ref_di_k = np.reshape(DI[i][:,k],(3,1))
#                         ref_wi = np.zeros((3,1))
#                         ref_ti_k = np.reshape(TI[i,k],(1,1))
#                         ref_dti_k= np.zeros((1,1))
#                         ref_xi_k = np.reshape(np.vstack((ref_di_k,ref_wi,ref_ti_k,ref_dti_k)),nxi)
#                         ref_xc[i][k*nxi:(k+1)*nxi] = ref_xi_k
#                 ref_xl, ref_ul, ref_p, ref_xq, ref_uq = sysm_task.minisnap_load_circle(Coeffx,Coeffy,Coeffz,time)
#                 for i in range(nq):
#                     ref_xc[i][horizon*nxi:(horizon+1)*nxi]=ref_xq[i*nxi:(i+1)*nxi]
#                 Ref_xl[horizon*nxl:(horizon+1)*nxl] = ref_xl
#                 Ref_pl[:,horizon:horizon+1] = ref_p
#                 xq_init = np.zeros(nq*nxi) # in the world frame
#                 for j in range(nq):
#                     di_init   = np.array([[math.cos(beta)*math.cos(j*alpha),math.cos(beta)*math.sin(j*alpha),math.sin(beta)]]).T # reference direction vector
#                     wi_init   = np.zeros((3,1))
#                     ti_init   = np.array([[TI[j,0]]])
#                     dti_init  = np.zeros((1,1))
#                     xi_init   = np.reshape(np.vstack((di_init,wi_init,ti_init,dti_init)),nxi)
#                     xq_init[j*nxi:(j+1)*nxi] = xi_init
            
#                 if weight_mode == 'n':
#                     nn_input         = np.reshape(coefficient*rg_task[task_idx],(2,1)) # unit cm, or mm
#                     # nn_input         = np.reshape(radius,(1,1))
#                     nn_l_output_task = convert_nn_l(nn_l(nn_input))
#                     P_weight1  = Grad_Solver_task.Set_Parameters_nn_l(nn_l_output_task,pl_min)
#                     nn_i_output_task = convert_nn_i(nn_i(nn_input))
#                     P_weight2  = Grad_Solver_task.Set_Parameters_nn_i(nn_i_output_task,pi_min)
#                     print('iter_train=',i_iter,'task_idx=',task_idx,'pl_min=',pl_min,'pi_min=',pi_min)
#                     np.save('trained_data_multiagent_meta/pl_min',pl_min)
#                     np.save('trained_data_multiagent_meta/pi_min',pi_min)
#                 else:
#                     weight     = Grad_Solver_task.Set_Parameters(tunable_para,p_min)
#                     P_weight1  = weight[0:npl]
#                     P_weight2  = weight[npl:npauto]
#                     print('iter_train=',i_iter,'task_idx=',task_idx,'p_min=',p_min)
#                     np.save('trained_data_multiagent_meta/p_min',p_min)

#                 print('iter_train=',i_iter,'task_idx=',task_idx,'Ql=',P_weight1[0:nxl],'QlN=',P_weight1[nxl:2*nxl],'Rl=',P_weight1[2*nxl:2*nxl+nul],'p=',P_weight1[-1])
#                 print('iter_train=',i_iter,'task_idx=',task_idx,'Qi=',P_weight2[0:nxi],'QiN=',P_weight2[nxi:2*nxi],'Ri=',P_weight2[2*nxi:2*nxi+nui],'pi=',P_weight2[-1])
                
#                 # ================= [新增] 拼接完整的参考轨迹 =================
#                 # 将列表拼接成扁平数组，形状为 (nq * nui * horizon,)
#                 Ref_uq_flat = np.concatenate(Ref_uq_list) 
#                 # ==========================================================

#                 start_time = TM.time()
                
#                 # [修改 1] 这里传入 Ref_uq_flat，而不是单步的 ref_uq
#                 opt_sol, Opt_Sol1_l, Opt_Sol1_cddp, Opt_Sol1_c, Opt_Sol2, Opt_Sol3 = MPC_load_task.ADMM_forward_MPC(Ref_xl,Ref_ul,ref_xc,Ref_uq_flat,xl_init,xq_init,P_weight1,P_weight2)
                
#                 mpctime    = (TM.time() - start_time)*1000
#                 print("forward mpc:--- %s ms ---" % format(mpctime,'.2f'))
#                 start_time = TM.time()
                
#                 # [修改 2] 这里也必须传入 Ref_uq_flat，否则梯度计算会出错
#                 Grad_Out1l, Grad_Out1c, Grad_Out2, Grad_Out3 = MPC_load_task.ADMM_Gradient_Solver(Opt_Sol1_l, Opt_Sol1_cddp, Opt_Sol1_c, Opt_Sol2, Opt_Sol3, Ref_xl, Ref_ul, ref_xc, Ref_uq_flat, P_weight1, P_weight2)
#                 gradtime    = (TM.time() - start_time)*1000
#                 print("backward:--- %s ms ---" % format(gradtime,'.2f'))
#                 dldw, loss  = Grad_Solver.ChainRule(Opt_Sol1_l,Opt_Sol1_c,Opt_Sol2,Ref_xl,ref_xc,Grad_Out1l,Grad_Out1c,Grad_Out2)
#                 task_loss  += loss[0]
                
#                 xl_task    += [opt_sol['xl_traj']]
#                 Kfbl_task  += [opt_sol['Kfbl_traj']]
#                 scxl_task  += [opt_sol['scxl_traj']]
#                 xc_task    += [opt_sol['xc_traj']]
#                 uc_task    += [opt_sol['uc_traj']]
#                 scxc_task  += [opt_sol['scxc_traj']]
#             avg_loss    = task_loss/num_task
#             loss_train += [avg_loss]
#             xl_train   += [xl_task]
#             Kfbl_train += [Kfbl_task]
#             scxl_train += [scxl_task]
#             xc_train   += [xc_task]
#             uc_train   += [uc_task]
#             scxc_train += [scxc_task]
#             iter_train += [i_iter]
#             print('iter_train=',i_iter,'loss=',avg_loss)

#         # save the trained network models
#         # PATH2   = "trained_data_multiagent_meta/trained_nn_l.pt"
#         # torch.save(nn_l,PATH2)
#         # PATH3   = "trained_data_multiagent_meta/trained_nn_i.pt"
#         # torch.save(nn_i,PATH3)
#         with open("trained_data_multiagent_meta/trained_nn_l_params.pkl", "wb") as f:
#             pickle.dump(nn_l.params, f)
#         with open("trained_data_multiagent_meta/trained_nn_i_params.pkl", "wb") as f:
#             pickle.dump(nn_i.params, f)


#         # if i_iter>=20 and avg_loss>100:
#         #     break
        

#     traintime    = (TM.time() - start_time1)
#     print("train:--- %s s ---" % format(traintime,'.2f'))
#     np.save('trained_data_multiagent_meta/tunable_para_trained',tunable_para)
#     np.save('trained_data_multiagent_meta/loss_train',loss_train)
#     np.save('trained_data_multiagent_meta/xl_train',xl_train)
#     np.save('trained_data_multiagent_meta/Kfbl_train',Kfbl_train)
#     np.save('trained_data_multiagent_meta/scxl_train',scxl_train)
#     np.save('trained_data_multiagent_meta/xc_train',xc_train)
#     np.save('trained_data_multiagent_meta/uc_train',uc_train)
#     np.save('trained_data_multiagent_meta/scxc_train',scxc_train)
#     np.save('trained_data_multiagent_meta/train_num',iter_train)

    
#     # if avg_loss <=3:
#     #     plt.figure(1,figsize=(6,4),dpi=400)
#     #     plt.plot(loss_train, linewidth=1.5)
#     #     plt.xlabel('Training episodes')
#     #     plt.ylabel('Loss')
#     #     plt.grid()
#     #     plt.savefig('trained_data_multiagent_meta/loss_train.png',dpi=300)
#     #     plt.show()

#     plt.figure(1,figsize=(6,4),dpi=400)
#     plt.plot(loss_train, linewidth=1.5)
#     plt.xlabel('Training episodes')
#     plt.ylabel('Loss')
#     plt.grid()
#     plt.savefig('trained_data_multiagent_meta/loss_train.png',dpi=300)
#     plt.show()

#     return avg_loss


def evaluate(i_train,task_idx):
    if not os.path.exists("Planning_plots_multiagent_meta"):
        os.makedirs("Planning_plots_multiagent_meta")
    rg_task = np.load('trained_data_meta/rg_task.npy')
    # PATH2   = "trained_data_multiagent_meta/trained_nn_l.pt"
    # PATH3   = "trained_data_multiagent_meta/trained_nn_i.pt"
    # nn_l    = torch.load(PATH2)
    # nn_i    = torch.load(PATH3)
    # pl_min  = np.load('trained_data_multiagent_meta/pl_min.npy')
    # pi_min  = np.load('trained_data_multiagent_meta/pi_min.npy')
    # nn_input    = np.reshape(coefficient*rg_task[task_idx],(2,1)) # unit cm, or mm
    # nn_l_output_task = convert_nn_l(nn_l(nn_input))
    # P_weight1       = Grad_Solver.Set_Parameters_nn_l_evaluate(nn_l_output_task,pl_min)
    # nn_i_output_task = convert_nn_i(nn_i(nn_input))
    # P_weight2       = Grad_Solver.Set_Parameters_nn_i_evaluate(nn_i_output_task,pi_min)
    # print('task_idx=',task_idx,'Ql=',P_weight1[0:nxl],'QlN=',P_weight1[nxl:2*nxl],'Rl=',P_weight1[2*nxl:2*nxl+nul],'p=',P_weight1[-1])
    # print('task_idx=',task_idx,'Qi=',P_weight2[0:nxi],'QiN=',P_weight2[nxi:2*nxi],'Ri=',P_weight2[2*nxi:2*nxi+nui],'pi=',P_weight2[-1])
    xl_train    = np.load('trained_data_multiagent_meta/xl_train.npy')
    scxl_train  = np.load('trained_data_multiagent_meta/scxl_train.npy')
    xc_train    = np.load('trained_data_multiagent_meta/xc_train.npy')
    scxc_train  = np.load('trained_data_multiagent_meta/scxc_train.npy')
    xl_traj     = xl_train[i_train]
    scxl_traj   = scxl_train[i_train]
    xq_traj     = xc_train[i_train]
    scxq_traj   = scxc_train[i_train]
    # System open-loop predicted trajectories
    Pl         = np.zeros((3,horizon))
    scPl       = np.zeros((3,horizon))
    Eulerl     = np.zeros((3,horizon))
    norm_2_Ql  = np.zeros(horizon)
    for k in range(horizon):
        Pl[:,k:k+1] = np.reshape(xl_traj[task_idx][k,0:3],(3,1))
        scPl[:,k:k+1]=np.reshape(scxl_traj[task_idx][k,0:3],(3,1))
        ql_k        = np.reshape(xl_traj[task_idx][k,6:10],(4,1))
        norm_2_Ql[k] = LA.norm(ql_k)
        Rl_k        = sysm.q_2_rotation(ql_k)
        rl_k        = Rot.from_matrix(Rl_k)
        eulerl_k    = np.reshape(rl_k.as_euler('zyx',degrees=True),(3,1))
        Eulerl[:,k:k+1] = eulerl_k

    Xq         = [] # list that stores all quadrotors' predicted trajectories
    Aq         = [] # list that stores all cable attachments' trajectories in the world frame
    scXq       = [] # list that stores all quadrotors' safe copy predicted trajectories
    refXq      = [] # list that stores all quadrotors' reference trajectories
    alpha      = 2*np.pi/nq
    Tq         = np.zeros((nq,horizon))
    scTq       = np.zeros((nq,horizon))
    DI     = np.load('Planning_plots_meta/cable_direction_'+str(task_idx)+'.npy')
 
    for i in range(nq):
        Pi     = np.zeros((3,horizon))
        scPi   = np.zeros((3,horizon))
        refPi  = np.zeros((3,horizon))
        ri     = np.array([[rl*math.cos(i*alpha),rl*math.sin(i*alpha),0]]).T
        ai     = np.zeros((3,horizon))
        for k in range(horizon):
            pl_k   = np.reshape(xl_traj[task_idx][k,0:3],(3,1))
            ql_k   = np.reshape(xl_traj[task_idx][k,6:10],(4,1))
        
            Rl_k   = sysm.q_2_rotation(ql_k)
            di_k   = np.reshape(xq_traj[task_idx][i][k,0:3],(3,1))
            ti_k   = xq_traj[task_idx][i][k,6]
            scdi_k = np.reshape(scxq_traj[task_idx][i][k,0:3],(3,1))
            scti_k = scxq_traj[task_idx][i][k,6]
            ai_k   = pl_k + Rl_k@ri
            pi_k   = ai_k + cl0*di_k
            scpi_k = ai_k + cl0*scdi_k
            ref_plk= np.reshape(Ref_pl[:,k],(3,1)) + ri
            refpi_k= ref_plk + cl0*np.reshape(DI[i][:,k],(3,1))
            ai[:,k:k+1] = ai_k
            Tq[i,k]= ti_k
            scTq[i,k] = scti_k
            Pi[:,k:k+1] = pi_k
            scPi[:,k:k+1] = scpi_k
            refPi[:,k:k+1]= refpi_k
        Xq    += [Pi]
        scXq  += [scPi]
        refXq += [refPi]
        Aq    += [ai]
    

    # Plots
    # fig1, ax1 = plt.subplots(figsize=(5,5),dpi=300)
    # obs1      = Circle((pob1[0,0],pob1[1,0]),ro,color='red',alpha=0.5)
    # obs2      = Circle((pob2[0,0],pob2[1,0]),ro,color='red',alpha=0.5)
    # ax1.add_patch(obs1)
    # ax1.add_patch(obs2)
    # ax1.plot(Xq[0][0,:],Xq[0][1,:],label='1st quadrotor',linewidth=1)
    # ax1.plot(scXq[0][0,:],scXq[0][1,:],label='1st quadrotor_safe copy',color='black',marker='.',markersize=1,linewidth=1)
    # ax1.plot(refXq[0][0,:],refXq[0][1,:],label='1st quadrotor_ref',color='orange',marker='.',markersize=1,linewidth=1)
    # for k in range(horizon):
    #     quad  = Circle((Xq[0][0,k],Xq[0][1,k]),rq,color='blue',fill=False)
    #     ax1.add_patch(quad)
    # ax1.set_xlabel('x [m]')
    # ax1.set_ylabel('y [m]')
    # ax1.legend()
    # ax1.set_aspect('equal')
    # ax1.grid(True)
    # fig1.savefig('Planning_plots_multiagent_meta/quadrotor1_traj_'+str(i_train)+'_'+str(task_idx)+'.png',dpi=400)
    # plt.show()

    # fig2, ax2 = plt.subplots(figsize=(5,5),dpi=300)
    # obs1      = Circle((pob1[0,0],pob1[1,0]),ro,color='red',alpha=0.5)
    # obs2      = Circle((pob2[0,0],pob2[1,0]),ro,color='red',alpha=0.5)
    # ax2.add_patch(obs1)
    # ax2.add_patch(obs2)
    # ax2.plot(Xq[1][0,:],Xq[1][1,:],label='2nd quadrotor',linewidth=1)
    # ax2.plot(scXq[1][0,:],scXq[1][1,:],label='2nd quadrotor_safe copy',color='black',marker='.',markersize=1,linewidth=1)
    # ax2.plot(refXq[1][0,:],refXq[1][1,:],label='2nd quadrotor_ref',color='orange',marker='.',markersize=1,linewidth=1)
    # for k in range(horizon):
    #     quad  = Circle((Xq[1][0,k],Xq[1][1,k]),rq,color='blue',fill=False)
    #     ax2.add_patch(quad)
    # ax2.set_xlabel('x [m]')
    # ax2.set_ylabel('y [m]')
    # ax2.legend()
    # ax2.set_aspect('equal')
    # ax2.grid(True)
    # fig2.savefig('Planning_plots_multiagent_meta/quadrotor2_traj_'+str(i_train)+'_'+str(task_idx)+'.png',dpi=400)
    # plt.show()

    # fig3, ax3 = plt.subplots(figsize=(5,5),dpi=300)
    # obs1      = Circle((pob1[0,0],pob1[1,0]),ro,color='red',alpha=0.5)
    # obs2      = Circle((pob2[0,0],pob2[1,0]),ro,color='red',alpha=0.5)
    # ax3.add_patch(obs1)
    # ax3.add_patch(obs2)
    # ax3.plot(Xq[2][0,:],Xq[2][1,:],label='3rd quadrotor',linewidth=1)
    # ax3.plot(scXq[2][0,:],scXq[2][1,:],label='3rd quadrotor_safe copy',color='black',marker='.',markersize=1,linewidth=1)
    # ax3.plot(refXq[2][0,:],refXq[2][1,:],label='3rd quadrotor_ref',color='orange',marker='.',markersize=1,linewidth=1)
    # for k in range(horizon):
    #     quad  = Circle((Xq[2][0,k],Xq[2][1,k]),rq,color='blue',fill=False)
    #     ax3.add_patch(quad)
    # ax3.set_xlabel('x [m]')
    # ax3.set_ylabel('y [m]')
    # ax3.set_aspect('equal')
    # ax3.legend()
    # ax3.grid(True)
    # fig3.savefig('Planning_plots_multiagent_meta/quadrotor3_traj_'+str(i_train)+'_'+str(task_idx)+'.png',dpi=400)
    # plt.show()

    # fig4, ax4 = plt.subplots(figsize=(5,5),dpi=300)
    # obs1      = Circle((pob1[0,0],pob1[1,0]),ro,color='red',alpha=0.5)
    # obs2      = Circle((pob2[0,0],pob2[1,0]),ro,color='red',alpha=0.5)
    # ax4.add_patch(obs1)
    # ax4.add_patch(obs2)
    # ax4.plot(Xq[3][0,:],Xq[3][1,:],label='4th quadrotor',linewidth=1)
    # ax4.plot(scXq[3][0,:],scXq[3][1,:],label='4th quadrotor_safe copy',color='black',marker='.',markersize=1,linewidth=1)
    # ax4.plot(refXq[3][0,:],refXq[3][1,:],label='4th quadrotor_ref',color='orange',marker='.',markersize=1,linewidth=1)
    # for k in range(horizon):
    #     quad  = Circle((Xq[3][0,k],Xq[3][1,k]),rq,color='blue',fill=False)
    #     ax4.add_patch(quad)
    # ax4.set_xlabel('x [m]')
    # ax4.set_ylabel('y [m]')
    # ax4.set_aspect('equal')
    # ax4.legend()
    # ax4.grid(True)
    # fig4.savefig('Planning_plots_multiagent_meta/quadrotor4_traj_'+str(i_train)+'_'+str(task_idx)+'.png',dpi=400)
    # plt.show()

    # fig5, ax5 = plt.subplots(figsize=(5,5),dpi=300)
    # obs1      = Circle((pob1[0,0],pob1[1,0]),ro,color='red',alpha=0.5)
    # obs2      = Circle((pob2[0,0],pob2[1,0]),ro,color='red',alpha=0.5)
    # ax5.add_patch(obs1)
    # ax5.add_patch(obs2)
    # ax5.plot(Xq[4][0,:],Xq[4][1,:],label='5th quadrotor',linewidth=1)
    # ax5.plot(scXq[4][0,:],scXq[4][1,:],label='5th quadrotor_safe copy',color='black',marker='.',markersize=1,linewidth=1)
    # ax5.plot(refXq[4][0,:],refXq[4][1,:],label='5th quadrotor_ref',color='orange',marker='.',markersize=1,linewidth=1)
    # for k in range(horizon):
    #     quad  = Circle((Xq[4][0,k],Xq[4][1,k]),rq,color='blue',fill=False)
    #     ax5.add_patch(quad)
    # ax5.set_xlabel('x [m]')
    # ax5.set_ylabel('y [m]')
    # ax5.set_aspect('equal')
    # ax5.legend()
    # ax5.grid(True)
    # fig5.savefig('Planning_plots_multiagent_meta/quadrotor5_traj_'+str(i_train)+'_'+str(task_idx)+'.png',dpi=400)
    # plt.show()

    # fig6, ax6 = plt.subplots(figsize=(5,5),dpi=300)
    # obs1      = Circle((pob1[0,0],pob1[1,0]),ro,color='red',alpha=0.5)
    # obs2      = Circle((pob2[0,0],pob2[1,0]),ro,color='red',alpha=0.5)
    # ax6.add_patch(obs1)
    # ax6.add_patch(obs2)
    # ax6.plot(Xq[5][0,:],Xq[5][1,:],label='6th quadrotor',linewidth=1)
    # ax6.plot(scXq[5][0,:],scXq[5][1,:],label='6th quadrotor_safe copy',color='black',marker='.',markersize=1,linewidth=1)
    # ax6.plot(refXq[5][0,:],refXq[5][1,:],label='6th quadrotor_ref',color='orange',marker='.',markersize=1,linewidth=1)
    # for k in range(horizon):
    #     quad  = Circle((Xq[5][0,k],Xq[5][1,k]),rq,color='blue',fill=False)
    #     ax6.add_patch(quad)
    # ax6.set_xlabel('x [m]')
    # ax6.set_ylabel('y [m]')
    # ax6.set_aspect('equal')
    # ax6.legend()
    # ax6.grid(True)
    # fig6.savefig('Planning_plots_multiagent_meta/quadrotor6_traj_'+str(i_train)+'_'+str(task_idx)+'.png',dpi=400)
    # plt.show()

    fig7, ax7 = plt.subplots(figsize=(5,5),dpi=300)
    obs1      = Circle((pob1[0,0],pob1[1,0]),ro,color='red',alpha=0.5)
    obs2      = Circle((pob2[0,0],pob2[1,0]),ro,color='red',alpha=0.5)
    ax7.add_patch(obs1)
    ax7.add_patch(obs2)
    ax7.plot(Ref_pl[0,:],Ref_pl[1,:],label='Ref',linewidth=1,linestyle='--')
    ax7.plot(Pl[0,:],Pl[1,:],label='Planned',linewidth=1)
    ax7.plot(scPl[0,:],scPl[1,:],label='Planned_safe_copy',color='black',marker='.',markersize=1,linewidth=1)
    kt= 53
    for k in range(horizon):
        if k==2 or k==kt or k==98:
            #6 quadrotors
            quad1  = Circle((Xq[0][0,k],Xq[0][1,k]),rq,fill=False)
            ax7.add_patch(quad1)
            quad2  = Circle((Xq[1][0,k],Xq[1][1,k]),rq,fill=False)
            ax7.add_patch(quad2)
            quad3  = Circle((Xq[2][0,k],Xq[2][1,k]),rq,fill=False)
            ax7.add_patch(quad3)
            quad4  = Circle((Xq[3][0,k],Xq[3][1,k]),rq,fill=False)
            ax7.add_patch(quad4)
            quad5  = Circle((Xq[4][0,k],Xq[4][1,k]),rq,fill=False)
            ax7.add_patch(quad5)
            quad6  = Circle((Xq[5][0,k],Xq[5][1,k]),rq,fill=False)
            ax7.add_patch(quad6) 
            ax7.plot((Xq[0][0,k],Aq[0][0,k]),[Xq[0][1,k],Aq[0][1,k]],color='blue',linewidth=0.5)
            ax7.plot([Xq[1][0,k],Aq[1][0,k]],[Xq[1][1,k],Aq[1][1,k]],color='blue',linewidth=0.5)
            ax7.plot([Xq[2][0,k],Aq[2][0,k]],[Xq[2][1,k],Aq[2][1,k]],color='blue',linewidth=0.5)
            ax7.plot([Xq[3][0,k],Aq[3][0,k]],[Xq[3][1,k],Aq[3][1,k]],color='blue',linewidth=0.5)
            ax7.plot([Xq[4][0,k],Aq[4][0,k]],[Xq[4][1,k],Aq[4][1,k]],color='blue',linewidth=0.5)
            ax7.plot([Xq[5][0,k],Aq[5][0,k]],[Xq[5][1,k],Aq[5][1,k]],color='blue',linewidth=0.5)
            ax7.plot([Aq[0][0,k],Aq[1][0,k]],[Aq[0][1,k],Aq[1][1,k]],color='blue',linewidth=0.5)
            ax7.plot([Aq[1][0,k],Aq[2][0,k]],[Aq[1][1,k],Aq[2][1,k]],color='blue',linewidth=0.5)
            ax7.plot([Aq[2][0,k],Aq[3][0,k]],[Aq[2][1,k],Aq[3][1,k]],color='blue',linewidth=0.5)
            ax7.plot([Aq[3][0,k],Aq[4][0,k]],[Aq[3][1,k],Aq[4][1,k]],color='blue',linewidth=0.5)
            ax7.plot([Aq[4][0,k],Aq[5][0,k]],[Aq[4][1,k],Aq[5][1,k]],color='blue',linewidth=0.5)
            ax7.plot([Aq[5][0,k],Aq[0][0,k]],[Aq[5][1,k],Aq[0][1,k]],color='blue',linewidth=0.5)

    ax7.set_xlabel('x [m]')
    ax7.set_ylabel('y [m]')
    ax7.set_aspect('equal')
    ax7.legend()
    ax7.grid(True)
    fig7.savefig('Planning_plots_multiagent_meta/system_traj_quadrotor_num6_'+str(i_train)+'_'+str(task_idx)+'.png',dpi=400)
    plt.show()


    # plt.figure(8,figsize=(6,4),dpi=300)
    # plt.plot(Time,Tq[0,:],linewidth=1,label='1st cable')
    # plt.plot(Time,Tq[1,:],linewidth=1,label='2nd cable')
    # plt.plot(Time,Tq[2,:],linewidth=1,label='3rd cable')
    # plt.plot(Time,Tq[3,:],linewidth=1,label='4th cable')
    # plt.plot(Time,Tq[4,:],linewidth=1,label='5th cable')
    # plt.plot(Time,Tq[5,:],linewidth=1,label='6th cable')
    # plt.legend()
    # plt.xlabel('Time [s]')
    # plt.ylabel('MPC tension force [N]')
    # plt.grid()
    # plt.savefig('Planning_plots_multiagent_meta/cable_MPC_tensions_6_'+str(i_train)+'_'+str(task_idx)+'.png',dpi=400)
    # plt.show()

    # plt.figure(10,figsize=(6,4),dpi=300)
    # plt.plot(Time,Eulerl[0,:],linewidth=1,label='roll')
    # plt.plot(Time,Eulerl[1,:],linewidth=1,label='pitch')
    # plt.plot(Time,Eulerl[2,:],linewidth=1,label='yaw')
    # plt.legend()
    # plt.xlabel('Time [s]')
    # plt.ylabel('Euler angle [deg]')
    # plt.grid()
    # plt.savefig('Planning_plots_multiagent_meta/euler_6_'+str(i_train)+'_'+str(task_idx)+'.png',dpi=400)
    # plt.show()

"""---------------------------------Main function-----------------------------"""
if mode =="t":
    # avg_loss = 10
    # k_train  = 1
    # while avg_loss>3 and k_train<=5:
    #     avg_loss = train(m0,v0,lr0,tunable_para0)
    #     print('k_train=',k_train,'avg_loss=',avg_loss)
    #     k_train += 1
    
    avg_loss = train(m0,v0,lr0,lr_nn,tunable_para0)
else:
    loss_train = np.load('trained_data_multiagent_meta/loss_train.npy')
    evaluate(len(loss_train)-1,1)
    # evaluate(0,1)
    # evaluate(1)