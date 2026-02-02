
"""
Main function of the load planner (Tension Dynamic Allocation)
------------------------------------------------------
1st version, Dr. Wang Bingheng, 07-Mar-2024
Modified: Fully switched to JAX-based DDP for both Load and Cable subproblems.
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

# 用来导入Net的代码
import sys
from pathlib import Path
PROJECT_ROOT = Path("/home/flora/code/Learning_to_Coordinate_1-main").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from Neural_network import Net

# 引入 JAX
import jax
import jax.numpy as jnp

def to_f32_jnp(x):
    """把 numpy/列表/torch.Tensor 统一成 jax.numpy float32"""
    import numpy as _np
    if hasattr(x, "detach"):   
        x = x.detach().cpu().numpy()
    x = _np.asarray(x, dtype=_np.float32)
    return jnp.asarray(x, dtype=jnp.float32)

print("=============================================")
print("Main code for training or evaluating Automultilift")
print("Please choose mode")
mode = input("enter 't' or 'e' without the quotation mark:")
if mode =='t':
    print("Please choose weight_mode")
    weight_mode = input("enter 'n' or 'f' without the quotation mark:")
print("=============================================")

"""--------------------------------------Load Environment---------------------------------------"""
sysm_para = np.array([3, 0.25, 0.25,0.25,0.25, 0,0.001,0, 6, 1.25, 0.125, 0.5, 1]) 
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
nxl       = sysm.nxl # 13
nul       = sysm.nul # 6
nxi       = sysm.nxi # 8
nui       = sysm.nui # 4

"""--------------------------------------Define Planner---------------------------------------"""
horizon   = 100
pob1, pob2 = np.array([[1.5,1.3]]).T, np.array([[0.4,2.9]]).T  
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
MPC_load.ADMM_SubP2_Init()
MPC_load.ADMM_SubP2_N_Init()
MPC_load.Load_derivatives_DDP_ADMM()
MPC_load.Cable_derivatives_DDP_ADMM()
MPC_load.system_derivatives_SubP2_ADMM_k()
MPC_load.system_derivatives_SubP2_ADMM_N()
MPC_load.system_derivatives_SubP3_ADMM()

npl       = MPC_load.npl
npi       = MPC_load.npi
npauto    = MPC_load.n_Pauto

D_inl, D_h1l, D_h2l, D_outl = 2, 16, 32, MPC_load.npl 

def convert_nn_l(y):
    y = np.asarray(y)
    if y.ndim == 1:            
        return y[None, :]      
    elif y.ndim == 2 and y.shape[0] == 1:
        return y               
    else:
        raise ValueError(f"nn_l output unexpected shape {y.shape}")

D_ini, D_h1i, D_h2i, D_outi = 2, 10, 20, MPC_load.npi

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
lr0       = 0.25 
lr_nn     = lr0 
coefficient = 1e2 
epsilon   = 1e-8
m0        = np.zeros(MPC_load.n_Pauto)
v0        = np.zeros(MPC_load.n_Pauto)
beta1     = 0.95 
beta2     = 0.999 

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
ref_xc = [np.zeros((horizon+1)*nxi) for _ in range(nq)]
for k in range(horizon):
    Time  += [time]
    ref_xl, ref_ul, ref_p, ref_xq, ref_uq = sysm.minisnap_load_circle(Coeffx,Coeffy,Coeffz,time)
    Ref_xl[k*nxl:(k+1)*nxl] = ref_xl
    Ref_ul[k*nul:(k+1)*nul] = ref_ul
    Ref_pl[:,k:k+1] = ref_p
    time += dt

ref_xl, ref_ul, ref_p, ref_xq, ref_uq = sysm.minisnap_load_circle(Coeffx,Coeffy,Coeffz,time)
for i in range(nq):
    ref_xc[i][horizon*nxi:(horizon+1)*nxi]=ref_xq[i*nxi:(i+1)*nxi]
Ref_xl[horizon*nxl:(horizon+1)*nxl] = ref_xl
Ref_pl[:,horizon:horizon+1] = ref_p

# initial palyload's state 
x0         = np.random.normal(0,0.01)
y0         = np.random.normal(0,0.01)
z0         = np.random.normal(0.5,0.01) 
pl         = np.array([[x0,y0,z0]]).T 
vl         = np.reshape(np.random.normal(0,0.01,3),(3,1)) 
Eulerl     = np.clip(np.reshape(np.random.normal(0,0.01,3),(3,1)),-1/57.3,1/57.3)
Rl0        = sysm.dir_cosine(Eulerl)
r          = Rot.from_matrix(Rl0)  
ql0        = r.as_quat() 
ql         = np.array([[ql0[3], ql0[0], ql0[1], ql0[2]]]).T
wl         = np.reshape(np.random.normal(0,0.01,3),(3,1))
xl_init    = np.reshape(np.vstack((pl,vl,ql,wl)),nxl)
np.save('trained_data_multiagent_meta/xl_init',xl_init)

# initial cables' states
alpha  = 2*np.pi/nq
beta   = np.random.normal(1/2*np.pi,0.01) 
d_quad = (rl+cl0*math.cos(beta))*alpha
while d_quad<(2*rq+0.125):
    beta  -= 0.01
    d_quad = (rl+cl0*math.cos(beta))*alpha

tunable_para0 = np.random.normal(0,0.2,npauto) # initialization

def train(m0,v0,lr0,lr_nn,tunable_para0):
    if not os.path.exists("trained_data_multiagent_meta"):
        os.makedirs("trained_data_multiagent_meta")
    tunable_para = tunable_para0
    i_iter = 1
    loss_max   = 10
    i_max      = 100
    delta_loss = 1e2
    loss0      = 1e2
    epi        = 1e-1
    xl_train   = []
    Kfbl_train = []
    scxl_train = []
    xc_train   = []
    uc_train   = []
    scxc_train = []
    loss_train = []
    iter_train = []
    start_time1= TM.time()
    v          = v0
    m          = m0

    PATHl_init = "trained_data_multiagent_meta/initial_nn_l_params.pkl"
    PATHi_init = "trained_data_multiagent_meta/initial_nn_i_params.pkl"

    nn_l = Net(D_inl, D_h1l, D_h2l, D_outl, use_spectral_norm=True, seed=0)
    nn_i = Net(D_ini, D_h1i, D_h2i, D_outi, use_spectral_norm=True, seed=0)

    # 保存初始参数
    with open(PATHl_init, "wb") as f:
        pickle.dump(nn_l.params, f)
    with open(PATHi_init, "wb") as f:
        pickle.dump(nn_i.params, f)

    trainer_l = nn_l.make_trainer(lr=lr_nn, weight_decay=1e-4, betas=(beta1, beta2),)
    trainer_i = nn_i.make_trainer(lr=lr_nn, weight_decay=1e-4, betas=(beta1, beta2),)

    pl_min     = Grad_Solver.p_min   
    pi_min     = Grad_Solver.p_min   
    p_min      = Grad_Solver.p_min   
    norm_dldw  = 0.0                 
    avg_loss   = 500.0               

    #1.移出实例化，防止重复编译
    print("Initializing Planner & Gradient Solver (Compiling JAX functions)...")
    # 1. 使用全局 sysm_para 初始化 MPC，确保只编译一次
    MPC_load_task = Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd.MPC_Planner(sysm_para, dt, horizon)
    # 创建一个临时的动力学模型，用于提取符号变量
    sysm_init = Dynamics_load_cable_autotuning_2nd.multilift_model(sysm_para, dt)
    sysm_init.model()
    
    # 执行 MPC 的所有 Set 函数来初始化内部变量
    MPC_load_task.SetStateVariables(sysm_init.xl, sysm_init.xi)
    MPC_load_task.SetCtrlVariables(sysm_init.ul, sysm_init.ui)
    MPC_load_task.SetDyns(sysm_init.model_l, sysm_init.model_i)
    MPC_load_task.SetWeightPara()
    MPC_load_task.SetPayloadCostDyn()
    MPC_load_task.SetCableCostDyn()
    MPC_load_task.SetConstriants(pob1, pob2)
    MPC_load_task.SetADMMSubP2_SoftCost_k()
    MPC_load_task.SetADMMSubP2_SoftCost_N()
    MPC_load_task.ADMM_SubP2_Init()
    MPC_load_task.ADMM_SubP2_N_Init()
    MPC_load_task.Load_derivatives_DDP_ADMM()
    MPC_load_task.Cable_derivatives_DDP_ADMM()
    MPC_load_task.system_derivatives_SubP2_ADMM_k()
    MPC_load_task.system_derivatives_SubP2_ADMM_N()
    MPC_load_task.system_derivatives_SubP3_ADMM()
    # -----------------------------------------------------------
    # 2. 初始化 Gradient Solver (依赖 MPC 的成员变量)
    Grad_Solver_task = Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd.Gradient_Solver(
        sysm_para, horizon, 
        MPC_load_task.xl, MPC_load_task.ul, 
        MPC_load_task.scxl, MPC_load_task.scul, 
        MPC_load_task.xi, MPC_load_task.ui, 
        MPC_load_task.scxi, MPC_load_task.scui, 
        MPC_load_task.P_auto, MPC_load_task.para_l, MPC_load_task.para_i
    )
    print("Initialization Done.")


    while delta_loss>epi and i_iter<=i_max:
        task_loss  = 0
        task_grad  = 0
        task_loss_nnl = 0
        task_loss_nni = 0
        xl_task    = []
        Kfbl_task  = []
        scxl_task  = []
        xc_task    = []
        uc_task    = []
        scxc_task  = []
        
        for task_idx in range(num_task):
            sysm_para_task = sysm_para.copy()
            sysm_para_task[5:7] = rg_task[task_idx]
            sysm_task      = Dynamics_load_cable_autotuning_2nd.multilift_model(sysm_para_task,dt)
            sysm_task.model()
            """--------------------------------------Redefine Planner---------------------------------------"""
            
            # MPC_load_task  = Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd.MPC_Planner(sysm_para_task,dt,horizon)
            MPC_load_task.rg = np.reshape(sysm_para_task[5:8], (3, 1))
            MPC_load_task.SetStateVariables(sysm_task.xl,sysm_task.xi)
            MPC_load_task.SetCtrlVariables(sysm_task.ul,sysm_task.ui)
            MPC_load_task.SetDyns(sysm_task.model_l,sysm_task.model_i)
            MPC_load_task.SetWeightPara()
            MPC_load_task.SetPayloadCostDyn()
            MPC_load_task.SetCableCostDyn()
            MPC_load_task.SetConstriants(pob1,pob2)
            MPC_load_task.SetADMMSubP2_SoftCost_k()
            MPC_load_task.SetADMMSubP2_SoftCost_N()
            MPC_load_task.ADMM_SubP2_Init()
            MPC_load_task.ADMM_SubP2_N_Init()
            MPC_load_task.Load_derivatives_DDP_ADMM()
            MPC_load_task.Cable_derivatives_DDP_ADMM()
            MPC_load_task.system_derivatives_SubP2_ADMM_k()
            MPC_load_task.system_derivatives_SubP2_ADMM_N()
            MPC_load_task.system_derivatives_SubP3_ADMM()
            
            """--------------------------------------Redefine Gradient Solver---------------------------------------"""
            # Grad_Solver_task   = Kinodynamic_Planning_ADMM_quaternion_DDP_autotuning_2nd.Gradient_Solver(sysm_para_task, horizon, MPC_load_task.xl, MPC_load_task.ul, 
            #                                                                                          MPC_load_task.scxl, MPC_load_task.scul, MPC_load_task.xi, MPC_load_task.ui, MPC_load_task.scxi, MPC_load_task.scui, MPC_load_task.P_auto, MPC_load_task.para_l, MPC_load_task.para_i)
            if hasattr(Grad_Solver_task, 'sysm_para'):
                Grad_Solver_task.sysm_para = sysm_para_task
            # --- Load Reference ---
            Ref_xl = np.zeros(nxl*(horizon+1))
            Ref_ul = np.zeros(nul*horizon)
            Ref_pl = np.zeros((3,horizon+1))
            Time   = []
            time   = 0
            DI     = np.load('Planning_plots_meta/cable_direction_'+str(task_idx)+'.npy')
            TI     = np.load('Planning_plots_meta/tension_magnitude_'+str(task_idx)+'.npy')
            ref_xc = [np.zeros((horizon+1)*nxi) for _ in range(nq)]
            for k in range(horizon):
                Time  += [time]
                ref_xl, ref_ul, ref_p, ref_xq, ref_uq = sysm_task.minisnap_load_circle(Coeffx,Coeffy,Coeffz,time)
                Ref_xl[k*nxl:(k+1)*nxl] = ref_xl
                Ref_ul[k*nul:(k+1)*nul] = ref_ul
                Ref_pl[:,k:k+1] = ref_p
                time += dt
                for i in range(nq):
                    ref_di_k = np.reshape(DI[i][:,k],(3,1))
                    ref_wi = np.zeros((3,1))
                    ref_ti_k = np.reshape(TI[i,k],(1,1))
                    ref_dti_k= np.zeros((1,1))
                    ref_xi_k = np.reshape(np.vstack((ref_di_k,ref_wi,ref_ti_k,ref_dti_k)),nxi)
                    ref_xc[i][k*nxi:(k+1)*nxi] = ref_xi_k
            ref_xl, ref_ul, ref_p, ref_xq, ref_uq = sysm_task.minisnap_load_circle(Coeffx,Coeffy,Coeffz,time)
            for i in range(nq):
                ref_xc[i][horizon*nxi:(horizon+1)*nxi]=ref_xq[i*nxi:(i+1)*nxi]
            Ref_xl[horizon*nxl:(horizon+1)*nxl] = ref_xl
            Ref_pl[:,horizon:horizon+1] = ref_p
            xq_init = np.zeros(nq*nxi) 
            for j in range(nq):
                di_init   = np.array([[math.cos(beta)*math.cos(j*alpha),math.cos(beta)*math.sin(j*alpha),math.sin(beta)]]).T 
                wi_init   = np.zeros((3,1))
                ti_init   = np.array([[TI[j,0]]])
                dti_init  = np.zeros((1,1))
                xi_init   = np.reshape(np.vstack((di_init,wi_init,ti_init,dti_init)),nxi)
                xq_init[j*nxi:(j+1)*nxi] = xi_init
            
            # --- Init Trajectories for ADMM ---
            scxl_traj_tp = np.zeros(((horizon+1)*nxl))
            scul_traj_tp = Ref_ul
            # 使用 model_l_fn 初始化 guess
            for k in range(horizon):
                scxl_traj_tp[k*nxl:(k+1)*nxl] = np.reshape(MPC_load_task.model_l_fn(xl0=scxl_traj_tp[k*nxl:(k+1)*nxl],ul0=Ref_ul[k*nul:(k+1)*nul])['mdynlf'].full(),nxl)
            scxl_traj_tp[horizon*nxl:(horizon+1)*nxl] = Ref_xl[horizon*nxl:(horizon+1)*nxl]
            
            scxc_traj_tp = [np.zeros((horizon+1)*nxi) for _ in range(int(nq))]
            scuc_traj_tp = [np.zeros(horizon*nui)  for _ in range(int(nq))]
            for i in range(int(nq)):
                ref_ui = ref_uq[i*nui:(i+1)*nui]
                for k in range(horizon):
                    scxc_traj_tp[i][k*nxi:(k+1)*nxi] = np.reshape(MPC_load_task.model_i_fn(xi0=scxc_traj_tp[i][k*nxi:(k+1)*nxi],ui0=ref_ui)['mdynif'].full(),nxi)
                    scuc_traj_tp[i][k*nui:(k+1)*nui] = ref_ui
                scxc_traj_tp[i][horizon*nxi:(horizon+1)*nxi] = ref_xc[i][horizon*nxi:(horizon+1)*nxi]
            
            scxL_traj_tp = np.zeros(((horizon+1)*nxl)) 
            scuL_traj_tp = np.zeros((horizon*nul)) 
            scxC_traj_tp = [np.zeros(((horizon+1)*nxi)) for _ in range(int(nq))] 
            scuC_traj_tp = [np.zeros(horizon*nui)  for _ in range(int(nq))]

            # --- 参数生成 ---
            if weight_mode == 'n':
                nn_input_vec = (coefficient * rg_task[task_idx]).astype(np.float32).reshape(2,)
                nn_l_raw          = nn_l.forward(nn_input_vec)
                nn_l_output_task  = convert_nn_l(nn_l_raw)
                nn_i_raw          = nn_i.forward(nn_input_vec)
                nn_i_output_task  = convert_nn_i(nn_i_raw)
                P_weight1 = Grad_Solver_task.Set_Parameters_nn_l(nn_l_output_task, pl_min)
                P_weight2 = Grad_Solver_task.Set_Parameters_nn_i(nn_i_output_task, pi_min)
                
                print('iter_train=',i_iter,'task_idx=',task_idx,'pl_min=',pl_min,'pi_min=',pi_min)
                np.save('trained_data_multiagent_meta/pl_min',pl_min)
                np.save('trained_data_multiagent_meta/pi_min',pi_min)
            else:
                if norm_dldw>=loss_max:
                    p_min  = np.clip(p_min+1e-3,Grad_Solver.p_min,1e-1)
                weight     = Grad_Solver_task.Set_Parameters(tunable_para,p_min)
                P_weight1  = weight[0:npl]
                P_weight2  = weight[npl:npauto]
                print('iter_train=',i_iter,'task_idx=',task_idx,'p_min=',p_min)
                np.save('trained_data_multiagent_meta/p_min',p_min)

            print('iter_train=',i_iter,'task_idx=',task_idx,'Ql=',P_weight1[0:nxl],'QlN=',P_weight1[nxl:2*nxl],'Rl=',P_weight1[2*nxl:2*nxl+nul],'p=',P_weight1[-1],'lr_nn=',lr_nn)
            print('iter_train=',i_iter,'task_idx=',task_idx,'Qi=',P_weight2[0:nxi],'QiN=',P_weight2[nxi:2*nxi],'Ri=',P_weight2[2*nxi:2*nxi+nui],'pi=',P_weight2[-1])
            
            # ================= Unrolled ADMM Loop with JAX =================
            Opt_Sol1_l = []
            Opt_Sol1_cddp = []
            Opt_Sol1_c = []
            Opt_Sol2   = []
            Opt_Sol3   = []
            
            # ADMM 迭代次数
            max_iter_ADMM = 2 
            
            for i_ADMM in range(max_iter_ADMM):
                start_time = TM.time()
                
                # --- [STEP 1.1] Subproblem 1: Load (JAX) ---
                # 构造 Load 参数向量
                # 顺序: [xl_init, Ref_xl, Ref_ul, scxl, scxL, scul, scuL, weights]
                Paral_arr = np.concatenate((xl_init, Ref_xl, Ref_ul, 
                                            scxl_traj_tp, scxL_traj_tp, 
                                            scul_traj_tp, scuL_traj_tp, 
                                            P_weight1))
                # 调用 JAX 版 Load Planner
                # [修正 1] 不要用 _ 丢弃第二个返回值，它包含了 Quu_inv 等导数矩阵
                opt_sol_l_batch, opt_sol_l_extra = MPC_load_task.MPC_Load_DDP_Planning_SubP1([Paral_arr])
                
                # 提取结果并转为 NumPy
                xl_traj = np.array(opt_sol_l_batch['xl_traj'][0]) # [N+1, 13]
                ul_traj = np.array(opt_sol_l_batch['ul_traj'][0]) # [N, 6]
                
                # 获取反馈增益 K_FB
                if 'Ks' in opt_sol_l_batch:
                     K_FB_l = np.array(opt_sol_l_batch['Ks'][0])
                else:
                     K_FB_l = np.array(opt_sol_l_extra[0]['K_FB'])

                if K_FB_l.shape != (horizon, nul, nxl): 
                     K_FB_l = np.zeros((horizon, nul, nxl))

                # [修正 2] 提取 Load 的导数信息 (因为 Batch=1, 所以取 [0])
                derivs_l = opt_sol_l_extra[0]

                # 构造 opt_sol_l 字典，必须包含 Quu_inv 等键值
                opt_sol_l = {
                    'xl_traj': xl_traj,
                    'ul_traj': ul_traj,
                    'K_FB':    K_FB_l,
                    'Quu_inv': derivs_l['Quu_inv'],  # <--- 修复 KeyError 的关键
                    'Qxu':     derivs_l['Qxu'],
                    'Fx':      derivs_l['Fx'],
                    'Fu':      derivs_l['Fu']
                }



                # # 调用 JAX 版 Load Planner
                # opt_sol_l_batch, _ = MPC_load_task.MPC_Load_DDP_Planning_SubP1([Paral_arr])
                
                # # 提取结果并转为 NumPy
                # xl_traj = np.array(opt_sol_l_batch['xl_traj'][0]) # [N+1, 13]
                # ul_traj = np.array(opt_sol_l_batch['ul_traj'][0]) # [N, 6]
                
                # # 构造 opt_sol_l 字典
                # # 尝试获取 K_FB，如果未返回则填充零矩阵
                # K_FB_l = np.array(opt_sol_l_batch.get('Ks', [np.zeros((horizon, nul, nxl))])[0])
                # if K_FB_l.shape != (horizon, nul, nxl): # 简单维度检查
                #      K_FB_l = np.zeros((horizon, nul, nxl))

                # opt_sol_l = {
                #     'xl_traj': xl_traj,
                #     'ul_traj': ul_traj,
                #     'K_FB': K_FB_l
                # }
                
                # 展平用于 ADMM 交换
                xl_traj_tp = np.reshape(xl_traj, (horizon+1)*nxl)
                ul_traj_tp = np.reshape(ul_traj, horizon*nul)
                
                # --- [STEP 1.2] Subproblem 1: Cable (JAX Batch) ---
                ParaC = []
                for i in range(nq):
                    # 构造每个无人机的参数包:
                    # [xi_fb(8), ref_xi(N*8), ref_ui(4), scxi, scxI, scui, scuI, weights]
                    # ref_ui 是单步参考 (nui=4)
                    xi_fb = xq_init[i*nxi:(i+1)*nxi]
                    ref_xi = ref_xc[i]
                    ref_ui = ref_uq[i*nui:(i+1)*nui] 
                    scxi = scxc_traj_tp[i]
                    scxI = scxC_traj_tp[i]
                    scui = scuc_traj_tp[i]
                    scuI = scuC_traj_tp[i]
                    
                    parai = np.concatenate([xi_fb, ref_xi, ref_ui, scxi, scxI, scui, scuI, P_weight2])
                    ParaC.append(parai)
                
                # JAX 并行求解
                opt_solc_jax, OPt_sol_c_raw = MPC_load_task.MPC_Cable_DDP_Planning_SubP1(ParaC)
                
                # 转换结果
                xc_traj_list = [np.array(t) for t in opt_solc_jax['xc_traj']] # list of [N+1, 8]
                uc_traj_list = [np.array(t) for t in opt_solc_jax['uc_traj']] # list of [N, 4]
                
                # 构造符合格式的输出
                opt_solc_combined = {
                    'xc_traj': xc_traj_list,
                    'uc_traj': uc_traj_list
                }
                
                # --- [STEP 2] Subproblem 2 (Static Consensus) ---
                # 数据重构
                xc_traj_tp2 = np.zeros((horizon+1)*int(nq)*nxi)
                uc_traj_tp2 = np.zeros(horizon*int(nq)*nui)
                for k in range(horizon):
                    xc_traj_k = np.zeros(int(nq)*nxi)
                    uc_traj_k = np.zeros(int(nq)*nui)
                    for i in range(int(nq)):
                        xc_traj_k[i*nxi:(i+1)*nxi] = xc_traj_list[i][k,:]
                        uc_traj_k[i*nui:(i+1)*nui] = uc_traj_list[i][k,:]
                    xc_traj_tp2[k*int(nq)*nxi:(k+1)*int(nq)*nxi] = xc_traj_k
                    uc_traj_tp2[k*int(nq)*nui:(k+1)*int(nq)*nui] = uc_traj_k
                xc_traj_N = np.zeros(int(nq)*nxi)
                for i in range(int(nq)):
                    xc_traj_N[i*nxi:(i+1)*nxi] = xc_traj_list[i][horizon,:]
                xc_traj_tp2[horizon*int(nq)*nxi:(horizon+1)*int(nq)*nxi] = xc_traj_N
                
                scxC_traj_tp2 = np.zeros((horizon+1)*int(nq)*nxi)
                ref_xc_tp2    = np.zeros((horizon+1)*int(nq)*nxi)
                scuC_traj_tp2 = np.zeros(horizon*int(nq)*nui)
                for k in range(horizon):
                    scxC_traj_k = np.zeros(int(nq)*nxi)
                    ref_xc_k    = np.zeros(int(nq)*nxi)
                    scuC_traj_k = np.zeros(int(nq)*nui)
                    for i in range(int(nq)):
                        scxC_traj_k[i*nxi:(i+1)*nxi] = scxC_traj_tp[i][k*nxi:(k+1)*nxi]
                        ref_xc_k[i*nxi:(i+1)*nxi]    = ref_xc[i][k*nxi:(k+1)*nxi]
                        scuC_traj_k[i*nui:(i+1)*nui] = scuC_traj_tp[i][k*nui:(k+1)*nui]
                    scxC_traj_tp2[k*int(nq)*nxi:(k+1)*int(nq)*nxi] = scxC_traj_k
                    ref_xc_tp2[k*int(nq)*nxi:(k+1)*int(nq)*nxi]    = ref_xc_k
                    scuC_traj_tp2[k*int(nq)*nui:(k+1)*int(nq)*nui] = scuC_traj_k
                scxC_traj_N = np.zeros(int(nq)*nxi)
                ref_xc_N    = np.zeros(int(nq)*nxi)
                for i in range(int(nq)):
                    scxC_traj_N[i*nxi:(i+1)*nxi] = scxC_traj_tp[i][horizon*nxi:(horizon+1)*nxi]
                    ref_xc_N[i*nxi:(i+1)*nxi]    = ref_xc[i][horizon*nxi:(horizon+1)*nxi]
                scxC_traj_tp2[horizon*int(nq)*nxi:(horizon+1)*int(nq)*nxi] = scxC_traj_N
                ref_xc_tp2[horizon*int(nq)*nxi:(horizon+1)*int(nq)*nxi]    = ref_xc_N

                Para2_cable = np.concatenate((Ref_xl, Ref_ul))
                Para2_cable = np.concatenate((Para2_cable, ref_xc_tp2))
                Para2_cable = np.concatenate((Para2_cable, ref_uq))
                Para2_cable = np.concatenate((Para2_cable, xl_traj_tp))
                Para2_cable = np.concatenate((Para2_cable, scxL_traj_tp))
                Para2_cable = np.concatenate((Para2_cable, ul_traj_tp))
                Para2_cable = np.concatenate((Para2_cable, scuL_traj_tp))
                Para2_cable = np.concatenate((Para2_cable, xc_traj_tp2))
                Para2_cable = np.concatenate((Para2_cable, scxC_traj_tp2))
                Para2_cable = np.concatenate((Para2_cable, uc_traj_tp2))
                Para2_cable = np.concatenate((Para2_cable, scuC_traj_tp2))
                Para2_cable = np.concatenate((Para2_cable, [P_weight1[-1], P_weight2[-1]]))
                
                # ADMM SubP2 仍使用原 CasADi 函数（因为涉及代数方程求解）
                opt_sol2 = MPC_load_task.ADMM_SubP2(Para2_cable)
                
                scxl_traj = opt_sol2['scxl_traj']
                scul_traj = opt_sol2['scul_traj']
                scxc_traj = opt_sol2['scxc_traj']
                scuc_traj = opt_sol2['scuc_traj']
                
                # --- [STEP 3] Subproblem 3 (Multiplier Update) ---
                opt_sol3 = MPC_load_task.ADMM_SubP3(
                    xl_traj, scxl_traj, scxL_traj_tp.reshape(horizon+1,nxl),
                    ul_traj, scul_traj, scuL_traj_tp.reshape(horizon,nul),
                    xc_traj_list, scxc_traj,
                    [scxC_traj_tp[i].reshape(horizon+1,nxi) for i in range(nq)],
                    uc_traj_list, scuc_traj,
                    [scuC_traj_tp[i].reshape(horizon,nui) for i in range(nq)],
                    P_weight1[-1], P_weight2[-1]
                )
                
                scxL_traj = opt_sol3['scxL_traj_new']
                scuL_traj = opt_sol3['scuL_traj_new']
                scxC_traj = opt_sol3['scxC_traj_new']
                scuC_traj = opt_sol3['scuC_traj_new']
                
                # 更新下一次迭代变量
                scxl_traj_tp = np.reshape(scxl_traj,(horizon+1)*nxl)
                scul_traj_tp = np.reshape(scul_traj,horizon*nul)
                scxL_traj_tp = np.reshape(scxL_traj,(horizon+1)*nxl)
                scuL_traj_tp = np.reshape(scuL_traj,horizon*nul)
                for i in range(nq):
                    scxc_traj_tp[i] = np.reshape(scxc_traj[i],(horizon+1)*nxi)
                    scuc_traj_tp[i] = np.reshape(scuc_traj[i],horizon*nui)
                    scxC_traj_tp[i] = np.reshape(scxC_traj[i],(horizon+1)*nxi)
                    scuC_traj_tp[i] = np.reshape(scuC_traj[i],horizon*nui)

                # 记录历史
                Opt_Sol1_l.append(opt_sol_l)
                Opt_Sol1_cddp.append(OPt_sol_c_raw) 
                Opt_Sol1_c.append(opt_solc_combined)
                Opt_Sol2.append(opt_sol2)
                Opt_Sol3.append(opt_sol3)
                
                mpctime = (TM.time() - start_time)*1000
                print(f"ADMM iter {i_ADMM}: {mpctime:.2f} ms")

            # ================= Backward Pass (Gradient) =================
            start_time = TM.time()
            
            # 使用列表封装单任务结果，以适配接口
            Grad_Out1l, Grad_Out1c, Grad_Out2, Grad_Out3 = MPC_load_task.ADMM_Gradient_Solver(
                Opt_Sol1_l, Opt_Sol1_cddp, Opt_Sol1_c, Opt_Sol2, Opt_Sol3, 
                Ref_xl, Ref_ul, ref_xc, ref_uq, P_weight1, P_weight2
            )
            gradtime    = (TM.time() - start_time)*1000
            print("backward:--- %s ms ---" % format(gradtime,'.2f'))
            
            dldw, loss  = Grad_Solver.ChainRule(
                Opt_Sol1_l, Opt_Sol1_c, Opt_Sol2, Ref_xl, ref_xc, Grad_Out1l, Grad_Out1c, Grad_Out2
            )
            task_loss  += loss[0]
            
            # Logging (using last iter)
            xl_task.append(opt_sol_l['xl_traj'])
            Kfbl_task.append(opt_sol_l['K_FB'])
            scxl_task.append(opt_sol2['scxl_traj'])
            xc_task.append(opt_solc_combined['xc_traj'])
            uc_task.append(opt_solc_combined['uc_traj'])
            scxc_task.append(opt_sol2['scxc_traj'])

            norm_dldw = LA.norm(dldw)
            if norm_dldw >= loss_max:
                dldw = dldw/norm_dldw * loss_max
            
            if weight_mode == 'n':
                if norm_dldw >= loss_max:
                    pl_min = np.clip(pl_min + 1e-3, Grad_Solver.p_min, 1e-1)
                    pi_min = np.clip(pi_min + 1e-3, Grad_Solver.p_min, 1e-1)
                
                dldwl = np.reshape(dldw[0, 0:npl], (1, npl))
                dldwi = np.reshape(dldw[0, npl:npauto], (1, npi))
                
                dwdpl = Grad_Solver_task.ChainRule_Gradient_nn_l(nn_l_output_task, pl_min)
                dwdpi = Grad_Solver_task.ChainRule_Gradient_nn_i(nn_i_output_task, pi_min)
                
                dldpl = (dldwl @ dwdpl).reshape(1, npl).astype(np.float32)
                dldpi = (dldwi @ dwdpi).reshape(1, npi).astype(np.float32)
                
                loss_l_val = trainer_l(nn_input_vec, dldpl)
                loss_i_val = trainer_i(nn_input_vec, dldpi)
                
                task_loss_nnl += loss_l_val
                task_loss_nni += loss_i_val
                
                dldpl_flat = np.reshape(dldpl, npl)
                dldpi_flat = np.reshape(dldpi, npi)
                dldp       = np.append(dldpl_flat, dldpi_flat)
                task_grad += dldp
            else:
                if norm_dldw >= loss_max:
                    p_min  = np.clip(p_min + 1e-3, Grad_Solver.p_min, 1e-1)
                dwdp        = Grad_Solver_task.ChainRule_Gradient(tunable_para,p_min)
                dldp        = np.reshape(dldw@dwdp,npauto)
                task_grad  += dldp

        # End of task loop
        avg_loss    = task_loss/num_task
        loss_train.append(avg_loss)
        xl_train.append(xl_task)
        Kfbl_train.append(Kfbl_task)
        scxl_train.append(scxl_task)
        xc_train.append(xc_task)
        uc_train.append(uc_task)
        scxc_train.append(scxc_task)
        iter_train.append(i_iter)
        print('iter_train=',i_iter,'loss=',avg_loss)
        
        if weight_mode == 'f':
            avg_grad = task_grad/num_task
            for k in range(int(npauto)):
                m[k]    = beta1*m[k] + (1-beta1)*avg_grad[k]
                m_hat   = m[k]/(1-beta1**i_iter)
                v[k]    = beta2*v[k] + (1-beta2)*avg_grad[k]**2
                v_hat   = v[k]/(1-beta2**i_iter)
                lr      = lr0/(np.sqrt(v_hat+epsilon))
                tunable_para[k] = tunable_para[k] - lr*m_hat

        if i_iter==1:
            epi = 1e-5*avg_loss
        if i_iter>2:
            delta_loss = abs(avg_loss-loss0)
        loss0 = avg_loss
        i_iter += 1

    traintime    = (TM.time() - start_time1)
    print("train:--- %s s ---" % format(traintime,'.2f'))
    
    # Save results
    np.save('trained_data_multiagent_meta/tunable_para_trained',tunable_para)
    np.save('trained_data_multiagent_meta/loss_train',loss_train)
    np.save('trained_data_multiagent_meta/xl_train',xl_train)
    np.save('trained_data_multiagent_meta/scxl_train',scxl_train)
    np.save('trained_data_multiagent_meta/xc_train',xc_train)
    np.save('trained_data_multiagent_meta/uc_train',uc_train)
    np.save('trained_data_multiagent_meta/scxc_train',scxc_train)
    np.save('trained_data_multiagent_meta/train_num',iter_train)

    plt.figure(1,figsize=(6,4),dpi=400)
    plt.plot(loss_train, linewidth=1.5)
    plt.xlabel('Training episodes')
    plt.ylabel('Loss')
    plt.grid()
    plt.savefig('trained_data_multiagent_meta/loss_train.png',dpi=300)
    plt.show()

    return avg_loss

def evaluate(i_train,task_idx):
    pass 

if mode =="t":
    avg_loss = train(m0,v0,lr0,lr_nn,tunable_para0)
else:
    loss_train = np.load('trained_data_multiagent_meta/loss_train.npy')
    evaluate(len(loss_train)-1,1)