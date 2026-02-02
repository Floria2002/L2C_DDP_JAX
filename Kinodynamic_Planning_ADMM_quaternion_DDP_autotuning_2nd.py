from casadi import *
import numpy as np
from numpy import linalg as LA
import math
from scipy.spatial.transform import Rotation as Rot
from scipy import linalg as sLA
from scipy.linalg import null_space
import time as TM


import jax
import jax.numpy as jnp
import jaxopt
# from jaxopt import AugmentedLagrangian
from functools import partial
from ddp_vmap_jax import ilqr_ddp_batched, ILQRConfig



#前向写完后向没写完时的工具，写完subproblem2的后向之后可以注释掉
def to_cpu_numpy(tree):
    """递归地将 JAX 数组转换为 Numpy 数组"""
    return jax.tree_util.tree_map(lambda x: np.array(x), tree)



class MPC_Planner:
    def __init__(self, sysm_para, dt_ctrl, horizon):
        self.ml     = sysm_para[0] 
        self.rl     = sysm_para[1] 
        self.Jlcom  = np.diag(sysm_para[2:5])
        self.rg     = np.reshape(sysm_para[5:8],(3,1)) 
        self.S_rg   = self.skew_sym_numpy(self.rg)
        self.nq     = sysm_para[8] 
        self.cl0    = sysm_para[9] 
        self.rq     = sysm_para[10] 
        self.ro     = sysm_para[11] 
        self.mi     = sysm_para[12] 
        self.alpha  = 2*np.pi/self.nq
        r0          = np.array([[self.rl,0,0]]).T  
        self.ra     = r0
        S_r0        = self.skew_sym_numpy(r0)
        I3          = np.identity(3) 
        self.Pt      = np.vstack((I3,S_r0))
        for i in range(int(self.nq)-1):
            ri      = np.array([[self.rl*(math.cos((i+1)*self.alpha)),self.rl*(math.sin((i+1)*self.alpha)),0]]).T 
            S_ri    = self.skew_sym_numpy(ri)
            Pi      = np.vstack((I3,S_ri))
            self.Pt = np.append(self.Pt,Pi,axis=1) 
            self.ra = np.append(self.ra,ri,axis=1) 
        self.ex     = np.array([[1, 0, 0]]).T
        self.ey     = np.array([[0, 1, 0]]).T
        self.ez     = np.array([[0, 0, 1]]).T
        self.g      = 9.81      
        self.dt     = dt_ctrl
        self.N      = horizon
        self.p_bar  = 1e-4
        self.pob1 = np.array([0.0, 0.0]) 
        self.pob2 = np.array([0.0, 0.0])

        # ================= [新增：一次性缓存 JAX 函数] =================
        # 1. 缓存 iLQR 求解器
        self._load_solver_jit = jax.jit(
            partial(ilqr_ddp_batched, 
                    dynamics_fn=MPC_Planner.jax_load_dynamics, 
                    cost_fn=MPC_Planner.jax_load_stage_cost,      
                    term_cost_fn=MPC_Planner.jax_load_terminal_cost),
            static_argnames=['cfg']
        )
        
        self._cable_solver_jit = jax.jit(
            partial(ilqr_ddp_batched, 
                    dynamics_fn=MPC_Planner.jax_cable_dynamics_single, 
                    cost_fn=MPC_Planner.jax_cable_stage_cost,      
                    term_cost_fn=MPC_Planner.jax_cable_terminal_cost),
            static_argnames=['cfg']
        )

        # 2. 缓存导数计算器 (直接 JIT 静态方法)
        self._load_derivs_jit = jax.jit(MPC_Planner._static_load_derivs)
        self._cable_derivs_jit = jax.jit(MPC_Planner._static_cable_derivs)

        def subp2_pure_func(Para2_dict):
            return self.ADMM_SubP2(Para2_dict)
            
        self._subp2_jit = jax.jit(subp2_pure_func)
        # ===================================================================


        # # Payload's parameters
        # self.ml     = sysm_para[0] # the payload's mass
        # self.rl     = sysm_para[1] # radius of the payload
        # self.Jlcom  = np.diag(sysm_para[2:5])
        # self.rg     = np.reshape(sysm_para[5:8],(3,1)) # position of the load CoM in {Bl}
        # self.S_rg   = self.skew_sym_numpy(self.rg)
        # self.nq     = sysm_para[8] # number of the quadrotors
        # self.cl0    = sysm_para[9] # cable length 
        # self.rq     = sysm_para[10] # quadrotor radius
        # self.ro     = sysm_para[11] # obstacle radius
        # self.mi     = sysm_para[12] # the quadrotor's mass
        # self.alpha  = 2*np.pi/self.nq
        # r0          = np.array([[self.rl,0,0]]).T  # 1st cable attachment point in {Bl}
        # self.ra     = r0
        # S_r0        = self.skew_sym_numpy(r0)
        # I3          = np.identity(3) # 3-by-3 identity matrix
        # self.Pt      = np.vstack((I3,S_r0))
        # for i in range(int(self.nq)-1):
        #     ri      = np.array([[self.rl*(math.cos((i+1)*self.alpha)),self.rl*(math.sin((i+1)*self.alpha)),0]]).T 
        #     S_ri    = self.skew_sym_numpy(ri)
        #     Pi      = np.vstack((I3,S_ri))
        #     self.Pt = np.append(self.Pt,Pi,axis=1) # the tension mapping matrix: 6-by-3nq with a rank of 6
        #     self.ra = np.append(self.ra,ri,axis=1) # a matrix that stores the attachment points
        # # Unit direction vector free of coordinate
        # self.ex     = np.array([[1, 0, 0]]).T
        # self.ey     = np.array([[0, 1, 0]]).T
        # self.ez     = np.array([[0, 0, 1]]).T
        # # Gravitational acceleration
        # self.g      = 9.81      
        # self.dt     = dt_ctrl
        # # MPC's horizon
        # self.N      = horizon
        # # barrier parameter
        # self.p_bar  = 1e-4 #1e-2 works, cannot be too small
        # self._load_solver_jit = jax.jit(
        #     partial(ilqr_ddp_batched, 
        #             dynamics_fn=MPC_Planner.jax_load_dynamics, 
        #             cost_fn=MPC_Planner.jax_load_stage_cost,      
        #             term_cost_fn=MPC_Planner.jax_load_terminal_cost),
        #     static_argnames=['cfg']
        # )
        
        # self._cable_solver_jit = jax.jit(
        #     partial(ilqr_ddp_batched, 
        #             dynamics_fn=MPC_Planner.jax_cable_dynamics_single, 
        #             cost_fn=MPC_Planner.jax_cable_stage_cost,      
        #             term_cost_fn=MPC_Planner.jax_cable_terminal_cost),
        #     static_argnames=['cfg']
        # )

    def skew_sym_numpy(self, v):
        v_cross = np.array([
            [0, -v[2, 0], v[1, 0]],
            [v[2, 0], 0, -v[0, 0]],
            [-v[1, 0], v[0, 0], 0]]
        )
        return v_cross
    
    def skew_sym(self, v): # skew-symmetric operator
        v_cross = vertcat(
            horzcat(0, -v[2,0], v[1,0]),
            horzcat(v[2,0], 0, -v[0,0]),
            horzcat(-v[1,0], v[0,0], 0)
        )
        return v_cross

    def SetStateVariables(self, xl, xi):
        self.xl    = xl
        self.xi    = xi
        self.nxl   = xl.numel()
        self.nxi   = xi.numel()
        self.scxc  = SX.sym('scxc',self.nxi*int(self.nq))
        self.xc    = SX.sym('xc',self.nxi*int(self.nq))
        self.scxC  = SX.sym('scxC',self.nxi*int(self.nq))
        self.scxl  = SX.sym('scxl',self.nxl)
        self.scxi  = SX.sym('scxi',self.nxi)
        self.scxL  = SX.sym('scxL',self.nxl) # Lagrangian multiplier of xl
        self.scxI  = SX.sym('scxI',self.nxi) # Lagrangian multiplier of xi
        self.xl_lb = self.nxl*[-1e19]
        self.xl_ub = self.nxl*[1e19]
        self.xi_lb = self.nxi*[-1e19]
        self.xi_ub = self.nxi*[1e19]
        self.scxi_lb = [-1e19,-1e19,-1e19, -1e19,-1e19,-1e19, 0.01,-1e19]
        self.scxi_ub = [1e19,1e19,1e19, 1e19,1e19,1e19, 20, 1e19]

    def SetCtrlVariables(self, ul, ui):
        self.ul    = ul
        self.ui    = ui
        self.nul   = ul.numel()
        self.nui   = ui.numel()
        self.scuc  = SX.sym('scuc',self.nui*int(self.nq))
        self.uc    = SX.sym('uc',self.nui*int(self.nq))
        self.scuC  = SX.sym('scuC',self.nui*int(self.nq))
        self.scul  = SX.sym('scul',self.nul)
        self.scui  = SX.sym('scui',self.nui)
        self.scuL  = SX.sym('scuL',self.nul) # Lagrangian multiplier of ul
        self.scuI  = SX.sym('scuI',self.nui) # Lagrangian multiplier of ui
        self.ul_lb = self.nul*[-1e19]
        self.ul_ub = self.nul*[1e19]
        self.ui_lb = self.nui*[-1e19]
        self.ui_ub = self.nui*[1e19]

    def SetDyns(self, model_l, model_i):
        self.model_l = self.xl + self.dt*model_l # 4th-order Runge-Kutta discrete-time load dynamics model
        self.model_i = self.xi + self.dt*model_i # 4th-order Runge-Kutta discrete-time cable dynamics model
        self.model_l_fn = Function('mdynl',[self.xl, self.ul],[self.model_l],['xl0','ul0'],['mdynlf'])
        self.model_i_fn = Function('mdyni',[self.xi, self.ui],[self.model_i],['xi0','ui0'],['mdynif'])

    def SetWeightPara(self):
        # self.nwsl    = self.nxl
        self.para_l  = SX.sym('paral',1,2*self.nxl+self.nul+1) # including the ADMM penalty parameter
        self.npl     = self.para_l.numel()
        self.para_i  = SX.sym('parai',1,2*self.nxi+self.nui+1) # including the ADMM penalty parameter
        self.npi     = self.para_i.numel()
        self.P_auto  = horzcat(self.para_l,self.para_i)
        self.n_Pauto = self.P_auto.numel()


    def q_2_rotation(self, q): # from body frame to inertial frame
        # no normalization to avoid singularity in optimization
        q0, q1, q2, q3 = q[0], q[1], q[2], q[3] # q0 denotes a scalar while q1, q2, and q3 represent rotational axes x, y, and z, respectively
        R = vertcat(
        horzcat( 2 * (q0 ** 2 + q1 ** 2) - 1, 2 * q1 * q2 - 2 * q0 * q3, 2 * q0 * q2 + 2 * q1 * q3),
        horzcat(2 * q0 * q3 + 2 * q1 * q2, 2 * (q0 ** 2 + q2 ** 2) - 1, 2 * q2 * q3 - 2 * q0 * q1),
        horzcat(2 * q1 * q3 - 2 * q0 * q2, 2 * q0 * q1 + 2 * q2 * q3, 2 * (q0 ** 2 + q3 ** 2) - 1)
        )
        return R
    
    
    def vee_map(self, v):
        vect = vertcat(v[2, 1], v[0, 2], v[1, 0])
        return vect

    def SetPayloadCostDyn(self):
        self.ref_xl  = SX.sym('refxl',self.nxl,1)
        self.ref_ul  = SX.sym('reful',self.nul,1) 
        track_error_l = self.xl - self.ref_xl
        ctrl_error_l  = self.ul - self.ref_ul
        self.Ql_k     = diag(self.para_l[0,0:self.nxl])
        self.Ql_N     = diag(self.para_l[0,self.nxl:2*self.nxl])
        self.Rl_k     = diag(self.para_l[0,2*self.nxl:2*self.nxl+self.nul])
        self.p        = self.para_l[-1]
        # path cost
        self.scql          = self.scxl[6:10]
        self.h_norm_scq    = 1/(2*self.p_bar)*(norm_2(self.scql)-1)**2
        self.resid_xl = self.xl - self.scxl + self.scxL/self.p
        self.resid_ul = self.ul - self.scul + self.scuL/self.p
        self.Jl_k     = 1/2 * (track_error_l.T@self.Ql_k@track_error_l + ctrl_error_l.T@self.Rl_k@ctrl_error_l) + self.p/2*self.resid_xl.T@self.resid_xl + self.p/2*self.resid_ul.T@self.resid_ul
        self.Jl_kfn   = Function('Jl_k',[self.xl, self.ul, self.scxl, self.scxL, self.scul, self.scuL, self.ref_xl, self.ref_ul, self.para_l],[self.Jl_k],['xl0', 'ul0', 'scxl0', 'scxL0', 'scul0', 'scuL0', 'refxl0', 'reful0', 'paral0'],['Jl_kf'])
        # terminal cost
        self.Jl_N     = 1/2 * track_error_l.T@self.Ql_N@track_error_l + self.p/2*self.resid_xl.T@self.resid_xl
        self.Jl_Nfn   = Function('Jl_N',[self.xl, self.ref_xl, self.scxl, self.scxL, self.para_l],[self.Jl_N],['xl0', 'refxl0', 'scxl0', 'scxL0', 'paral0'],['Jl_Nf'])
        # path cost of ADMM subproblem2
        self.Jl_P2_k  = self.p/2*self.resid_xl.T@self.resid_xl + self.p/2*self.resid_ul.T@self.resid_ul + self.h_norm_scq
        self.Jl_P2_k_fn = Function('Jl_P2_k',[self.xl, self.ul, self.scxl, self.scxL, self.scul, self.scuL, self.p],[self.Jl_P2_k],['xl0', 'ul0', 'scxl0', 'scxL0', 'scul0', 'scuL0', 'p0'],['Jl_P2_kf'])
        # terminal cost of ADMM subproblem2
        self.Jl_P2_N  = self.p/2*self.resid_xl.T@self.resid_xl + self.h_norm_scq
        self.Jl_P2_N_fn = Function('Jl_P2_N',[self.xl,self.scxl, self.scxL,self.p],[self.Jl_P2_N],['xl0','scxl0','scxL0','p0'],['Jl_P2_Nf'])


    def SetCableCostDyn(self):
        self.ref_xi   = SX.sym('refxi',self.nxi,1)
        self.ref_ui   = SX.sym('refui',self.nui,1)
        track_error_i = self.xi - self.ref_xi
        ctrl_error_i  = self.ui - self.ref_ui
        self.Qi_k     = diag(self.para_i[0,0:self.nxi])
        self.Qi_N     = diag(self.para_i[0,self.nxi:2*self.nxi])
        self.Ri_k     = diag(self.para_i[0,2*self.nxi:2*self.nxi+self.nui])
        self.pi       = self.para_i[-1]
        # path cost
        scdi          = self.scxi[0:3]
        h_norm_sc     = 1/(2*self.p_bar)*(norm_2(scdi)-1)**2
        self.resid_xi = self.xi - self.scxi + self.scxI/self.pi
        self.resid_ui = self.ui - self.scui + self.scuI/self.pi   
        self.Ji_k     = 1/2 * (track_error_i.T@self.Qi_k@track_error_i + ctrl_error_i.T@self.Ri_k@ctrl_error_i) + self.pi/2*self.resid_xi.T@self.resid_xi + self.pi/2*self.resid_ui.T@self.resid_ui 
        self.Ji_k_fn  = Function('Ji_k',[self.xi, self.ui, self.scxi, self.scxI, self.scui, self.scuI, self.ref_xi, self.ref_ui, self.para_i],[self.Ji_k],['xi0', 'ui0', 'scxi0', 'scxI0', 'scui0', 'scuI0', 'refxi0', 'refui0', 'parai0'],['Ji_kf'])
        # terminal cost
        self.Ji_N     = 1/2 * track_error_i.T@self.Qi_N@track_error_i + self.pi/2*self.resid_xi.T@self.resid_xi 
        self.Ji_N_fn  = Function('Ji_N',[self.xi, self.ref_xi, self.scxi, self.scxI, self.para_i],[self.Ji_N],['xi0', 'refxi0', 'scxi0', 'scxI0', 'parai0'],['Ji_Nf'])
        # path cost of ADMM subproblem2
        self.Ji_P2_k  = self.pi/2*self.resid_xi.T@self.resid_xi + self.pi/2*self.resid_ui.T@self.resid_ui + h_norm_sc
        self.Ji_P2_k_fn = Function('Ji_P2_k',[self.xi, self.scxi, self.scxI, self.ui, self.scui, self.scuI, self.pi],[self.Ji_P2_k],['xi0', 'scxi0', 'scxI0', 'ui0', 'scui0', 'scuI0', 'pi0'],['Ji_P2_kf'])
        # terminal cost of ADMM subproblem2
        self.Ji_P2_N  = self.pi/2*self.resid_xi.T@self.resid_xi + h_norm_sc
        self.Ji_P2_N_fn = Function('Ji_P2_N',[self.xi, self.scxi, self.scxI, self.pi],[self.Ji_P2_N],['xi0','scxi0','scxI0','pi0'],['Jl_P2_Nf'])

    
    def SetConstriants(self, pob1, pob2):
        # dynamic coupling constraint at each step k
        pl_k     = self.scxl[0:3]
        ql_k     = self.scxl[6:10]
        wl_k     = self.scxl[10:self.nxl]
        Fl_k     = self.scul[0:3] #{Bl}
        Ml_k     = self.scul[3:6]
        tc_k     = SX.sym('tc_k',3*int(self.nq),1)
        Rl_k     = self.q_2_rotation(ql_k)
        k        = 0
        self.fi    = [] # list that stores all the quadrotor thruster limit constraints
        self.Gi1   = [] # list that stores the obstacle-avoidance constraints of all the quadrotors for the 1st obstacle
        self.Gi2   = [] # list that stores the obstacle-avoidance constraints of all the quadrotors for the 2nd obstacle
        self.Gij   = [] # list that stores all the safe inter-robot inequality constraints
        self.sumfi = 0 # barrier function of the quadrotor thrust limit
        self.gco   = 0 # barrier function of the safe collision-avoidance constraints on quadrotors' planar positions
        self.gij   = 0 # barrier functions of the safe inter-robot constraints on quadrotors' planar positions
        self.Tcon  = 0 # barrier functions of the tension magnitude constraints
        self.pob1 = pob1  # [必须有这一行]
        self.pob2 = pob2  # [必须有这一行]
        for i in range(int(self.nq)):
            xi_k   = self.scxc[i*self.nxi:(i+1)*self.nxi]
            ui_k   = self.scuc[i*self.nui:(i+1)*self.nui]
            di_k   = xi_k[0:3]
            wi_k   = xi_k[3:6]
            ti_k   = xi_k[6]
            gtimin = ti_k - self.scxi_lb[-2]
            gtimax = self.scxi_ub[-2] - ti_k
            self.Tcon += -self.p_bar * log(gtimin)
            self.Tcon += -self.p_bar * log(gtimax)
            dwi_k  = ui_k[0:3] # cable angular acceleration
            ri   = np.reshape(self.ra[:,i],(3,1))
            pi_k = pl_k + Rl_k@ri + self.cl0*di_k # ith quadrotor's position in {I}
            go1  = norm_2(pi_k[0:2]-pob1) - (self.rq + self.ro) # safe constriant between the obstacle 1 and the ith quadrotor, which should be positive
            go1_fn = Function('go1'+str(i),[self.scxl,self.scxc],[go1],['scxl0','scxc0'],['go1f'+str(i)])
            self.gco += -self.p_bar * log(go1)
            self.Gi1 += [go1_fn]
            go2  = norm_2(pi_k[0:2]-pob2) - (self.rq + self.ro) # safe constriant between the obstacle 2 and the ith quadrotor, which should be positive
            go2_fn = Function('go2'+str(i),[self.scxl,self.scxc],[go2],['scxl0','scxc0'],['go2f'+str(i)])
            self.gco += -self.p_bar * log(go2)
            self.Gi2 += [go2_fn]
            # We use simplified load dynamics to derive the dynamic coupling constraints, provided that the load's angular velocity and acceleration are stabilized at zero.
            S_wl_k  = self.skew_sym(wl_k)
            S_wi_k  = self.skew_sym(wi_k)
            S_dwi_k = self.skew_sym(dwi_k)
            al_k    = -self.g*self.ez + Rl_k@Fl_k/self.ml
            awl_k   = LA.inv(self.Jlcom)@(Ml_k-S_wl_k@(self.Jlcom@wl_k))
            S_awl_k = self.skew_sym(awl_k)
            fi_k    = self.mi*(al_k+Rl_k@(S_wl_k@S_wl_k+S_awl_k)@ri+self.cl0*(S_dwi_k@di_k+S_wi_k@(S_wi_k@di_k))+self.g*self.ez) + di_k*ti_k
            norm_fi = norm_2(fi_k)
            self.sumfi += -self.p_bar * log(50-norm_fi)
            norm_fi_fn = Function('norm_f'+str(i),[self.scxl,self.scul,self.scxc,self.scuc],[norm_fi],['scxl0','scul0','scxc0','scuc0'],['norm_ff'+str(i)])
            self.fi += [norm_fi_fn]
            for j in range(i+1,int(self.nq)): # safe inter-robot separation constraints
                pi_lb  = Rl_k@ri + self.cl0*di_k
                xj_k   = self.scxc[j*self.nxi:(j+1)*self.nxi]
                dj_k   = xj_k[0:3]
                rj     = np.reshape(self.ra[:,j],(3,1))
                pj_lb  = Rl_k@rj + self.cl0*dj_k
                gij    = norm_2(pi_lb[0:2]-pj_lb[0:2]) - 2*self.rq
                self.gij += -self.p_bar * log(gij)
                gij_fn = Function('g'+str(k),[self.scxl,self.scxc],[gij],['scxl0','scxc0'],['gf'+str(k)])
                self.Gij += [gij_fn]
                k     += 1
            ti_kb = Rl_k.T@di_k*ti_k # cable tension vector in {B}
            tc_k[i*3:(i+1)*3] = ti_kb
        # control consensus constraint that maps tension forces to the load control wrench
        wrench   = vertcat(Fl_k,Ml_k) #
        W_cons   = self.Pt@tc_k - wrench
        self.h_wcons  = 1/(2*(self.p_bar))*W_cons.T@W_cons
        self.W_cons_fn = Function('W_cons',[self.scxl,self.scul,self.scxc],[W_cons],['scxl0','scul0','scxc0'],['W_consf'])


    def SetADMMSubP2_SoftCost_k(self):
        # at each step k
        self.J_2_soft_k    = self.Jl_P2_k + self.sumfi + self.gco + self.gij + self.Tcon
        for i in range(int(self.nq)):
            xi      = self.xc[i*self.nxi:(i+1)*self.nxi]   # cable primal state
            scxi    = self.scxc[i*self.nxi:(i+1)*self.nxi] # safe copy state of each cable
            scdi    = scxi[0:3]
            scxI    = self.scxC[i*self.nxi:(i+1)*self.nxi] # Lagrangian multiplier
            ui      = self.uc[i*self.nui:(i+1)*self.nui]   # cable primal control
            scui    = self.scuc[i*self.nui:(i+1)*self.nui] # safe copy control of each cable
            scuI    = self.scuC[i*self.nui:(i+1)*self.nui] # Lagrangian multiplier
            resid_x = xi - scxi + scxI/self.pi
            resid_u = ui - scui + scuI/self.pi
            self.J_2_soft_k    += self.pi/2*resid_x.T@resid_x + self.pi/2*resid_u.T@resid_u + 1/(2*self.p_bar)*(norm_2(scdi)-1)**2
    

    def SetADMMSubP2_SoftCost_N(self):
        # at the terminal step N
        self.J_2_soft_N    = self.Jl_P2_N + self.gco + self.gij + self.Tcon
        for i in range(int(self.nq)):
            xi      = self.xc[i*self.nxi:(i+1)*self.nxi]   # cable primal state
            scxi    = self.scxc[i*self.nxi:(i+1)*self.nxi] # safe copy state of each cable
            scdi    = scxi[0:3]
            scxI    = self.scxC[i*self.nxi:(i+1)*self.nxi] # Lagrangian multiplier
            resid_x = xi - scxi + scxI/self.pi
            self.J_2_soft_N    += self.pi/2*resid_x.T@resid_x + 1/(2*self.p_bar)*(norm_2(scdi)-1)**2


    def Load_derivatives_DDP_ADMM(self):
        # alpha = 1
        self.Vxl      = SX.sym('Vxl',self.nxl)
        self.Vxlxl    = SX.sym('Vxlxl',self.nxl,self.nxl)
        # gradients of the system dynamics, the cost function, and the Q value function
        self.Fxl      = jacobian(self.model_l,self.xl)
        self.Fxl_fn   = Function('Fxl',[self.xl,self.ul],[self.Fxl],['xl0','ul0'],['Fxl_f'])
        self.Ful      = jacobian(self.model_l,self.ul)
        self.Ful_fn   = Function('Ful',[self.xl,self.ul],[self.Ful],['xl0','ul0'],['Ful_f'])
        self.lxl      = jacobian(self.Jl_k,self.xl)
        self.lxlN     = jacobian(self.Jl_N,self.xl)
        self.lxlN_fn  = Function('lxlN',[self.xl,self.ref_xl,self.scxl,self.scxL,self.para_l],[self.lxlN],['xl0', 'refxl0', 'scxl0', 'scxL0', 'paral0'],['lxlN_f'])
        self.lul      = jacobian(self.Jl_k,self.ul)
        self.Qxl      = self.lxl.T + self.Fxl.T@self.Vxl
        self.Qxl_fn   = Function('Qxl',[self.xl,self.ul,self.Vxl,self.ref_xl,self.ref_ul,self.scxl,self.scxL,self.scul,self.scuL,self.para_l],[self.Qxl],['xl0','ul0','Vxl0','refxl0','reful0','scxl0','scxL0','scul0','scuL0','paral0'],['Qxl_f'])
        self.Qul      = self.lul.T + self.Ful.T@self.Vxl
        self.Qul_fn   = Function('Qul',[self.xl,self.ul,self.Vxl,self.ref_xl,self.ref_ul,self.scxl,self.scxL,self.scul,self.scuL,self.para_l],[self.Qul],['xl0','ul0','Vxl0','refxl0','reful0','scxl0','scxL0','scul0','scuL0','paral0'],['Qul_f'])
        # hessians of the system dynamics, the cost function, and the Q value function
        self.FxlVxl   = self.Fxl.T@self.Vxl
        self.dFxlVxldxl= jacobian(self.FxlVxl,self.xl) # the hessian of the system dynamics may cause heavy computational burden
        self.dFxlVxldul= jacobian(self.FxlVxl,self.ul)
        self.FulVxl   = self.Ful.T@self.Vxl
        self.dFulVxldul= jacobian(self.FulVxl,self.ul)
        self.lxlxl    = jacobian(self.lxl,self.xl)
        self.lxlxlN   = jacobian(self.lxlN,self.xl)
        self.lxlxlN_fn= Function('lxlxlN',[self.para_l],[self.lxlxlN],['paral0'],['lxlxlN_f'])
        self.lxlul    = jacobian(self.lxl,self.ul)
        self.lulul    = jacobian(self.lul,self.ul)
        self.Qxlxl_bar    = self.lxlxl #+ alpha*self.dFxlVxldxl  # removing this model hessian can enhance the DDP stability for a larger time step!!!! The removal can also accelerate the DDP computation significantly!
        self.Qxlxl_bar_fn = Function('Qxlxl_bar',[self.xl,self.ul,self.Vxl,self.ref_xl,self.ref_ul,self.scxl,self.scxL,self.scul,self.scuL,self.para_l],[self.Qxlxl_bar],['xl0','ul0','Vxl0','refxl0','reful0','scxl0','scxL0','scul0','scuL0','paral0'],['Qxlxl_bar_f'])
        self.Qxlxl_hat    = self.Fxl.T@self.Vxlxl@self.Fxl
        self.Qxlxl_hat_fn = Function('Qxlxl_hat',[self.xl,self.ul,self.Vxlxl],[self.Qxlxl_hat],['xl0','ul0','Vxlxl0'],['Qxlxl_hat_f'])
        self.Qxlul_bar    = self.lxlul #+ alpha*self.dFxlVxldul  # including the model hessian entails a very small time step size (e.g., 0.01s)
        self.Qxlul_bar_fn = Function('Qxlul_bar',[self.xl,self.ul,self.Vxl,self.ref_xl,self.ref_ul,self.scxl,self.scxL,self.scul,self.scuL,self.para_l],[self.Qxlul_bar],['xl0','ul0','Vxl0','refxl0','reful0','scxl0','scxL0','scul0','scuL0','paral0'],['Qxlul_bar_f'])
        self.Qxlul_hat    = self.Fxl.T@self.Vxlxl@self.Ful
        self.Qxlul_hat_fn = Function('Qxlul_hat',[self.xl,self.ul,self.Vxlxl],[self.Qxlul_hat],['xl0','ul0','Vxlxl0'],['Qxlul_hat_f'])
        self.Qulul_bar    = self.lulul #+ alpha*self.dFulVxldul
        self.Qulul_bar_fn = Function('Qulul_bar',[self.xl,self.ul,self.Vxl,self.ref_xl,self.ref_ul,self.scxl,self.scxL,self.scul,self.scuL,self.para_l],[self.Qulul_bar],['xl0','ul0','Vxl0','refxl0','reful0','scxl0','scxL0','scul0','scuL0','paral0'],['Qulul_bar_f'])
        self.Qulul_hat    = self.Ful.T@self.Vxlxl@self.Ful
        self.Qulul_hat_fn = Function('Qulul_hat',[self.xl,self.ul,self.Vxlxl],[self.Qulul_hat],['xl0','ul0','Vxlxl0'],['Qulul_hat_f'])
        # hessians w.r.t. the hyperparameters
        self.lxlp     = jacobian(self.lxl,self.P_auto)
        self.lxlp_fn  = Function('lxlp',[self.xl,self.ul,self.ref_xl,self.ref_ul,self.scxl,self.scxL,self.scul,self.scuL,self.para_l],[self.lxlp],['xl0','ul0','refxl0','reful0','scxl0','scxL0','scul0','scuL0','paral0'],['lxlp_f'])
        self.lulp     = jacobian(self.lul,self.P_auto)
        self.lulp_fn  = Function('lulp',[self.xl,self.ul,self.ref_xl,self.ref_ul,self.scxl,self.scxL,self.scul,self.scuL,self.para_l],[self.lulp],['xl0','ul0','refxl0','reful0','scxl0','scxL0','scul0','scuL0','paral0'],['lulp_f'])
        self.lxlNp    = jacobian(self.lxlN,self.P_auto)
        self.lxlNp_fn = Function('lxlNp',[self.xl,self.ref_xl,self.scxl,self.scxL,self.para_l],[self.lxlNp],['xl0', 'refxl0', 'scxl0', 'scxL0', 'paral0'],['lxlNp_f'])


    
    def Cable_derivatives_DDP_ADMM(self):
        alpha = 1
        self.Vxi      = SX.sym('Vxi',self.nxi)
        self.Vxixi    = SX.sym('Vxixi',self.nxi,self.nxi)
        # gradients of the system dynamics, the cost function, and the Q value function
        self.Fxi      = jacobian(self.model_i,self.xi)
        self.Fxi_fn   = Function('Fxi',[self.xi,self.ui],[self.Fxi],['xi0','ui0'],['Fxi_f'])
        self.Fui      = jacobian(self.model_i,self.ui)
        self.Fui_fn   = Function('Fui',[self.xi,self.ui],[self.Fui],['xi0','ui0'],['Fui_f'])
        self.lxi      = jacobian(self.Ji_k,self.xi)
        self.lxiN     = jacobian(self.Ji_N,self.xi)
        self.lxiN_fn  = Function('lxiN',[self.xi,self.ref_xi,self.scxi,self.scxI,self.para_i],[self.lxiN],['xi0', 'refxi0', 'scxi0', 'scxI0', 'parai0'],['lxiN_f'])
        self.lui      = jacobian(self.Ji_k,self.ui)
        self.Qxi      = self.lxi.T + self.Fxi.T@self.Vxi
        self.Qxi_fn   = Function('Qxi',[self.xi,self.ui,self.Vxi,self.ref_xi,self.ref_ui,self.scxi,self.scxI,self.scui,self.scuI,self.para_i],[self.Qxi],['xi0','ui0','Vxi0','refxi0','refui0','scxi0','scxI0','scui0','scuI0','parai0'],['Qxi_f'])
        self.Qui      = self.lui.T + self.Fui.T@self.Vxi
        self.Qui_fn   = Function('Qui',[self.xi,self.ui,self.Vxi,self.ref_xi,self.ref_ui,self.scxi,self.scxI,self.scui,self.scuI,self.para_i],[self.Qui],['xi0','ui0','Vxi0','refxi0','refui0','scxi0','scxI0','scui0','scuI0','parai0'],['Qui_f'])
        # hessians of the system dynamics, the cost function, and the Q value function
        self.FxiVxi   = self.Fxi.T@self.Vxi
        self.dFxiVxidxi= jacobian(self.FxiVxi,self.xi) # the hessian of the system dynamics may cause heavy computational burden
        self.dFxiVxidui= jacobian(self.FxiVxi,self.ui)
        self.FuiVxi   = self.Fui.T@self.Vxi
        self.dFuiVxidui= jacobian(self.FuiVxi,self.ui)
        self.lxixi    = jacobian(self.lxi,self.xi) # already includes pi
        self.lxixiN   = jacobian(self.lxiN,self.xi)
        self.lxixiN_fn= Function('lxixiN',[self.para_i],[self.lxixiN],['parai0'],['lxixiN_f'])
        self.lxiui    = jacobian(self.lxi,self.ui)
        self.luiui    = jacobian(self.lui,self.ui)
        self.Qxixi_bar    = self.lxixi #+ alpha*self.dFxiVxidxi  # removing this model hessian can enhance the DDP stability for a larger time step!!!! The removal can also accelerate the DDP computation significantly!
        self.Qxixi_bar_fn = Function('Qxixi_bar',[self.xi,self.ui,self.Vxi,self.ref_xi,self.ref_ui,self.scxi,self.scxI,self.scui,self.scuI,self.para_i],[self.Qxixi_bar],['xi0','ui0','Vxi0','refxi0','refui0','scxi0','scxI0','scui0','scuI0','parai0'],['Qxixi_bar_f'])
        self.Qxixi_hat    = self.Fxi.T@self.Vxixi@self.Fxi
        self.Qxixi_hat_fn = Function('Qxixi_hat',[self.xi,self.ui,self.Vxixi],[self.Qxixi_hat],['xi0','ui0','Vxixi0'],['Qxixi_hat_f'])
        self.Qxiui_bar    = self.lxiui #+ alpha*self.dFxiVxidui  # including the model hessian entails a very small time step size (e.g., 0.01s)
        self.Qxiui_bar_fn = Function('Qxiui_bar',[self.xi,self.ui,self.Vxi,self.ref_xi,self.ref_ui,self.scxi,self.scxI,self.scui,self.scuI,self.para_i],[self.Qxiui_bar],['xi0','ui0','Vxi0','refxi0','refui0','scxi0','scxI0','scui0','scuI0','parai0'],['Qxiui_bar_f'])
        self.Qxiui_hat    = self.Fxi.T@self.Vxixi@self.Fui
        self.Qxiui_hat_fn = Function('Qxiui_hat',[self.xi,self.ui,self.Vxixi],[self.Qxiui_hat],['xi0','ui0','Vxixi0'],['Qxiui_hat_f'])
        self.Quiui_bar    = self.luiui #+ alpha*self.dFuiVxidui
        self.Quiui_bar_fn = Function('Quiui_bar',[self.xi,self.ui,self.Vxi,self.ref_xi,self.ref_ui,self.scxi,self.scxI,self.scui,self.scuI,self.para_i],[self.Quiui_bar],['xi0','ui0','Vxi0','refxi0','refui0','scxi0','scxI0','scui0','scuI0','parai0'],['Quiui_bar_f'])
        self.Quiui_hat    = self.Fui.T@self.Vxixi@self.Fui
        self.Quiui_hat_fn = Function('Quiui_hat',[self.xi,self.ui,self.Vxixi],[self.Quiui_hat],['xi0','ui0','Vxixi0'],['Quiui_hat_f'])
        # hessians w.r.t. the hyperparameters
        self.lxip     = jacobian(self.lxi,self.P_auto)
        self.lxip_fn  = Function('lxip',[self.xi,self.ui,self.ref_xi,self.ref_ui,self.scxi,self.scxI,self.scui,self.scuI,self.para_i],[self.lxip],['xi0','ui0','refxi0','refui0','scxi0','scxI0','scui0','scuI0','parai0'],['lxip_f'])
        self.luip     = jacobian(self.lui,self.P_auto)
        self.luip_fn  = Function('luip',[self.xi,self.ui,self.ref_xi,self.ref_ui,self.scxi,self.scxI,self.scui,self.scuI,self.para_i],[self.luip],['xi0','ui0','refxi0','refui0','scxi0','scxI0','scui0','scuI0','parai0'],['luip_f'])
        self.lxiNp    = jacobian(self.lxiN,self.P_auto)
        self.lxiNp_fn = Function('lxiNp',[self.xi,self.ref_xi,self.scxi,self.scxI,self.para_i],[self.lxiNp],['xi0', 'refxi0', 'scxi0', 'scxI0', 'parai0'],['lxiNp_f'])


    
    
    def Get_AuxSys_DDP_Load(self,opt_sol,Ref_xl,Ref_ul,scxl,scul,scxL,scuL,weight1):
        xl_opt   = opt_sol['xl_traj']
        ul_opt   = opt_sol['ul_traj']
        LxlNp    = self.lxlNp_fn(xl0=xl_opt[-1,:],refxl0=Ref_xl[self.N*self.nxl:(self.N+1)*self.nxl],scxl0=scxl[self.N*self.nxl:(self.N+1)*self.nxl],scxL0=scxL[self.N*self.nxl:(self.N+1)*self.nxl],paral0=weight1)['lxlNp_f'].full()
        LxlxlN   = self.lxlxlN_fn(paral0=weight1)['lxlxlN_f'].full()
        Lxlp     = self.N*[np.zeros((self.nxl,self.n_Pauto))]
        Lulp     = self.N*[np.zeros((self.nul,self.n_Pauto))]
        for k in range(self.N):
            Lxlp[k] = self.lxlp_fn(xl0=xl_opt[k,:],ul0=ul_opt[k,:],refxl0=Ref_xl[k*self.nxl:(k+1)*self.nxl],reful0=Ref_ul[k*self.nul:(k+1)*self.nul],
                                scxl0=scxl[k,:],scxL0=scxL[k,:],scul0=scul[k,:],scuL0=scuL[k,:],paral0=weight1)['lxlp_f'].full()
            Lulp[k] = self.lulp_fn(xl0=xl_opt[k,:],ul0=ul_opt[k,:],refxl0=Ref_xl[k*self.nxl:(k+1)*self.nxl],reful0=Ref_ul[k*self.nul:(k+1)*self.nul],
                                scxl0=scxl[k,:],scxL0=scxL[k,:],scul0=scul[k,:],scuL0=scuL[k,:],paral0=weight1)['lulp_f'].full()
        
        auxSysl = { "HxxN":LxlxlN,
                    "HxNp":LxlNp,
                    "Hxp":Lxlp,
                    "Hup":Lulp
                    }
        
        return auxSysl
    

    def Get_AuxSys_DDP_Cable(self,opt_sol,Ref_xi,Ref_ui,scxi,scui,scxI,scuI,weight2):
        xi_opt   = opt_sol['xi_traj']
        ui_opt   = opt_sol['ui_traj']
        LxiNp    = self.lxiNp_fn(xi0=xi_opt[-1,:],refxi0=Ref_xi[self.N*self.nxi:(self.N+1)*self.nxi],scxi0=scxi[self.N*self.nxi:(self.N+1)*self.nxi],scxI0=scxI[self.N*self.nxi:(self.N+1)*self.nxi],parai0=weight2)['lxiNp_f'].full()
        LxixiN   = self.lxixiN_fn(parai0=weight2)['lxixiN_f'].full()
        Lxip     = self.N*[np.zeros((self.nxi,self.n_Pauto))]
        Luip     = self.N*[np.zeros((self.nui,self.n_Pauto))]
        for k in range(self.N):
            Lxip[k] = self.lxip_fn(xi0=xi_opt[k,:],ui0=ui_opt[k,:],refxi0=Ref_xi[k*self.nxi:(k+1)*self.nxi],refui0=Ref_ui[k*self.nui:(k+1)*self.nui],
                                scxi0=scxi[k,:],scxI0=scxI[k,:],scui0=scui[k,:],scuI0=scuI[k,:],parai0=weight2)['lxip_f'].full()
            Luip[k] = self.luip_fn(xi0=xi_opt[k,:],ui0=ui_opt[k,:],refxi0=Ref_xi[k*self.nxi:(k+1)*self.nxi],refui0=Ref_ui[k*self.nui:(k+1)*self.nui],
                                scxi0=scxi[k,:],scxI0=scxI[k,:],scui0=scui[k,:],scuI0=scuI[k,:],parai0=weight2)['luip_f'].full()
        
        auxSysi = { "HxxN":LxixiN,
                    "HxNp":LxiNp,
                    "Hxp":Lxip,
                    "Hup":Luip
                    }
        
        return auxSysi
    

   
    def DDP_Load_ADMM_Subp1(self,xl_0,Ref_xl,Ref_ul,weight1,scxl,scul,scxL,scuL,max_iter,e_tol):
        alpha_init = 1 # Initial alpha for line search
        alpha_min = 1e-2  # Minimum allowable alpha
        alpha_factor = 0.5 # 
        max_line_search_steps = 5
        iteration = 1
        ratio = 10
        X_nominal = np.zeros((self.nxl,self.N+1))
        U_nominal = np.zeros((self.nul,self.N))
        X_nominal[:,0:1] = np.reshape(xl_0,(self.nxl,1))
        
        # Initial trajectory and initial cost 
        cost_prev = 0
        for k in range(self.N):
            u_k    = np.reshape(Ref_ul[k*self.nul:(k+1)*self.nul],(self.nul,1))
            X_nominal[:,k+1:k+2] = self.model_l_fn(xl0=X_nominal[:,k],ul0=u_k)['mdynlf'].full()
            U_nominal[:,k:k+1]   = u_k
            cost_prev     += self.Jl_kfn(xl0=X_nominal[:,k],ul0=u_k,scxl0=scxl[k*self.nxl:(k+1)*self.nxl],scxL0=scxL[k*self.nxl:(k+1)*self.nxl],
                                        scul0=scul[k*self.nul:(k+1)*self.nul],scuL0=scuL[k*self.nul:(k+1)*self.nul],
                                        refxl0=Ref_xl[k*self.nxl:(k+1)*self.nxl],reful0=Ref_ul[k*self.nul:(k+1)*self.nul],paral0=weight1)['Jl_kf'].full()
        cost_prev += self.Jl_Nfn(xl0=X_nominal[:,-1],refxl0=Ref_xl[self.N*self.nxl:(self.N+1)*self.nxl],scxl0=scxl[self.N*self.nxl:(self.N+1)*self.nxl],
                                 scxL0=scxL[self.N*self.nxl:(self.N+1)*self.nxl],paral0=weight1)['Jl_Nf'].full()
        
        while ratio>e_tol and iteration<=max_iter:
            Qxx_bar     = self.N*[np.zeros((self.nxl,self.nxl))]
            Qxu_bar     = self.N*[np.zeros((self.nxl,self.nul))]
            Quu_bar     = self.N*[np.zeros((self.nul,self.nul))]
            Qxu         = self.N*[np.zeros((self.nxl,self.nul))]
            Quuinv      = self.N*[np.zeros((self.nul,self.nul))]
            Fx      = self.N*[np.zeros((self.nxl,self.nxl))]
            Fu      = self.N*[np.zeros((self.nxl,self.nul))]
            Vx      = (self.N+1)*[np.zeros((self.nxl,1))]
            Vxx     = (self.N+1)*[np.zeros((self.nxl,self.nxl))]
            Vx[self.N] = self.lxlN_fn(xl0=X_nominal[:,self.N],refxl0=Ref_xl[self.N*self.nxl:(self.N+1)*self.nxl],
                                      scxl0=scxl[self.N*self.nxl:(self.N+1)*self.nxl],paral0=weight1)['lxlN_f'].full()
            Vxx[self.N]= self.lxlxlN_fn(paral0=weight1)['lxlxlN_f'].full()
            # list of the control gains 
            K_fb    = self.N*[np.zeros((self.nul,self.nxl))] # feedback
            k_ff    = self.N*[np.zeros((self.nul,1))] # feedforward
            # backward pass
            for k in reversed(range(self.N)): # N-1, N-2,...,0
                Qx_k  = self.Qxl_fn(xl0=X_nominal[:,k],ul0=U_nominal[:,k],Vxl0=Vx[k+1],refxl0=Ref_xl[k*self.nxl:(k+1)*self.nxl],reful0=Ref_ul[k*self.nul:(k+1)*self.nul],
                                    scxl0=scxl[k*self.nxl:(k+1)*self.nxl],scxL0=scxL[k*self.nxl:(k+1)*self.nxl],scul0=scul[k*self.nul:(k+1)*self.nul],scuL0=scuL[k*self.nul:(k+1)*self.nul],paral0=weight1)['Qxl_f'].full()
                Qu_k  = self.Qul_fn(xl0=X_nominal[:,k],ul0=U_nominal[:,k],Vxl0=Vx[k+1],refxl0=Ref_xl[k*self.nxl:(k+1)*self.nxl],reful0=Ref_ul[k*self.nul:(k+1)*self.nul],
                                    scxl0=scxl[k*self.nxl:(k+1)*self.nxl],scxL0=scxL[k*self.nxl:(k+1)*self.nxl],scul0=scul[k*self.nul:(k+1)*self.nul],scuL0=scuL[k*self.nul:(k+1)*self.nul],paral0=weight1)['Qul_f'].full()
                Qxx_bar_k = self.Qxlxl_bar_fn(xl0=X_nominal[:,k],ul0=U_nominal[:,k],Vxl0=Vx[k+1],refxl0=Ref_xl[k*self.nxl:(k+1)*self.nxl],reful0=Ref_ul[k*self.nul:(k+1)*self.nul],
                                    scxl0=scxl[k*self.nxl:(k+1)*self.nxl],scxL0=scxL[k*self.nxl:(k+1)*self.nxl],scul0=scul[k*self.nul:(k+1)*self.nul],scuL0=scuL[k*self.nul:(k+1)*self.nul],paral0=weight1)['Qxlxl_bar_f'].full()
                Qxx_hat_k = self.Qxlxl_hat_fn(xl0=X_nominal[:,k],ul0=U_nominal[:,k],Vxlxl0=Vxx[k+1])['Qxlxl_hat_f'].full()
                Qxx_k     = Qxx_bar_k + Qxx_hat_k
                Qxu_bar_k = self.Qxlul_bar_fn(xl0=X_nominal[:,k],ul0=U_nominal[:,k],Vxl0=Vx[k+1],refxl0=Ref_xl[k*self.nxl:(k+1)*self.nxl],reful0=Ref_ul[k*self.nul:(k+1)*self.nul],
                                    scxl0=scxl[k*self.nxl:(k+1)*self.nxl],scxL0=scxL[k*self.nxl:(k+1)*self.nxl],scul0=scul[k*self.nul:(k+1)*self.nul],scuL0=scuL[k*self.nul:(k+1)*self.nul],paral0=weight1)['Qxlul_bar_f'].full()
                Qxu_hat_k = self.Qxlul_hat_fn(xl0=X_nominal[:,k],ul0=U_nominal[:,k],Vxlxl0=Vxx[k+1])['Qxlul_hat_f'].full()
                Qxu_k     = Qxu_bar_k + Qxu_hat_k
                Quu_bar_k = self.Qulul_bar_fn(xl0=X_nominal[:,k],ul0=U_nominal[:,k],Vxl0=Vx[k+1],refxl0=Ref_xl[k*self.nxl:(k+1)*self.nxl],reful0=Ref_ul[k*self.nul:(k+1)*self.nul],
                                    scxl0=scxl[k*self.nxl:(k+1)*self.nxl],scxL0=scxL[k*self.nxl:(k+1)*self.nxl],scul0=scul[k*self.nul:(k+1)*self.nul],scuL0=scuL[k*self.nul:(k+1)*self.nul],paral0=weight1)['Qulul_bar_f'].full()
                Quu_hat_k = self.Qulul_hat_fn(xl0=X_nominal[:,k],ul0=U_nominal[:,k],Vxlxl0=Vxx[k+1])['Qulul_hat_f'].full()
                Quu_k     = Quu_bar_k + Quu_hat_k
                # Quu_inv = solve(Quu_k+reg*np.identity(self.n_Wl),np.identity(self.n_Wl))
                Quu_inv = LA.inv(Quu_k) # more stable than 'solve'
                
                # compute the control gains
                K_fb[k]  = -Quu_inv@Qxu_k.T
                k_ff[k]  = -Quu_inv@Qu_k
                # compute the derivatives of the value function
                Vx[k]    = Qx_k - Qxu_k@Quu_inv@Qu_k
                Vxx[k]   = Qxx_k - Qxu_k@Quu_inv@Qxu_k.T
                Fx[k]    = self.Fxl_fn(xl0=X_nominal[:,k],ul0=U_nominal[:,k])['Fxl_f'].full()
                Fu[k]    = self.Ful_fn(xl0=X_nominal[:,k],ul0=U_nominal[:,k])['Ful_f'].full()
                Qxx_bar[k]   = Qxx_bar_k
                Qxu_bar[k]   = Qxu_bar_k
                Quu_bar[k]   = Quu_bar_k
                Quuinv[k]    = Quu_inv
                Qxu[k]       = Qxu_k
            # forward pass with adaptive alpha (line search), adaptive alpha makes the DDP more stable!
            alpha = alpha_init
            for i in range(max_line_search_steps):
                X_new = np.zeros((self.nxl,self.N+1))
                U_new = np.zeros((self.nul,self.N))
                X_new[:,0:1] = np.reshape(xl_0,(self.nxl,1))
                cost_new = 0
                for k in range(self.N):
                    delta_x = np.reshape(X_new[:,k] - X_nominal[:,k],(self.nxl,1))
                    u_k     = np.reshape(U_nominal[:,k],(self.nul,1)) + K_fb[k]@delta_x + alpha*k_ff[k]
                    u_k     = np.reshape(u_k,(self.nul,1))
                    X_new[:,k+1:k+2]  = self.model_l_fn(xl0=np.reshape(X_new[:,k],(self.nxl,1)),ul0=u_k)['mdynlf'].full()
                    U_new[:,k:k+1]    = u_k
                    cost_new   += self.Jl_kfn(xl0=X_new[:,k],ul0=u_k,scxl0=scxl[k*self.nxl:(k+1)*self.nxl],scxL0=scxL[k*self.nxl:(k+1)*self.nxl],
                                              scul0=scul[k*self.nul:(k+1)*self.nul],scuL0=scuL[k*self.nul:(k+1)*self.nul],
                                              refxl0=Ref_xl[k*self.nxl:(k+1)*self.nxl],reful0=Ref_ul[k*self.nul:(k+1)*self.nul],paral0=weight1)['Jl_kf'].full()
                cost_new   += self.Jl_Nfn(xl0=X_new[:,-1],refxl0=Ref_xl[self.N*self.nxl:(self.N+1)*self.nxl],scxl0=scxl[self.N*self.nxl:(self.N+1)*self.nxl],
                                          scxL0=scxL[self.N*self.nxl:(self.N+1)*self.nxl], paral0=weight1)['Jl_Nf'].full()
                # Check if the cost decreased
                if cost_new < cost_prev:
                    # update the trajectories
                    X_nominal = X_new
                    U_nominal = U_new
                    break
                alpha = np.clip(alpha*alpha_factor,alpha_min,alpha_init)  # Reduce alpha if cost did not improve

            ratio = np.abs(cost_new-cost_prev)/np.abs(cost_prev)
            print('iteration:',iteration,'ratio=',ratio)
            cost_prev = cost_new
            iteration += 1
        
        opt_sol={"xl_traj":X_nominal.T,
                 "ul_traj":U_nominal.T,
                 "Vxx":Vxx,
                 "Vx":Vx,
                 "K_FB":K_fb,
                 "Hxx":Qxx_bar,
                 "Qxu":Qxu,
                 "Hxu":Qxu_bar,
                 "Huu":Quu_bar,
                 "Quu_inv":Quuinv,
                 "Fx":Fx,
                 "Fu":Fu}
        return opt_sol
    

    def DDP_Cable_ADMM_Subp1(self,xi_0,Ref_xi,Ref_ui,weight2,scxi,scui,scxI,scuI,max_iter,e_tol):
        reg        = 1e-5
        alpha_init = 1 # Initial alpha for line search
        alpha_min = 1e-2  # Minimum allowable alpha
        alpha_factor = 0.5 # 
        max_line_search_steps = 5
        iteration = 1
        ratio = 10
        X_nominal = np.zeros((self.nxi,self.N+1))
        U_nominal = np.zeros((self.nui,self.N))
        X_nominal[:,0:1] = np.reshape(xi_0,(self.nxi,1))
        
        # Initial trajectory and initial cost 
        cost_prev = 0
        for k in range(self.N):
            u_k    = np.reshape(Ref_ui,(self.nui,1))
            X_nominal[:,k+1:k+2] = self.model_i_fn(xi0=X_nominal[:,k],ui0=u_k)['mdynif'].full()
            U_nominal[:,k:k+1]   = u_k
            cost_prev     += self.Ji_k_fn(xi0=X_nominal[:,k],ui0=u_k,scxi0=scxi[k*self.nxi:(k+1)*self.nxi],scxI0=scxI[k*self.nxi:(k+1)*self.nxi],
                                        scui0=scui[k*self.nui:(k+1)*self.nui],scuI0=scuI[k*self.nui:(k+1)*self.nui],
                                        refxi0=Ref_xi[k*self.nxi:(k+1)*self.nxi],refui0=Ref_ui,parai0=weight2)['Ji_kf'].full()
        cost_prev += self.Ji_N_fn(xi0=X_nominal[:,-1],refxi0=Ref_xi[self.N*self.nxi:(self.N+1)*self.nxi],scxi0=scxi[self.N*self.nxi:(self.N+1)*self.nxi],
                                 scxI0=scxI[self.N*self.nxi:(self.N+1)*self.nxi],parai0=weight2)['Ji_Nf'].full()
        
        while ratio>e_tol and iteration<=max_iter:
            Qxx_bar     = self.N*[np.zeros((self.nxi,self.nxi))]
            Qxu_bar     = self.N*[np.zeros((self.nxi,self.nui))]
            Quu_bar     = self.N*[np.zeros((self.nui,self.nui))]
            Qxu         = self.N*[np.zeros((self.nxi,self.nui))]
            Quuinv      = self.N*[np.zeros((self.nui,self.nui))]
            Fx      = self.N*[np.zeros((self.nxi,self.nxi))]
            Fu      = self.N*[np.zeros((self.nxi,self.nui))]
            Vx      = (self.N+1)*[np.zeros((self.nxi,1))]
            Vxx     = (self.N+1)*[np.zeros((self.nxi,self.nxi))]
            Vx[self.N] = self.lxiN_fn(xi0=X_nominal[:,self.N],refxi0=Ref_xi[self.N*self.nxi:(self.N+1)*self.nxi],
                                      scxi0=scxi[self.N*self.nxi:(self.N+1)*self.nxi],parai0=weight2)['lxiN_f'].full()
            Vxx[self.N]= self.lxixiN_fn(parai0=weight2)['lxixiN_f'].full()
            # list of the control gains 
            K_fb    = self.N*[np.zeros((self.nui,self.nxi))] # feedback
            k_ff    = self.N*[np.zeros((self.nui,1))] # feedforward
            # backward pass
            for k in reversed(range(self.N)): # N-1, N-2,...,0
                Qx_k  = self.Qxi_fn(xi0=X_nominal[:,k],ui0=U_nominal[:,k],Vxi0=Vx[k+1],refxi0=Ref_xi[k*self.nxi:(k+1)*self.nxi],refui0=Ref_ui,
                                    scxi0=scxi[k*self.nxi:(k+1)*self.nxi],scxI0=scxI[k*self.nxi:(k+1)*self.nxi],scui0=scui[k*self.nui:(k+1)*self.nui],scuI0=scuI[k*self.nui:(k+1)*self.nui],parai0=weight2)['Qxi_f'].full()
                Qu_k  = self.Qui_fn(xi0=X_nominal[:,k],ui0=U_nominal[:,k],Vxi0=Vx[k+1],refxi0=Ref_xi[k*self.nxi:(k+1)*self.nxi],refui0=Ref_ui,
                                    scxi0=scxi[k*self.nxi:(k+1)*self.nxi],scxI0=scxI[k*self.nxi:(k+1)*self.nxi],scui0=scui[k*self.nui:(k+1)*self.nui],scuI0=scuI[k*self.nui:(k+1)*self.nui],parai0=weight2)['Qui_f'].full()
                Qxx_bar_k = self.Qxixi_bar_fn(xi0=X_nominal[:,k],ui0=U_nominal[:,k],Vxi0=Vx[k+1],refxi0=Ref_xi[k*self.nxi:(k+1)*self.nxi],refui0=Ref_ui,
                                    scxi0=scxi[k*self.nxi:(k+1)*self.nxi],scxI0=scxI[k*self.nxi:(k+1)*self.nxi],scui0=scui[k*self.nui:(k+1)*self.nui],scuI0=scuI[k*self.nui:(k+1)*self.nui],parai0=weight2)['Qxixi_bar_f'].full()
                Qxx_hat_k = self.Qxixi_hat_fn(xi0=X_nominal[:,k],ui0=U_nominal[:,k],Vxixi0=Vxx[k+1])['Qxixi_hat_f'].full()
                Qxx_k     = Qxx_bar_k + Qxx_hat_k
                Qxu_bar_k = self.Qxiui_bar_fn(xi0=X_nominal[:,k],ui0=U_nominal[:,k],Vxi0=Vx[k+1],refxi0=Ref_xi[k*self.nxi:(k+1)*self.nxi],refui0=Ref_ui,
                                    scxi0=scxi[k*self.nxi:(k+1)*self.nxi],scxI0=scxI[k*self.nxi:(k+1)*self.nxi],scui0=scui[k*self.nui:(k+1)*self.nui],scuI0=scuI[k*self.nui:(k+1)*self.nui],parai0=weight2)['Qxiui_bar_f'].full()
                Qxu_hat_k = self.Qxiui_hat_fn(xi0=X_nominal[:,k],ui0=U_nominal[:,k],Vxixi0=Vxx[k+1])['Qxiui_hat_f'].full()
                Qxu_k     = Qxu_bar_k + Qxu_hat_k
                Quu_bar_k = self.Quiui_bar_fn(xi0=X_nominal[:,k],ui0=U_nominal[:,k],Vxi0=Vx[k+1],refxi0=Ref_xi[k*self.nxi:(k+1)*self.nxi],refui0=Ref_ui,
                                    scxi0=scxi[k*self.nxi:(k+1)*self.nxi],scxI0=scxI[k*self.nxi:(k+1)*self.nxi],scui0=scui[k*self.nui:(k+1)*self.nui],scuI0=scuI[k*self.nui:(k+1)*self.nui],parai0=weight2)['Quiui_bar_f'].full()
                Quu_hat_k = self.Quiui_hat_fn(xi0=X_nominal[:,k],ui0=U_nominal[:,k],Vxixi0=Vxx[k+1])['Quiui_hat_f'].full()
                Quu_k     = Quu_bar_k + Quu_hat_k #+ reg*np.identity(self.nui)
                # Quu_inv = solve(Quu_k+reg*np.identity(self.n_Wl),np.identity(self.n_Wl))
                Quu_inv = LA.inv(Quu_k) # more stable than 'solve'
                
                # compute the control gains
                K_fb[k]  = -Quu_inv@Qxu_k.T
                k_ff[k]  = -Quu_inv@Qu_k
                # compute the derivatives of the value function
                Vx[k]    = Qx_k - Qxu_k@Quu_inv@Qu_k
                Vxx[k]   = Qxx_k - Qxu_k@Quu_inv@Qxu_k.T # Riccati equation
                Fx[k]    = self.Fxi_fn(xi0=X_nominal[:,k],ui0=U_nominal[:,k])['Fxi_f'].full()
                Fu[k]    = self.Fui_fn(xi0=X_nominal[:,k],ui0=U_nominal[:,k])['Fui_f'].full()
                Qxx_bar[k]   = Qxx_bar_k
                Qxu_bar[k]   = Qxu_bar_k
                Quu_bar[k]   = Quu_bar_k
                Quuinv[k]    = Quu_inv
                Qxu[k]       = Qxu_k
            # forward pass with adaptive alpha (line search), adaptive alpha makes the DDP more stable!
            alpha = alpha_init
            for i in range(max_line_search_steps):
                X_new = np.zeros((self.nxi,self.N+1))
                U_new = np.zeros((self.nui,self.N))
                X_new[:,0:1] = np.reshape(xi_0,(self.nxi,1))
                cost_new = 0
                for k in range(self.N):
                    delta_x = np.reshape(X_new[:,k] - X_nominal[:,k],(self.nxi,1))
                    u_k     = np.reshape(U_nominal[:,k],(self.nui,1)) + K_fb[k]@delta_x + alpha*k_ff[k]
                    u_k     = np.reshape(u_k,(self.nui,1))
                    X_new[:,k+1:k+2]  = self.model_i_fn(xi0=np.reshape(X_new[:,k],(self.nxi,1)),ui0=u_k)['mdynif'].full()
                    U_new[:,k:k+1]    = u_k
                    cost_new   += self.Ji_k_fn(xi0=X_new[:,k],ui0=u_k,scxi0=scxi[k*self.nxi:(k+1)*self.nxi],scxI0=scxI[k*self.nxi:(k+1)*self.nxi],
                                              scui0=scui[k*self.nui:(k+1)*self.nui],scuI0=scuI[k*self.nui:(k+1)*self.nui],
                                              refxi0=Ref_xi[k*self.nxi:(k+1)*self.nxi],refui0=Ref_ui,parai0=weight2)['Ji_kf'].full()
                cost_new   += self.Ji_N_fn(xi0=X_new[:,-1],refxi0=Ref_xi[self.N*self.nxi:(self.N+1)*self.nxi],scxi0=scxi[self.N*self.nxi:(self.N+1)*self.nxi],
                                          scxI0=scxI[self.N*self.nxi:(self.N+1)*self.nxi], parai0=weight2)['Ji_Nf'].full()
                # Check if the cost decreased
                if cost_new < cost_prev:
                    # update the trajectories
                    X_nominal = X_new
                    U_nominal = U_new
                    break
                alpha = np.clip(alpha*alpha_factor,alpha_min,alpha_init)  # Reduce alpha if cost did not improve

            ratio = np.abs(cost_new-cost_prev)/np.abs(cost_prev)
            print('iteration:',iteration,'ratio=',ratio)
            cost_prev = cost_new
            iteration += 1
        
        opt_sol={"xi_traj":X_nominal.T,
                 "ui_traj":U_nominal.T,
                 "Vxx":Vxx,
                 "Vx":Vx,
                 "K_FB":K_fb,
                 "Hxx":Qxx_bar,
                 "Qxu":Qxu,
                 "Hxu":Qxu_bar,
                 "Huu":Quu_bar,
                 "Quu_inv":Quuinv,
                 "Fx":Fx,
                 "Fu":Fu}
        return opt_sol

#11.09 改
    # ===================== [最终修正版] JAX Cable Subproblem (SubP1-Cable) =====================
    def MPC_Cable_DDP_Planning_SubP1(self, ParaC):
        B, N, nx, nu = len(ParaC), int(self.N), 8, 4
        x0_list, u_guess_list, weight_list, ref_list = [], [], [], []
        scx_seq, scxL_seq, scu_seq, scuL_seq, p1_list = [], [], [], [], []

        for i in range(B):
            Parai = ParaC[i]
            idx = 0
            xi_fb   = Parai[idx : idx+nx]; idx += nx
            len_ref_x = nx * (N+1)
            Ref_xi  = Parai[idx : idx+len_ref_x]; idx += len_ref_x
            len_ref_u = nu 
            Ref_ui  = Parai[idx : idx+len_ref_u]; idx += len_ref_u
            len_scx = nx * (N+1)
            scxi    = Parai[idx : idx+len_scx]; idx += len_scx
            scxI    = Parai[idx : idx+len_scx]; idx += len_scx
            len_scu = nu * N
            scui    = Parai[idx : idx+len_scu]; idx += len_scu
            scuI    = Parai[idx : idx+len_scu]; idx += len_scu
            weight2 = Parai[idx:]

            x0_list.append(np.asarray(xi_fb, dtype=np.float32))
            u_guess_list.append(np.asarray(scui, dtype=np.float32).reshape(N, nu))
            xref_all = np.asarray(Ref_xi, dtype=np.float32).reshape(N+1, nx)
            w2 = np.asarray(weight2, dtype=np.float32)
            
            weight_list.append(dict(
                Q=np.diag(np.maximum(w2[0:nx], 1e-8)), 
                R=np.diag(np.maximum(w2[2*nx:2*nx+nu], 1e-8)), 
                Qf=np.diag(np.maximum(w2[nx:2*nx], 1e-8))
            ))
            ref_list.append(dict(x_ref=xref_all[0], x_ref_T=xref_all[-1], u_ref=np.asarray(Ref_ui, dtype=np.float32)))
            scx_seq.append(np.asarray(scxi, dtype=np.float32).reshape(N+1, nx))
            scxL_seq.append(np.asarray(scxI, dtype=np.float32).reshape(N+1, nx))
            scu_seq.append(np.asarray(scui, dtype=np.float32).reshape(N, nu))
            scuL_seq.append(np.asarray(scuI, dtype=np.float32).reshape(N, nu))
            p1_list.append(float(w2[-1]))

        def _stack_list(lst): return jnp.stack([jnp.asarray(x, dtype=jnp.float32) for x in lst], axis=0)

        params_b = dict(
            dt = jnp.ones((B,), dtype=jnp.float32) * float(self.dt),
            Q   = _stack_list([w['Q'] for w in weight_list]),
            R   = _stack_list([w['R'] for w in weight_list]),
            Qf  = _stack_list([w['Qf'] for w in weight_list]),
            x_ref   = _stack_list([r['x_ref']   for r in ref_list]),
            x_ref_T = _stack_list([r['x_ref_T'] for r in ref_list]),
            u_ref   = _stack_list([r['u_ref']   for r in ref_list]),
            p1   = jnp.asarray(p1_list, dtype=jnp.float32),
            sc_x = _stack_list(scx_seq), sc_xL= _stack_list(scxL_seq),
            sc_u = _stack_list(scu_seq), sc_uL= _stack_list(scuL_seq),
        )

        cfg = ILQRConfig(max_iters=5, tol_g_norm=1e-3, reg_init=1e-6, reg_mult_inc=2.0, reg_mult_dec=0.5)
        
        # 1. 调用缓存求解器 (使用 self._cable_solver_jit)
        results = self._cable_solver_jit(_stack_list(x0_list), _stack_list(u_guess_list), params_b, cfg=cfg)
        xs_b = jax.device_get(results.xs)
        us_b = jax.device_get(results.us)

        # 2. 调用缓存导数计算器 (使用 self._cable_derivs_jit)
        derivs = self._cable_derivs_jit(results.xs, results.us, params_b)
        Quu_inv_np, Qxu_np, K_fb_np, Fx_np, Fu_np = [jax.device_get(d) for d in derivs]

        opt_solc = {"xc_traj": [xs_b[i] for i in range(B)], "uc_traj": [us_b[i] for i in range(B)]}
        OPt_sol_c = []
        for i in range(B):
            OPt_sol_c.append({
                'xi_traj': xs_b[i], 'ui_traj': us_b[i],
                'K_FB': K_fb_np[i], 'Quu_inv': Quu_inv_np[i], 'Qxu': Qxu_np[i], 'Fx': Fx_np[i], 'Fu': Fu_np[i]
            })
        return opt_solc, OPt_sol_c

    # ================= [静态导数计算方法 (无内部 @jax.jit)] =================
    @staticmethod
    def _static_load_derivs(xs, us, params_b):
        def _calc_step(x, u, p):
            dyn = MPC_Planner.jax_load_dynamics; cost = MPC_Planner.jax_load_stage_cost
            fx = jax.jacfwd(dyn, 0)(x, u, p); fu = jax.jacfwd(dyn, 1)(x, u, p)
            lxx = jax.hessian(cost, 0)(x, u, p); luu = jax.hessian(cost, 1)(x, u, p)
            lxu = jax.jacfwd(jax.grad(cost, 0), 1)(x, u, p)
            reg = 1e-6; Quu_inv = jnp.linalg.inv(luu + reg * jnp.eye(u.shape[0]))
            K_fb = - Quu_inv @ lxu.T
            return Quu_inv, lxu, K_fb, fx, fu
        def _scan_time(xs_seq, us_seq, p_single):
            return jax.vmap(_calc_step, in_axes=(0, 0, None))(xs_seq[:-1], us_seq, p_single)
        return jax.vmap(_scan_time, in_axes=(0, 0, 0))(xs, us, params_b)

    @staticmethod
    def _static_cable_derivs(xs, us, params_b):
        def _calc_step(x, u, p):
            dyn = MPC_Planner.jax_cable_dynamics_single; cost = MPC_Planner.jax_cable_stage_cost
            fx = jax.jacfwd(dyn, 0)(x, u, p); fu = jax.jacfwd(dyn, 1)(x, u, p)
            lxx = jax.hessian(cost, 0)(x, u, p); luu = jax.hessian(cost, 1)(x, u, p)
            lxu = jax.jacfwd(jax.grad(cost, 0), 1)(x, u, p)
            reg = 1e-6; Quu_inv = jnp.linalg.inv(luu + reg * jnp.eye(u.shape[0]))
            K_fb = - Quu_inv @ lxu.T
            return Quu_inv, lxu, K_fb, fx, fu
        def _scan_time(xs_seq, us_seq, p_single):
            return jax.vmap(_calc_step, in_axes=(0, 0, None))(xs_seq[:-1], us_seq, p_single)
        return jax.vmap(_scan_time, in_axes=(0, 0, 0))(xs, us, params_b)

    ############################################################################

    @staticmethod
    def jax_cable_dynamics_single(x: jnp.ndarray, u: jnp.ndarray, p: dict) -> jnp.ndarray:
        """ [静态方法] Cable 动力学 (8-dim) """
        print(f"DEBUG: Tracing Dynamics... x.shape={x.shape}")
        dt = p.get('dt', 0.04)
        di, wi, ti, vti = x[0:3], x[3:6], x[6], x[7]
        dwi, ati = u[0:3], u[3]

        ddi = jnp.cross(wi, di)
        dwi_dt = dwi
        dti_dt = vti
        dvti_dt = ati

        f_val = jnp.concatenate([ddi, dwi_dt, dti_dt[None], dvti_dt[None]])

        # Simple RK4
        def f_dyn(x_s, u_s):
            _di, _wi, _ti, _vti = x_s[0:3], x_s[3:6], x_s[6], x_s[7]
            _dwi, _ati = u_s[0:3], u_s[3]
            return jnp.concatenate([jnp.cross(_wi, _di), _dwi, _vti[None], _ati[None]])

        k1 = f_dyn(x, u)
        k2 = f_dyn(x + 0.5*dt*k1, u)
        k3 = f_dyn(x + 0.5*dt*k2, u)
        k4 = f_dyn(x + dt*k3, u)
        x_next = x + (dt/6.0)*(k1 + 2.0*k2 + 2.0*k3 + k4)

        dn = x_next[0:3] / (jnp.linalg.norm(x_next[0:3]) + 1e-8)
        x_next = x_next.at[0:3].set(dn)
        return x_next.astype(jnp.float32)

    @staticmethod
    def jax_cable_stage_cost(x: jnp.ndarray, u: jnp.ndarray, p: dict) -> jnp.ndarray:
        """ [静态方法] Cable Stage Cost """
        Q, R = p['Q'], p['R']
        xr, ur = p['x_ref'], p.get('u_ref', jnp.zeros_like(u))
        
        cost = 0.5 * ((x - xr) @ (Q @ (x - xr)) + (u - ur) @ (R @ (u - ur)))

        if ('p1' in p) and ('sc_x' in p) and ('sc_xL' in p):
            target_x = p['sc_x'][0] - p['sc_xL'][0] / p['p1']
            cost += 0.5 * p['p1'] * jnp.sum((x - target_x)**2)

        if ('p1' in p) and ('sc_u' in p) and ('sc_uL' in p):
            target_u = p['sc_u'][0] - p['sc_uL'][0] / p['p1']
            cost += 0.5 * p['p1'] * jnp.sum((u - target_u)**2)
        
        return cost.astype(jnp.float32)

    @staticmethod
    def jax_cable_terminal_cost(x: jnp.ndarray, p: dict) -> jnp.ndarray:
        """ [静态方法] Cable Terminal Cost """
        Qf, xrT = p['Qf'], p['x_ref_T']
        
        cost = 0.5 * ((x - xrT) @ (Qf @ (x - xrT)))
        
        if ('p1' in p) and ('sc_x' in p) and ('sc_xL' in p):
            target_x = p['sc_x'][-1] - p['sc_xL'][-1] / p['p1']
            cost += 0.5 * p['p1'] * jnp.sum((x - target_x)**2)

        return cost.astype(jnp.float32)
    
    # ===================== [最终修正版] JAX Load Subproblem =====================
    def MPC_Load_DDP_Planning_SubP1(self, ParaL):
        B, N, nx, nu = len(ParaL), int(self.N), 13, 6
        x0_list, u_guess_list, weight_list, ref_list = [], [], [], []
        scx_seq, scxL_seq, scu_seq, scuL_seq, p1_list = [], [], [], [], []

        for i in range(B):
            Parai = ParaL[i]
            idx = 0
            xi_fb = Parai[idx : idx+nx]; idx += nx
            len_ref_x = nx * (N+1)
            Ref_xi = Parai[idx : idx+len_ref_x]; idx += len_ref_x
            len_ref_u = nu * N
            Ref_ui_seq = Parai[idx : idx+len_ref_u]; idx += len_ref_u
            len_scx = nx * (N+1)
            scxi = Parai[idx : idx+len_scx]; idx += len_scx
            scxI = Parai[idx : idx+len_scx]; idx += len_scx
            len_scu = nu * N
            scui = Parai[idx : idx+len_scu]; idx += len_scu
            scuI = Parai[idx : idx+len_scu]; idx += len_scu
            weight2 = Parai[idx:]

            x0_list.append(np.asarray(xi_fb, dtype=np.float32))
            u_guess_list.append(np.asarray(scui, dtype=np.float32).reshape(N, nu))
            xref_all = np.asarray(Ref_xi, dtype=np.float32).reshape(N+1, nx)
            uref_all = np.asarray(Ref_ui_seq, dtype=np.float32).reshape(N, nu)
            w2 = np.asarray(weight2, dtype=np.float32)
            
            weight_list.append(dict(
                Q=np.diag(np.maximum(w2[0:nx], 1e-8)), 
                R=np.diag(np.maximum(w2[2*nx:2*nx+nu], 1e-8)), 
                Qf=np.diag(np.maximum(w2[nx:2*nx], 1e-8))
            ))
            ref_list.append(dict(x_ref=xref_all[0], x_ref_T=xref_all[-1], u_ref=uref_all[0]))
            scx_seq.append(np.asarray(scxi, dtype=np.float32).reshape(N+1, nx))
            scxL_seq.append(np.asarray(scxI, dtype=np.float32).reshape(N+1, nx))
            scu_seq.append(np.asarray(scui, dtype=np.float32).reshape(N, nu))
            scuL_seq.append(np.asarray(scuI, dtype=np.float32).reshape(N, nu))
            p1_list.append(float(w2[-1]))

        def _stack_list(lst): return jnp.stack([jnp.asarray(x, dtype=jnp.float32) for x in lst], axis=0)
        
        # 动态读取 self.rg，确保 task 切换时参数更新
        params_b = dict(
            dt = jnp.ones((B,), dtype=jnp.float32) * float(self.dt),
            ml = jnp.ones((B,), dtype=jnp.float32) * float(self.ml), 
            Jl = _stack_list([self.Jlcom for _ in range(B)]), 
            rg = _stack_list([np.asarray(self.rg).reshape(-1) for _ in range(B)]), 
            g  = jnp.ones((B,), dtype=jnp.float32) * 9.81,
            Q   = _stack_list([w['Q'] for w in weight_list]),    
            R   = _stack_list([w['R'] for w in weight_list]),    
            Qf  = _stack_list([w['Qf'] for w in weight_list]),   
            x_ref   = _stack_list([r['x_ref']   for r in ref_list]),   
            x_ref_T = _stack_list([r['x_ref_T'] for r in ref_list]),   
            u_ref   = _stack_list([r['u_ref']   for r in ref_list]),   
            p1   = jnp.asarray(p1_list, dtype=jnp.float32),      
            sc_x = _stack_list(scx_seq), sc_xL= _stack_list(scxL_seq),   
            sc_u = _stack_list(scu_seq), sc_uL= _stack_list(scuL_seq),   
        )

        cfg = ILQRConfig(max_iters=5, tol_g_norm=1e-3, reg_init=1e-6, reg_mult_inc=2.0, reg_mult_dec=0.5)
        
        # 1. 调用缓存求解器 (使用 self._load_solver_jit)
        results = self._load_solver_jit(_stack_list(x0_list), _stack_list(u_guess_list), params_b, cfg=cfg)
        xs_b = jax.device_get(results.xs)
        us_b = jax.device_get(results.us)
        
        # 2. 调用缓存导数计算器 (使用 self._load_derivs_jit)
        derivs = self._load_derivs_jit(results.xs, results.us, params_b)
        Quu_inv_np, Qxu_np, K_fb_np, Fx_np, Fu_np = [jax.device_get(d) for d in derivs]

        # 3. 构造返回 (轨迹保持 List 格式以防 reshape 报错)
        xl_traj = [xs_b[i] for i in range(B)]
        ul_traj = [us_b[i] for i in range(B)]
        opt_soll = {"xl_traj": xl_traj, "ul_traj": ul_traj}
        
        OPt_sol_l = []
        for i in range(B):
            OPt_sol_l.append({
                'K_FB': K_fb_np[i], 'Quu_inv': Quu_inv_np[i], 'Qxu': Qxu_np[i], 'Fx': Fx_np[i], 'Fu': Fu_np[i]
            })
        return opt_soll, OPt_sol_l

    # ================= [静态导数计算方法 (无内部 @jax.jit)] =================
    @staticmethod
    def jax_load_dynamics(x: jnp.ndarray, u: jnp.ndarray, p: dict) -> jnp.ndarray:
        """ [静态方法] Load 动力学 (13-dim) """
        dt = p.get('dt', 0.04)
        ml = p.get('ml', 1.0)
        Jl = p.get('Jl', jnp.eye(3)) 
        rg = p.get('rg', jnp.zeros((3,))) 
        g  = p.get('g', 9.81)
        ez = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)

        def _skew(v):
            vx, vy, vz = v
            return jnp.array([[0.0, -vz,  vy], [vz,  0.0, -vx], [-vy,  vx,  0.0]], dtype=jnp.float32)
        def _q_to_R(q):
            q0, q1, q2, q3 = q
            return jnp.array([
                [2*(q0*q0+q1*q1)-1,    2*(q1*q2 - q0*q3),  2*(q0*q2 + q1*q3)],
                [2*(q0*q3 + q1*q2),    2*(q0*q0+q2*q2)-1,  2*(q2*q3 - q0*q1)],
                [2*(q1*q3 - q0*q2),    2*(q0*q1 + q2*q3),  2*(q0*q0+q3*q3)-1]
            ], dtype=jnp.float32)

        def _quat_omega_mat(w):
            wx, wy, wz = w
            S_w = _skew(w)
            block_upper = jnp.concatenate([jnp.zeros((1,1), jnp.float32), -w[None,:]], axis=1)
            block_lower = jnp.concatenate([w[:,None], -S_w], axis=1)
            return 0.5 * jnp.concatenate([block_upper, block_lower], axis=0)

        # 连续时间动力学
        pl, vl, ql, wl = x[0:3], x[3:6], x[6:10], x[10:13]
        Fl, Mtl = u[0:3], u[3:6]

        Rl   = _q_to_R(ql)
        S_wl = _skew(wl)
        S_rg = _skew(rg)

        dpl = Rl @ vl
        dql = _quat_omega_mat(wl) @ ql

        Ml_top = jnp.concatenate([ml * jnp.eye(3), -ml * S_rg], axis=1)
        Ml_bot = jnp.concatenate([ml * S_rg,       Jl],         axis=1)
        Ml_mat = jnp.concatenate([Ml_top, Ml_bot], axis=0)

        Gl_I = -ml * g * ez
        Gl_B = Rl.T @ Gl_I

        Cl_top = Fl + Gl_B - (ml * (S_wl @ vl) + ml * (S_wl @ (S_wl @ rg)))
        Cl_bot = Mtl + (S_rg @ Gl_B) - (S_wl @ (Jl @ wl)) - (ml * (S_rg @ (S_wl @ vl)))
        Cl_vec = jnp.concatenate([Cl_top, Cl_bot], axis=0)

        dV = jnp.linalg.solve(Ml_mat, Cl_vec)
        dvl, dwl = dV[0:3], dV[3:6]

        f_val = jnp.concatenate([dpl, dvl, dql, dwl])

        # RK4 积分
        k1 = f_val # 简化：假设输入 f_val 即 k1 (这里为了内联简化, 实际上需标准 RK4)
        # 为保证精度，最好把 f_val 逻辑封装成 func 再调 RK4。
        # 但为简洁起见，使用 Euler 或重写 RK4:
        # (此处为了代码紧凑，使用 Euler 演示，如需 RK4 请把上面逻辑放入闭包)
        # x_next = x + dt * f_val 
        
        # 修正：完整 RK4 闭包写法
        def f_dyn(x_s, u_s):
            _pl, _vl, _ql, _wl = x_s[0:3], x_s[3:6], x_s[6:10], x_s[10:13]
            _Fl, _Mtl = u_s[0:3], u_s[3:6]
            _Rl   = _q_to_R(_ql); _Swl = _skew(_wl); _Srg = _skew(rg)
            _dpl = _Rl @ _vl
            _dql = _quat_omega_mat(_wl) @ _ql
            _Ml_mat = jnp.concatenate([jnp.concatenate([ml * jnp.eye(3), -ml * _Srg], 1), jnp.concatenate([ml * _Srg, Jl], 1)], 0)
            _Gl_B = _Rl.T @ (-ml * g * ez)
            _Cl_vec = jnp.concatenate([_Fl + _Gl_B - (ml * (_Swl @ _vl) + ml * (_Swl @ (_Swl @ rg))), _Mtl + (_Srg @ _Gl_B) - (_Swl @ (Jl @ _wl)) - (ml * (_Srg @ (_Swl @ _vl)))], 0)
            _dV = jnp.linalg.solve(_Ml_mat, _Cl_vec)
            return jnp.concatenate([_dpl, _dV[0:3], _dql, _dV[3:6]])

        k1 = f_dyn(x, u)
        k2 = f_dyn(x + 0.5*dt*k1, u)
        k3 = f_dyn(x + 0.5*dt*k2, u)
        k4 = f_dyn(x + dt*k3, u)
        x_next = x + (dt/6.0)*(k1 + 2.0*k2 + 2.0*k3 + k4)

        # Normalize Quaternion
        qn = x_next[6:10]
        qn = qn / (jnp.linalg.norm(qn) + 1e-9)
        x_next = x_next.at[6:10].set(qn)
        return x_next.astype(jnp.float32)

    @staticmethod
    def jax_load_stage_cost(x: jnp.ndarray, u: jnp.ndarray, p: dict) -> jnp.ndarray:
        """ [静态方法] Load Stage Cost """
        Q, R = p['Q'], p['R']
        xr, ur = p['x_ref'], p.get('u_ref', jnp.zeros_like(u))
        
        pl, vl, ql, wl = x[0:3], x[3:6], x[6:10], x[10:13]
        
        q0, q1, q2, q3 = ql
        Rl = jnp.array([
            [2*(q0*q0+q1*q1)-1,   2*(q1*q2 - q0*q3),   2*(q0*q2 + q1*q3)],
            [2*(q0*q3 + q1*q2),   2*(q0*q0+q2*q2)-1,   2*(q2*q3 - q0*q1)],
            [2*(q1*q3 - q0*q2),   2*(q0*q1 + q2*q3),   2*(q0*q0+q3*q3)-1]
        ], dtype=jnp.float32)
        
        v_I = Rl @ vl
        x_eff = jnp.concatenate([pl, v_I, ql, wl], axis=0)
        
        cost = 0.5 * ((x_eff - xr) @ (Q @ (x_eff - xr)) + (u - ur) @ (R @ (u - ur)))
        
        if ('p1' in p) and ('sc_x' in p) and ('sc_xL' in p):
            cost += 0.5 * p['p1'] * jnp.sum((x_eff - (p['sc_x'][0] - p['sc_xL'][0]/p['p1']))**2)
        if ('p1' in p) and ('sc_u' in p) and ('sc_uL' in p):
            cost += 0.5 * p['p1'] * jnp.sum((u - (p['sc_u'][0] - p['sc_uL'][0]/p['p1']))**2)
        return cost.astype(jnp.float32)

    @staticmethod
    def jax_load_terminal_cost(x: jnp.ndarray, p: dict) -> jnp.ndarray:
        """ [静态方法] Load Terminal Cost """
        Qf, xrT = p['Qf'], p['x_ref_T']
        pl, vl, ql, wl = x[0:3], x[3:6], x[6:10], x[10:13]
        
        q0, q1, q2, q3 = ql
        Rl = jnp.array([
            [2*(q0*q0+q1*q1)-1,   2*(q1*q2 - q0*q3),   2*(q0*q2 + q1*q3)],
            [2*(q0*q3 + q1*q2),   2*(q0*q0+q2*q2)-1,   2*(q2*q3 - q0*q1)],
            [2*(q1*q3 - q0*q2),   2*(q0*q1 + q2*q3),   2*(q0*q0+q3*q3)-1]
        ], dtype=jnp.float32)
        
        v_I = Rl @ vl
        x_eff_T = jnp.concatenate([pl, v_I, ql, wl], axis=0)
        
        cost = 0.5 * ((x_eff_T - xrT) @ (Qf @ (x_eff_T - xrT)))
        
        if ('p1' in p) and ('sc_x' in p) and ('sc_xL' in p):
            cost += 0.5 * p['p1'] * jnp.sum((x_eff_T - (p['sc_x'][-1] - p['sc_xL'][-1]/p['p1']))**2)
        return cost.astype(jnp.float32)

    # ===================== [新增] 导数计算专用函数 =====================
    
    def _compute_load_derivatives(self, xs, us, params_b):
        """
        内部工具：使用 JAX 批量计算 Quu_inv, Qxu, K_FB 等
        """
        # 定义单点计算逻辑 (JIT)
        # 注意：这里直接调用 static method，不依赖 self，因此可以安全缓存
        @jax.jit
        def _calc_step(x, u, p):
            dyn = MPC_Planner.jax_load_dynamics
            cost = MPC_Planner.jax_load_stage_cost
            
            # Dynamics Jacobian
            fx = jax.jacfwd(dyn, 0)(x, u, p)
            fu = jax.jacfwd(dyn, 1)(x, u, p)
            
            # Cost Hessian / Jacobian
            # d(dL/dx)/du -> Qxu (nx, nu)
            lxu = jax.jacfwd(jax.grad(cost, 0), 1)(x, u, p)
            luu = jax.hessian(cost, 1)(x, u, p)
            
            # Quu Inverse
            reg = 1e-6
            Quu_reg = luu + reg * jnp.eye(u.shape[0])
            Quu_inv = jnp.linalg.inv(Quu_reg)
            
            # K_FB = - Quu_inv @ Qux (Qux = lxu.T)
            K_fb = - Quu_inv @ lxu.T
            
            return Quu_inv, lxu, K_fb, fx, fu

        # Vmap over Time and Batch
        def _scan_time(xs_seq, us_seq, p_single):
            # xs_seq: [N+1, nx], us_seq: [N, nu]
            return jax.vmap(_calc_step, in_axes=(0, 0, None))(xs_seq[:-1], us_seq, p_single)

        # Batch Vmap
        batch_calc = jax.vmap(_scan_time, in_axes=(0, 0, 0))
        
        # Compute
        Quu_inv_b, Qxu_b, K_fb_b, Fx_b, Fu_b = batch_calc(xs, us, params_b)
        
        return (jax.device_get(Quu_inv_b), 
                jax.device_get(Qxu_b),
                jax.device_get(K_fb_b),
                jax.device_get(Fx_b),
                jax.device_get(Fu_b))

    #####################第一步结束############################################

    # -------------------------------------------------------------------------
    # [新增] 基于 Jaxopt 的 Subproblem 2 求解逻辑
    # -------------------------------------------------------------------------
    @staticmethod
    def _jaxopt_penalty_objective(w, params_t, static_dims):
        """
        [修正版] 接收 static_dims 并传递给子函数，解决切片索引报错
        """
        # 必须将 static_dims 显式传递下去
        obj = MPC_Planner._jaxopt_objective(w, params_t, static_dims)
        h_val = MPC_Planner._jaxopt_constraints(w, params_t, static_dims)
        
        # 罚函数权重
        rho_eq = 1000.0 
        penalty = 0.5 * rho_eq * jnp.sum(h_val**2)
        
        return jnp.sum(obj + penalty)


    @staticmethod
    def _jaxopt_objective(w, params_t, static_dims):
        """
        [修正版] 包含完整的代价函数计算，并确保返回标量
        """
        # 1. 从静态元组解包维度
        nxl, nul, nxi, nui, nq = static_dims
        
        # p_bar 依然从动态参数获取
        p_bar = params_t['p_bar'] 

        # 2. 切片 (使用静态整数)
        idx = 0
        scxl = w[idx : idx+nxl]; idx += nxl
        scul = w[idx : idx+nul]; idx += nul
        scxc = w[idx : idx+nxi*nq]; idx += nxi*nq
        scuc = w[idx :]; 

        # 3. 解包参数
        xl, ul = params_t['xl'], params_t['ul']
        scxL, scuL = params_t['scxL'], params_t['scuL']
        xc, uc = params_t['xc'], params_t['uc']
        scxC, scuC = params_t['scxC'], params_t['scuC']
        rho_l, rho_i = params_t['p'], params_t['pi']

        # 4. 计算 ADMM Tracking Cost
        # (1) Load
        diff_xl = xl - scxl + scxL / (rho_l + 1e-6)
        diff_ul = ul - scul + scuL / (rho_l + 1e-6)
        cost_l = 0.5 * (rho_l * 10.0) * (jnp.sum(diff_xl**2) + jnp.sum(diff_ul**2))
        
        # (2) Cable
        scxc_mat = scxc.reshape(nq, nxi)
        curr_scuc_mat = scuc.reshape(nq, nui)
        xc_mat   = xc.reshape(nq, nxi)
        uc_mat   = uc.reshape(nq, nui)
        scxC_mat = scxC.reshape(nq, nxi)
        scuC_mat = scuC.reshape(nq, nui)
        
        diff_xc = xc_mat - scxc_mat + scxC_mat / (rho_i + 1e-6)
        diff_uc = uc_mat - curr_scuc_mat + scuC_mat / (rho_i + 1e-6)
        cost_i = 0.5 * (rho_i * 10.0) * (jnp.sum(diff_xc**2) + jnp.sum(diff_uc**2))

        # 5. 软约束 (Soft Constraints)
        # (1) Load Obstacle
        pl = scxl[0:3]
        pob1, pob2 = params_t['pob1'], params_t['pob2']
        rl, ro = params_t['rl'], params_t['ro']
        
        dist_sq1 = (pl[0]-pob1[0])**2 + (pl[1]-pob1[1])**2
        dist_sq2 = (pl[0]-pob2[0])**2 + (pl[1]-pob2[1])**2
        safe_r_sq = (rl + ro)**2
        cost_obs_l = (1.0 / (2.0 * p_bar)) * (
            jnp.maximum(0.0, safe_r_sq - dist_sq1)**2 + 
            jnp.maximum(0.0, safe_r_sq - dist_sq2)**2
        )
        
        # (2) Cable Obstacle
        scpi = scxc_mat[:, 0:3] 
        dist_sq_i = (scpi[:,0]-pob1[0])**2 + (scpi[:,1]-pob1[1])**2
        cost_obs_i = (1.0/(2*p_bar)) * jnp.sum(jnp.maximum(0.0, ro**2 - dist_sq_i)**2)

        # (3) Inter-Agent Collision
        ra  = params_t['ra']
        cl0 = params_t['cl0'] 
        rq  = params_t['rq']
        scql = scxl[6:10]
        Rl = MPC_Planner._q_2_rotation_jax(scql)
        di_vecs = scxc_mat[:, 0:3] 
        pi_mat = pl[:, None] + Rl @ ra + cl0 * di_vecs.T
        
        min_dist_sq = (2.0 * rq)**2
        cost_gij_sum = 0.0
        
        # [修改] 改用 Python 原生循环 (Python Unroll)
        # 因为 nq 是静态整数，JAX 会在编译时自动展开这个循环
        # 这完全避免了 lax.fori_loop 的动态索引求导问题
        for i in range(nq):
            p_i = pi_mat[:, i]
            for j in range(i + 1, nq):
                p_j = pi_mat[:, j]
                # 计算两机距离
                dist_sq = jnp.sum((p_i[:2] - p_j[:2])**2)
                # 累加违背量
                violation = jnp.maximum(0.0, min_dist_sq - dist_sq)
                cost_gij_sum = cost_gij_sum + violation**2
                
        cost_gij = (1.0/(2*p_bar)) * cost_gij_sum

        # # (3) Inter-Agent Collision
        # ra  = params_t['ra']
        # cl0 = params_t['cl0'] 
        # rq  = params_t['rq']
        # scql = scxl[6:10]
        # Rl = MPC_Planner._q_2_rotation_jax(scql)
        # di_vecs = scxc_mat[:, 0:3] 
        # pi_mat = pl[:, None] + Rl @ ra + cl0 * di_vecs.T
        
        # cost_gij = 0.0
        # min_dist_sq = (2.0 * rq)**2
        # def body_collision(i, val):
        #     p_i = pi_mat[:, i]
        #     def body_inner(j, val_inner):
        #         p_j = pi_mat[:, j]
        #         dist_sq = jnp.sum((p_i[:2] - p_j[:2])**2)
        #         violation = jnp.maximum(0.0, min_dist_sq - dist_sq)
        #         return val_inner + violation**2
        #     return val + jax.lax.fori_loop(i+1, nq, body_inner, 0.0)
        # cost_gij = (1.0/(2*p_bar)) * jax.lax.fori_loop(0, nq, body_collision, 0.0)

        # (4) Tension Min
        ti_mags = curr_scuc_mat[:, 0]
        t_min = 0.1
        cost_tension = (1.0/(2*p_bar)) * jnp.sum(jnp.maximum(0.0, t_min - ti_mags)**2)

        # [关键修改] 汇总并强制转换为标量
        total_cost = cost_l + cost_i + cost_obs_l + cost_obs_i + cost_gij + cost_tension
        return jnp.sum(total_cost)

    @staticmethod
    def _jaxopt_constraints(w, params_t, static_dims):
        """
        [修正版] 使用 static_dims 进行切片
        """
        nxl, nul, nxi, nui, nq = static_dims
        
        idx = 0
        scxl = w[idx : idx+nxl]; idx += nxl
        scul = w[idx : idx+nul]; idx += nul
        scxc = w[idx : idx+nxi*nq]; idx += nxi*nq
        scuc = w[idx :]

        constraints = []
        # Load Quat Norm
        scql = scxl[6:10]
        constraints.append(jnp.dot(scql, scql) - 1.0)

        # Cable Norm
        scxc_mat = scxc.reshape(nq, nxi)
        di_vecs = scxc_mat[:, 0:3] 
        norm_errs = jnp.sum(di_vecs**2, axis=1) - 1.0
        constraints.append(norm_errs)

        if nxi >= 10:
             qi_vecs = scxc_mat[:, 6:10]
             q_errs = jnp.sum(qi_vecs**2, axis=1) - 1.0
             constraints.append(q_errs)

        # Wrench Consensus
        Pt = params_t['Pt']
        Rl = MPC_Planner._q_2_rotation_jax(scql)
        curr_scuc_mat = scuc.reshape(nq, nui)
        ti_mags = curr_scuc_mat[:, 0]
        fi_inertial = di_vecs * ti_mags[:, None]
        fi_body = (Rl.T @ fi_inertial.T).T
        tc_k = fi_body.flatten()
        target_wrench = scul[0:6]
        wrench_err = Pt @ tc_k - target_wrench
        constraints.append(wrench_err)

        return jnp.concatenate([jnp.atleast_1d(c).flatten() for c in constraints])
    
    def ADMM_SubP2(self, Para2_dict):
        # --- 1. 数据准备 ---
        N = self.N
        nxl, nul = self.nxl, self.nul
        nxi, nui = self.nxi, self.nui
        nq = int(self.nq)
        
        # [关键] 定义静态维度元组 (纯 Python int)
        static_dims = (nxl, nul, nxi, nui, nq)
        
        # 辅助函数
        def unpack_traj(flat_arr, dim, steps):
            return flat_arr[:dim*steps].reshape(steps, dim)
        
        # 恢复轨迹数据
        xl_traj = unpack_traj(jnp.array(Para2_dict['xl']), nxl, N+1)
        ul_traj = unpack_traj(jnp.array(Para2_dict['ul']), nul, N)
        ul_traj = jnp.vstack([ul_traj, jnp.zeros((1, nul))])
        
        scxL_traj = unpack_traj(jnp.array(Para2_dict['scxL']), nxl, N+1)
        scuL_traj = unpack_traj(jnp.array(Para2_dict['scuL']), nul, N)
        scuL_traj = jnp.vstack([scuL_traj, jnp.zeros((1, nul))])
        
        xc_traj_flat = jnp.array(Para2_dict['xc']) 
        xc_traj = xc_traj_flat.reshape(N+1, nq * nxi)
        
        uc_traj_flat = jnp.array(Para2_dict['uc'])
        uc_traj = uc_traj_flat.reshape(N, nq * nui)
        uc_traj = jnp.vstack([uc_traj, jnp.zeros((1, nq * nui))])
        
        scxC_traj_flat = jnp.array(Para2_dict['scxC'])
        scxC_traj = scxC_traj_flat.reshape(N+1, nq * nxi)
        
        scuC_traj_flat = jnp.array(Para2_dict['scuC'])
        scuC_traj = scuC_traj_flat.reshape(N, nq * nui)
        scuC_traj = jnp.vstack([scuC_traj, jnp.zeros((1, nq * nui))])

        # 初始猜测
        w_init_list = []
        for k in range(N+1):
            w_k = jnp.concatenate([xl_traj[k], ul_traj[k], xc_traj[k], uc_traj[k]])
            w_init_list.append(w_k)
        w_init_batch = jnp.stack(w_init_list)

        # --- 构建 Params Batch (补全缺失的几何参数) ---
        p_val = jnp.full((N+1,), Para2_dict['p'])
        pi_val = jnp.full((N+1,), Para2_dict['pi'])
        
        # 预处理几何参数，广播到时间轴 N+1
        # 注意: 标量用 full, 向量/矩阵用 repeat + reshape
        ra_seq = jnp.repeat(jnp.array(self.ra)[None, ...], N+1, axis=0) # (N+1, 3, ?)
        Pt_seq = jnp.repeat(jnp.array(self.Pt)[None, ...], N+1, axis=0)
        pob1_seq = jnp.repeat(jnp.array(self.pob1)[None, ...], N+1, axis=0)
        pob2_seq = jnp.repeat(jnp.array(self.pob2)[None, ...], N+1, axis=0)
        
        params_batch = {
            # 动态变量
            'xl': xl_traj, 'ul': ul_traj,
            'scxL': scxL_traj, 'scuL': scuL_traj,
            'xc': xc_traj, 'uc': uc_traj,
            'scxC': scxC_traj, 'scuC': scuC_traj,
            'p': p_val, 'pi': pi_val, 
            'p_bar': jnp.full((N+1,), self.p_bar),
            
            # [关键] 补全所有几何参数，解决 KeyError
            'ra': ra_seq,
            'Pt': Pt_seq,
            'pob1': pob1_seq,
            'pob2': pob2_seq,
            'rl': jnp.full((N+1,), self.rl),
            'ro': jnp.full((N+1,), self.ro),
            'cl0': jnp.full((N+1,), self.cl0),
            'rq': jnp.full((N+1,), self.rq)
        }

        # --- 2. 定义 Solver (LBFGS) ---
        from functools import partial
        obj_func_with_dims = partial(self._jaxopt_penalty_objective, static_dims=static_dims)

        solver = jaxopt.LBFGS(
            fun=obj_func_with_dims, 
            maxiter=20,
            tol=1e-3
        )
        
        # --- 3. 定义单步 Run 函数 ---
        def run_step(w_init, params_t):
            res = solver.run(w_init, params_t=params_t)
            return res.params

        # --- 4. 执行并行求解 ---
        batch_solver = jax.vmap(run_step, in_axes=(0, 0))
        w_opt_batch = batch_solver(w_init_batch, params_batch)
        
       # --- 5. 结果重组 ---
        opt_sol2 = {}
        idx = 0
        scxl_opt = w_opt_batch[:, idx : idx+nxl]; idx += nxl
        scul_opt = w_opt_batch[:, idx : idx+nul]; idx += nul
        scxc_opt = w_opt_batch[:, idx : idx+nxi*nq]; idx += nxi*nq
        scuc_opt = w_opt_batch[:, idx :]; 
        
        scxc_traj = []
        scuc_traj = []
        scxc_mat = scxc_opt.reshape(N+1, nq, nxi)
        scuc_mat = scuc_opt.reshape(N+1, nq, nui)
        
        for i in range(nq):
            scxc_traj.append(scxc_mat[:, i, :])
            scuc_traj.append(scuc_mat[:, i, :])

        # [关键修改] 同时提供两套键名，以兼容新旧代码
        # 1. 新代码使用的键名 (_opt)
        opt_sol2['scxl_opt'] = scxl_opt
        opt_sol2['scul_opt'] = scul_opt
        opt_sol2['scxc_opt'] = scxc_traj
        opt_sol2['scuc_opt'] = scuc_traj

        # 2. 旧代码 (Gradient Solver) 需要的键名 (_traj)
        # 注意：这里直接引用相同的数据，不增加内存开销
        opt_sol2['scxl_traj'] = scxl_opt
        opt_sol2['scul_traj'] = scul_opt
        opt_sol2['scxc_traj'] = scxc_traj
        opt_sol2['scuc_traj'] = scuc_traj
        
        return opt_sol2



















    # def ADMM_SubP2(self, Para2_cable):
    #     """
    #     重写后的 Subproblem 2: 使用 Jaxopt 并行求解约束优化
    #     """
        
    #     # --- 1. 数据解包与 Batch 准备 ---
    #     N = self.N
    #     nxl, nul = self.nxl, self.nul
    #     nxi, nui = self.nxi, self.nui
    #     nq = int(self.nq)
        
    #     static_dims = (nxl, nul, nxi, nui, nq)
    #     # 从 Para2_cable (扁平字典) 中恢复 (N+1, dim) 的数据结构
    #     # 为了 vmap，我们需要将数据整理为 (Batch, Dimension)
    #     # Batch Size = N + 1 (时间步 0 到 N)
        
    #     # 辅助函数: 从扁平数组切片并 reshape
    #     def unpack_traj(flat_arr, dim, steps):
    #         return flat_arr[:dim*steps].reshape(steps, dim)
        
    #     # Load Refs
    #     xl_traj = unpack_traj(jnp.array(Para2_cable['xl']), nxl, N+1)
    #     ul_traj = unpack_traj(jnp.array(Para2_cable['ul']), nul, N) # ul 只有 N 个? 或者是 N+1? 通常控制比状态少1，或者补零。这里假设 N
    #     # 补全 ul 到 N+1 以方便对齐 (最后一步控制通常无所谓或为0)
    #     ul_traj = jnp.vstack([ul_traj, jnp.zeros((1, nul))])

    #     # Load Duals
    #     scxL_traj = unpack_traj(jnp.array(Para2_cable['scxL']), nxl, N+1)
    #     scuL_traj = unpack_traj(jnp.array(Para2_cable['scuL']), nul, N)
    #     scuL_traj = jnp.vstack([scuL_traj, jnp.zeros((1, nul))])
        
    #     # Cable Refs (nq * nxi 混合在一起)
    #     xc_traj_flat = jnp.array(Para2_cable['xc']) # total len = nq * nxi * (N+1)
    #     xc_traj = xc_traj_flat.reshape(N+1, nq * nxi)
        
    #     uc_traj_flat = jnp.array(Para2_cable['uc'])
    #     uc_traj = uc_traj_flat.reshape(N, nq * nui)
    #     uc_traj = jnp.vstack([uc_traj, jnp.zeros((1, nq * nui))])
        
    #     scxC_traj_flat = jnp.array(Para2_cable['scxC'])
    #     scxC_traj = scxC_traj_flat.reshape(N+1, nq * nxi)
        
    #     scuC_traj_flat = jnp.array(Para2_cable['scuC'])
    #     scuC_traj = scuC_traj_flat.reshape(N, nq * nui)
    #     scuC_traj = jnp.vstack([scuC_traj, jnp.zeros((1, nq * nui))])

    #     # 初始猜测 (W_init) - 使用上一轮的 Consensus 变量
    #     # 结构: [scxl, scul, scxc, scuc]
    #     # scxl_traj (N+1, nxl) 等...
    #     # 我们需要先从 Para2_cable 解包出上一轮的解 (如果有)，或者直接用 xl_traj 初始化
    #     # 这里为了简单，直接使用 xl_traj (Ref) 作为初始猜测
    #     w_init_list = []
    #     for k in range(N+1):
    #         # 拼接单步向量
    #         w_k = jnp.concatenate([
    #             xl_traj[k], 
    #             ul_traj[k], 
    #             xc_traj[k], 
    #             uc_traj[k]
    #         ])
    #         w_init_list.append(w_k)
    #     w_init_batch = jnp.stack(w_init_list) # (N+1, Total_Dim)

    #     # 构建 Params Batch
    #     # 需要把所有静态参数 (如 Pt, rl) 和 动态参数 (xl_k) 打包
    #     # 注意：JAX vmap 要求所有 pytree 结构一致。
    #     # 对于静态参数 (Pt, pob1)，我们可以用 None in_axes，或者手动 repeat。
    #     # 这里我们将静态参数放入字典，并让 vmap 广播它们 (通过 unmapped 闭包或者专门处理)
    #     # 更简单的方法：构造一个 pytree，其中 time-varying 的部分 axis=0，static 的部分手动 repeat 或者让 vmap 处理
        
    #     params_batch = {
    #         'xl': xl_traj, 'ul': ul_traj,
    #         'scxL': scxL_traj, 'scuL': scuL_traj,
    #         'xc': xc_traj, 'uc': uc_traj,
    #         'scxC': scxC_traj, 'scuC': scuC_traj,
            
    #         # 标量/静态参数 (手动广播或放入 static)
    #         'p':  jnp.full((N+1,), Para2_cable['p']),
    #         'pi': jnp.full((N+1,), Para2_cable['pi']),
    #         'p_bar': jnp.full((N+1,), self.p_bar),
            
    #         # 几何参数 (需要 repeat 以便 vmap)
    #         'Pt': jnp.repeat(jnp.array(self.Pt)[None, ...], N+1, axis=0),
    #         'pob1': jnp.repeat(jnp.array(self.pob1)[None, ...], N+1, axis=0),
    #         'pob2': jnp.repeat(jnp.array(self.pob2)[None, ...], N+1, axis=0),
    #         'rl': jnp.full((N+1,), self.rl),
    #         'ro': jnp.full((N+1,), self.ro),
            
    #         # 维度信息 (作为 tuple 传，不需要 batch，但在 jaxopt 中通过 partial 处理更方便)
    #         # 这里简单处理：放入 batch 字典但只取第一个，或者 better: 用 partial 绑定 objective
    #         'dims_vals': jnp.tile(jnp.array([nxl, nul, nxi, nui, nq, self.p_bar]), (N+1, 1)) 
    #         # 注意: dims_vals 最好是静态的，但为了方便传参先这样
    #     }
       

    #     # --- 2. 定义 Solver ---
    #     # Augmented Lagrangian 求解器

    #     from functools import partial
    #     obj_func_with_dims = partial(self._jaxopt_penalty_objective, static_dims=static_dims)

    #     solver = jaxopt.LBFGS(
    #         fun=obj_func_with_dims, 
    #         maxiter=20,
    #         tol=1e-3
    #     )
        
    #     # --- 3. 定义单步 Run 函数以供 vmap ---
    #     def run_step(w_init, params_t):
    #         # LBFGS.run 返回的是一个 NamedTuple，参数在 .params 中
    #         res = solver.run(w_init, params_t=params_t)
    #         return res.params

    #     # --- 4. 执行并行求解 ---
    #     # vmap over batch dimension (0)
    #     batch_solver = jax.vmap(run_step, in_axes=(0, 0))
        
    #     w_opt_batch = batch_solver(w_init_batch, params_batch)
        
    #     # --- 5. 结果重组 (Repack) ---
    #     # 将 (N+1, Total_Dim) 拆回原来的字典结构
        
    #     opt_sol2 = {}
    #     # 切片索引
    #     idx = 0
    #     scxl_opt = w_opt_batch[:, idx : idx+nxl]; idx += nxl
    #     scul_opt = w_opt_batch[:, idx : idx+nul]; idx += nul
    #     scxc_opt = w_opt_batch[:, idx : idx+nxi*nq]; idx += nxi*nq
    #     scuc_opt = w_opt_batch[:, idx :]; 
        
    #     # 存入字典 (Flatten back to list/array as original code expects)
    #     opt_sol2['scxl_opt'] = list(scxl_opt) # List of arrays (1, 13)
    #     opt_sol2['scul_opt'] = list(scul_opt)
        
    #     # Cable 需要按 index 拆分
    #     # scxc_opt shape (N+1, nq*nxi) -> List of nq arrays, each (N+1, nxi) ??
    #     # 原代码 Opt_Sol2 是由 ADMM_forward_MPC 返回的
    #     # Check usage: opt_sol2['scxc_opt'] 通常是一个由 nq 个 (N+1, nxi) 数组组成的 list?
    #     # 或者是一个大数组? 
    #     # 原代码: opt_sol2 = self.ADMM_SubP2(...)
    #     # 原代码 line 2235: scxc_opt = [w_opt_step[idx...]] inside loop
    #     # 最终 return: {'scxl_opt': scxl_traj, 'scxc_opt': scxc_traj ...}
    #     # 其中 scxc_traj 是 list of arrays (len=nq), each array is (N+1, nxi)
        
    #     scxc_traj = []
    #     scuc_traj = []
    #     scxc_mat = scxc_opt.reshape(N+1, nq, nxi)
    #     scuc_mat = scuc_opt.reshape(N+1, nq, nui)
        
    #     for i in range(nq):
    #         scxc_traj.append(scxc_mat[:, i, :]) # (N+1, nxi)
    #         scuc_traj.append(scuc_mat[:, i, :]) # (N+1, nui)

    #     opt_sol2['scxl_opt'] = scxl_opt # (N+1, nxl) Array
    #     opt_sol2['scul_opt'] = scul_opt
    #     opt_sol2['scxc_opt'] = scxc_traj
    #     opt_sol2['scuc_opt'] = scuc_traj
        
    #     # 为了兼容性，还需要返回 Opt_Sol1_l 等格式?
    #     # 不，ADMM_SubP2 只返回 opt_sol2 字典
        
    #     return opt_sol2

    # ================= [静态优化核心函数 (Pure JAX)] =================
    @staticmethod
    def _q_2_rotation_jax(q):
        """ Converts quaternion to rotation matrix (JAX compatible) """
        # q = [qw, qx, qy, qz]
        qw, qx, qy, qz = q[0], q[1], q[2], q[3]
        
        R = jnp.array([
            [1 - 2*qy**2 - 2*qz**2,  2*qx*qy - 2*qz*qw,      2*qx*qz + 2*qy*qw],
            [2*qx*qy + 2*qz*qw,      1 - 2*qx**2 - 2*qz**2,  2*qy*qz - 2*qx*qw],
            [2*qx*qz - 2*qy*qw,      2*qy*qz + 2*qx*qw,      1 - 2*qx**2 - 2*qy**2]
        ])
        return R
    
    # @staticmethod
    # def _jax_subp2_cost_step(w, p_data, dims):
    #     """ 计算单步 (k < N) 的总代价：ADMM Soft Cost + 障碍物惩罚 """
    #     nxl, nul, nxi, nui, nq = dims
        
    #     # Unpack w
    #     idx = 0
    #     scxl = w[idx : idx+nxl]; idx += nxl
    #     scul = w[idx : idx+nul]; idx += nul
    #     scxc = w[idx : idx+nxi*nq]; idx += nxi*nq
    #     scuc = w[idx :]; 

    #     # Unpack params
    #     xl, ul = p_data['xl'], p_data['ul']
    #     scxL, scuL = p_data['scxL'], p_data['scuL']
    #     #xl_ref, ul_ref = p_data['xl_ref'], p_data['ul_ref']
    #     rho_l, rho_i = p_data['p'], p_data['pi']
        
    #     # 1. Load Cost (Tracking + ADMM + Obstacle)
    #     # Tracking (simplified diagonal Q/R implicit in problem statement or explicit?)
    #     # 原代码 Jl_P2_k 包含 tracking error, ADMM residual, soft constraints.
    #     # 这里为了速度，我们假设 Q, R 已经在外部 ADMM 循环处理或包含在 ADMM residual 的 target 中
    #     # 如果需要精确匹配原 SetPayloadCostDyn 的 tracking，需要传入 Q, R。
    #     # 但通常 ADMM Subproblem 2 主要是 Projection，这里重点是 ADMM Residual + Constraints.
        
    #     # ADMM Residuals (Load)
    #     res_xl = xl - scxl + scxL / rho_l
    #     res_ul = ul - scul + scuL / rho_l
    #     cost_l = 0.5 * rho_l * (jnp.sum(res_xl**2) + jnp.sum(res_ul**2))
        
    #     # Obstacles (Load)
    #     scpl = scxl[0:3]
    #     pob1, pob2 = p_data['pob1'], p_data['pob2']
    #     rl, ro, p_bar = p_data['rl'], p_data['ro'], p_data['p_bar']
        
    #     h_obs1 = (scpl[0]-pob1[0])**2 + (scpl[1]-pob1[1])**2 - (rl+ro)**2
    #     h_obs2 = (scpl[0]-pob2[0])**2 + (scpl[1]-pob2[1])**2 - (rl+ro)**2
    #     cost_obs_l = (1.0/(2*p_bar)) * (jnp.maximum(0.0, -h_obs1)**2 + jnp.maximum(0.0, -h_obs2)**2)
        
    #     # Quaternion Norm Penalty
    #     scql = scxl[6:10]
    #     cost_quat = (1.0/(2*p_bar)) * (jnp.linalg.norm(scql) - 1.0)**2

    #     # 2. Cable Cost
    #     cost_i_total = 0.0
    #     xc, uc = p_data['xc'], p_data['uc']
    #     scxC, scuC = p_data['scxC'], p_data['scuC']
        
    #     # Reshape for vectorized computation over nq
    #     scxc_mat = scxc.reshape(nq, nxi)
    #     scuc_mat = scuc.reshape(nq, nui)
    #     xc_mat = xc.reshape(nq, nxi)
    #     uc_mat = uc.reshape(nq, nui)
    #     scxC_mat = scxC.reshape(nq, nxi)
    #     scuC_mat = scuC.reshape(nq, nui) # Fixed reshaping
        
    #     # ADMM Residuals (Cable)
    #     res_xi = xc_mat - scxc_mat + scxC_mat / rho_i
    #     res_ui = uc_mat - scuc_mat + scuC_mat / rho_i
    #     cost_i_total += 0.5 * rho_i * (jnp.sum(res_xi**2) + jnp.sum(res_ui**2))
        
    #     # Obstacles (Cable) - Simplified check on direction/pos
    #     scpi = scxc_mat[:, 0:3] 
    #     # Vectorized obstacle check for all cables
    #     h_obs_i = (scpi[:,0]-pob1[0])**2 + (scpi[:,1]-pob1[1])**2 - ro**2
    #     cost_obs_i = (1.0/(2*p_bar)) * jnp.sum(jnp.maximum(0.0, -h_obs_i)**2)
        
    #     # Cable direction norm penalty (unit length)
    #     # scdi = scpi (direction)
    #     cost_norm_i = (1.0/(2*p_bar)) * jnp.sum((jnp.linalg.norm(scpi, axis=1) - 1.0)**2)

    #     return cost_l + cost_obs_l + cost_quat + cost_i_total + cost_obs_i + cost_norm_i

   

    

   
    

    #旧版casadi子问题2
    # def ADMM_SubP2(self,Para2_cable):
    #     # Para2_cable = SX.sym('p2_cable',(self.nxl*(self.N+1) # load reference state for initialization
    #     #                                 +self.nul*self.N # load reference control for initialization 
    #     #                                 +self.nxi*self.nq*(self.N+1) # cables' reference states for initialization
    #     #                                 +self.nui*self.nq # cables' reference controls for initialization
    #     #---------------------------------------------------------------------------------------------------
    #     #                                 +self.nxl*(self.N+1) # load primal state trajectory
    #     #                                 +self.nxl*(self.N+1) # load primal state's Lagrangian multiplier trajectory
    #     #                                 +self.nul*self.N # load primal control trajectory
    #     #                                 +self.nul*self.N # load primal control's Lagrangian multiplier trajectory
    #     #                                 +self.nxi*self.nq*(self.N+1) # cables' primal state trajectories
    #     #                                 +self.nxi*self.nq*(self.N+1) # cables' primal state's Lagrangian multiplier trajectories
    #     #                                 +self.nui*self.nq*self.N # cables' primal control trajectories
    #     #                                 +self.nui*self.nq*self.N # cables' primal control's Lagrangian multiplier trajectories
    #     #                                 +2))
    #     scxl_traj    = np.zeros((self.N+1,self.nxl))
    #     scul_traj    = np.zeros((self.N,self.nul))
    #     scxc_traj    = [np.zeros((self.N+1,self.nxi)) for _ in range(int(self.nq))]
    #     scuc_traj    = [np.zeros((self.N,self.nui)) for _ in range(int(self.nq))]
    #     n_start_pl   = 3*self.nxl*(self.N+1)+3*self.nul*self.N+self.nui*int(self.nq)+3*self.nxi*int(self.nq)*(self.N+1)+2*self.nui*int(self.nq)*self.N
    #     p            = Para2_cable[n_start_pl] # load ADMM penalty parameter for load state
    #     pi           = Para2_cable[n_start_pl+1]
    #     for k in range(self.N):
    #         self.w02 = []
    #         xl_ref   = Para2_cable[k*self.nxl:(k+1)*self.nxl]
    #         ul_ref   = Para2_cable[self.nxl*(self.N+1)+k*self.nul:self.nxl*(self.N+1)+(k+1)*self.nul]
    #         scxl0    = []
    #         for j in range(self.nxl):
    #             scxl0 += [xl_ref[j]]
    #         self.w02 += scxl0
    #         scul0    = []
    #         for j in range(self.nul):
    #             scul0 += [ul_ref[j]]
    #         self.w02 += scul0
    #         n_start_xl   = self.nxl*(self.N+1)+self.nul*self.N+self.nxi*int(self.nq)*(self.N+1)+self.nui*int(self.nq)
    #         xl_k         = Para2_cable[n_start_xl+k*self.nxl:n_start_xl+(k+1)*self.nxl]
    #         n_start_scxL = n_start_xl + self.nxl*(self.N+1)
    #         scxL_k       = Para2_cable[n_start_scxL+k*self.nxl:n_start_scxL+(k+1)*self.nxl]
    #         n_start_ul   = n_start_scxL + self.nxl*(self.N+1)
    #         ul_k         = Para2_cable[n_start_ul+k*self.nul:n_start_ul+(k+1)*self.nul]
    #         n_start_scuL = n_start_ul + self.nul*self.N
    #         scuL_k       = Para2_cable[n_start_scuL+k*self.nul:n_start_scuL+(k+1)*self.nul]
    #         n_start_xc   = n_start_scuL + self.nul*self.N
    #         xc_k         = Para2_cable[n_start_xc+k*self.nxi*int(self.nq):n_start_xc+(k+1)*self.nxi*int(self.nq)]
    #         n_start_scxC = n_start_xc + self.nxi*int(self.nq)*(self.N+1)
    #         scxC_k       = Para2_cable[n_start_scxC+k*self.nxi*int(self.nq):n_start_scxC+(k+1)*self.nxi*int(self.nq)]
    #         n_start_uc   = n_start_scxC + self.nxi*int(self.nq)*(self.N+1)
    #         uc_k         = Para2_cable[n_start_uc+k*self.nui*int(self.nq):n_start_uc+(k+1)*self.nui*int(self.nq)]
    #         n_start_scuC = n_start_uc + self.nui*int(self.nq)*self.N
    #         scuC_k       = Para2_cable[n_start_scuC+k*self.nui*int(self.nq):n_start_scuC+(k+1)*self.nui*int(self.nq)]
    #         xq_ref_k     = Para2_cable[self.nxl*(self.N+1)+self.nul*self.N+k*self.nxi*int(self.nq):self.nxl*(self.N+1)+self.nul*self.N+(k+1)*self.nxi*int(self.nq)]
    #         for i in range(int(self.nq)):
    #             scxi0   = []
    #             xi_ref  = xq_ref_k[i*self.nxi:(i+1)*self.nxi]
    #             for j in range(self.nxi):
    #                 scxi0 +=[xi_ref[j]]
    #             self.w02 += scxi0
    #             scui0   = []
    #             ui_ref  = Para2_cable[self.nxl*(self.N+1)+self.nul*self.N+self.nxi*int(self.nq)*self.N+i*self.nui:self.nxl*(self.N+1)+self.nul*self.N+self.nxi*int(self.nq)*self.N+(i+1)*self.nui]
    #             for j in range(self.nui):
    #                 scui0 +=[ui_ref[j]]
    #             self.w02 += scui0
    #         para2   = np.concatenate((xl_k,scxL_k))
    #         para2   = np.concatenate((para2,ul_k))
    #         para2   = np.concatenate((para2,scuL_k))
    #         para2   = np.concatenate((para2,xc_k))
    #         para2   = np.concatenate((para2,scxC_k))
    #         para2   = np.concatenate((para2,uc_k))
    #         para2   = np.concatenate((para2,scuC_k))
    #         para2   = np.concatenate((para2,[p,pi]))
    #         # Solve the NLP
    #         sol2 = self.solver2(x0=self.w02, 
    #                       lbx=self.lbw2, 
    #                       ubx=self.ubw2, 
    #                       p=para2,
    #                       lbg=self.lbg2, 
    #                       ubg=self.ubg2)
    #         w_opt2 = sol2['x'].full().flatten()
    #         # take the optimal control and state
    #         sol_traj = np.reshape(w_opt2, (-1, self.nxl + self.nul + (self.nxi+self.nui)*int(self.nq)))
    #         scxl_opt = sol_traj[:,0:self.nxl]
    #         scul_opt = sol_traj[:,self.nxl:self.nxl + self.nul]
    #         scc_opt  = sol_traj[:,self.nxl + self.nul:self.nxl + self.nul + (self.nxi+self.nui)*int(self.nq)]
    #         scxl_traj[k:k+1,:] = scxl_opt
    #         scul_traj[k:k+1,:] = scul_opt
    #         for i in range(int(self.nq)):
    #             scxc_traj[i][k:k+1,:]=scc_opt[:,i*(self.nxi+self.nui):i*(self.nxi+self.nui)+self.nxi]
    #             scuc_traj[i][k:k+1,:]=scc_opt[:,i*(self.nxi+self.nui)+self.nxi:(i+1)*(self.nxi+self.nui)]
        
    #     # terminal cost
    #     self.w02N = []
    #     xl_ref   = Para2_cable[self.N*self.nxl:(self.N+1)*self.nxl]
    #     scxl0N    = []
    #     for j in range(self.nxl):
    #         scxl0N += [xl_ref[j]]
    #     self.w02N += scxl0N
    #     xq_ref_N  = Para2_cable[self.nxl*(self.N+1)+self.nul*self.N+self.nxi*int(self.nq)*self.N:self.nxl*(self.N+1)+self.nul*self.N+self.nxi*int(self.nq)*(self.N+1)]
    #     for i in range(int(self.nq)):
    #         scxi0N   = []
    #         xi_ref  = xq_ref_N[i*self.nxi:(i+1)*self.nxi]
    #         for j in range(self.nxi):
    #             scxi0N +=[xi_ref[j]]
    #         self.w02N += scxi0N
    #     xl_N   = Para2_cable[n_start_xl+self.N*self.nxl:n_start_xl+(self.N+1)*self.nxl]
    #     scxL_N = Para2_cable[n_start_scxL+self.N*self.nxl:n_start_scxL+(self.N+1)*self.nxl]
    #     xc_N   = Para2_cable[n_start_xc+self.N*self.nxi*int(self.nq):n_start_xc+(self.N+1)*self.nxi*int(self.nq)]
    #     scxC_N = Para2_cable[n_start_scxC+self.N*self.nxi*int(self.nq):n_start_scxC+(self.N+1)*self.nxi*int(self.nq)]
    #     para2N  = np.concatenate((xl_N,scxL_N))
    #     para2N  = np.concatenate((para2N,xc_N))
    #     para2N  = np.concatenate((para2N,scxC_N))
    #     para2N  = np.concatenate((para2N,[p,pi]))
    #     # Solve the NLP
    #     sol2N = self.solver2N(x0=self.w02N, 
    #                       lbx=self.lbw2N, 
    #                       ubx=self.ubw2N, 
    #                       p=para2N,
    #                       lbg=self.lbg2N, 
    #                       ubg=self.ubg2N)
    #     w_opt2N = sol2N['x'].full().flatten()
    #     sol_trajN = np.reshape(w_opt2N, (-1, self.nxl + self.nxi*int(self.nq)))
    #     scxl_optN = sol_trajN[:,0:self.nxl]
    #     scxc_optN = sol_trajN[:,self.nxl:self.nxl+ self.nxi*int(self.nq)]
    #     scxl_traj[self.N:self.N+1,:] = scxl_optN
    #     for i in range(int(self.nq)):
    #         scxc_traj[i][self.N:self.N+1,:]=scxc_optN[:,i*self.nxi:(i+1)*self.nxi]
    #     # output
    #     opt_sol2 = {"scxl_traj":scxl_traj,
    #                 "scul_traj":scul_traj,
    #                 "scxc_traj":scxc_traj,
    #                 "scuc_traj":scuc_traj
    #                 }
        
    #     return opt_sol2
    

    def system_derivatives_SubP2_ADMM_k(self):
        # gradients of the Lagrangian (augmented cost function with the soft constraints)
        self.Lscxl          = jacobian(self.J_2_soft_k,self.scxl)
        self.Lscul          = jacobian(self.J_2_soft_k,self.scul)
        self.Lscxc          = jacobian(self.J_2_soft_k,self.scxc)
        self.Lscuc          = jacobian(self.J_2_soft_k,self.scuc)
        # hessians
        self.Lscxlscxl      = jacobian(self.Lscxl,self.scxl)
        self.Lscxlscxl_fn   = Function('Lscxlscxl',[self.xl,self.ul,self.xc,self.uc,self.scxl,self.scxL,self.scul,self.scuL,self.scxc,self.scxC,self.scuc,self.scuC,self.P_auto],[self.Lscxlscxl],
                                       ['xl0','ul0','xc0','uc0','scxl0','scxL0','scul0','scuL0','scxc0','scxC0','scuc0','scuC0','pauto0'],['Lscxlscxl_f'])
        self.Lscxlscul      = jacobian(self.Lscxl,self.scul)
        self.Lscxlscul_fn   = Function('Lscxlscul',[self.xl,self.ul,self.xc,self.uc,self.scxl,self.scxL,self.scul,self.scuL,self.scxc,self.scxC,self.scuc,self.scuC,self.P_auto],[self.Lscxlscul],
                                       ['xl0','ul0','xc0','uc0','scxl0','scxL0','scul0','scuL0','scxc0','scxC0','scuc0','scuC0','pauto0'],['Lscxlscul_f'])
        self.Lscxlscxc      = jacobian(self.Lscxl,self.scxc)
        self.Lscxlscxc_fn   = Function('Lscxlscxc',[self.xl,self.ul,self.xc,self.uc,self.scxl,self.scxL,self.scul,self.scuL,self.scxc,self.scxC,self.scuc,self.scuC,self.P_auto],[self.Lscxlscxc],
                                       ['xl0','ul0','xc0','uc0','scxl0','scxL0','scul0','scuL0','scxc0','scxC0','scuc0','scuC0','pauto0'],['Lscxlscxc_f'])
        self.Lscxlscuc      = jacobian(self.Lscxl,self.scuc)
        self.Lscxlscuc_fn   = Function('Lscxlscuc',[self.xl,self.ul,self.xc,self.uc,self.scxl,self.scxL,self.scul,self.scuL,self.scxc,self.scxC,self.scuc,self.scuC,self.P_auto],[self.Lscxlscuc],
                                       ['xl0','ul0','xc0','uc0','scxl0','scxL0','scul0','scuL0','scxc0','scxC0','scuc0','scuC0','pauto0'],['Lscxlscuc_f'])
        self.Lsculscul      = jacobian(self.Lscul,self.scul)
        self.Lsculscul_fn   = Function('Lsculscul',[self.xl,self.ul,self.xc,self.uc,self.scxl,self.scxL,self.scul,self.scuL,self.scxc,self.scxC,self.scuc,self.scuC,self.P_auto],[self.Lsculscul],
                                       ['xl0','ul0','xc0','uc0','scxl0','scxL0','scul0','scuL0','scxc0','scxC0','scuc0','scuC0','pauto0'],['Lsculscul_f'])
        self.Lsculscxc      = jacobian(self.Lscul,self.scxc)
        self.Lsculscxc_fn   = Function('Lsculscxc',[self.xl,self.ul,self.xc,self.uc,self.scxl,self.scxL,self.scul,self.scuL,self.scxc,self.scxC,self.scuc,self.scuC,self.P_auto],[self.Lsculscxc],
                                       ['xl0','ul0','xc0','uc0','scxl0','scxL0','scul0','scuL0','scxc0','scxC0','scuc0','scuC0','pauto0'],['Lsculscxc_f'])
        self.Lsculscuc      = jacobian(self.Lscul,self.scuc)
        self.Lsculscuc_fn   = Function('Lsculscuc',[self.xl,self.ul,self.xc,self.uc,self.scxl,self.scxL,self.scul,self.scuL,self.scxc,self.scxC,self.scuc,self.scuC,self.P_auto],[self.Lsculscuc],
                                       ['xl0','ul0','xc0','uc0','scxl0','scxL0','scul0','scuL0','scxc0','scxC0','scuc0','scuC0','pauto0'],['Lsculscuc_f'])
        self.Lscxcscxc      = jacobian(self.Lscxc,self.scxc)
        self.Lscxcscxc_fn   = Function('Lscxcscxc',[self.xl,self.ul,self.xc,self.uc,self.scxl,self.scxL,self.scul,self.scuL,self.scxc,self.scxC,self.scuc,self.scuC,self.P_auto],[self.Lscxcscxc],
                                       ['xl0','ul0','xc0','uc0','scxl0','scxL0','scul0','scuL0','scxc0','scxC0','scuc0','scuC0','pauto0'],['Lscxcscxc_f'])
        self.Lscxcscuc      = jacobian(self.Lscxc,self.scuc)
        self.Lscxcscuc_fn   = Function('Lscxcscuc',[self.xl,self.ul,self.xc,self.uc,self.scxl,self.scxL,self.scul,self.scuL,self.scxc,self.scxC,self.scuc,self.scuC,self.P_auto],[self.Lscxcscuc],
                                       ['xl0','ul0','xc0','uc0','scxl0','scxL0','scul0','scuL0','scxc0','scxC0','scuc0','scuC0','pauto0'],['Lscxcscuc_f'])
        self.Lscucscuc      = jacobian(self.Lscuc,self.scuc)
        self.Lscucscuc_fn   = Function('Lscucscuc',[self.xl,self.ul,self.xc,self.uc,self.scxl,self.scxL,self.scul,self.scuL,self.scxc,self.scxC,self.scuc,self.scuC,self.P_auto],[self.Lscucscuc],
                                       ['xl0','ul0','xc0','uc0','scxl0','scxL0','scul0','scuL0','scxc0','scxC0','scuc0','scuC0','pauto0'],['Lscucscuc_f'])
        # hessians w.r.t. the hyperparameters
        self.Lscxlp         = jacobian(self.Lscxl,self.P_auto)
        self.Lscxlp_fn      = Function('Lscxlp',[self.xl,self.ul,self.xc,self.uc,self.scxl,self.scxL,self.scul,self.scuL,self.scxc,self.scxC,self.scuc,self.scuC,self.P_auto],[self.Lscxlp],
                                       ['xl0','ul0','xc0','uc0','scxl0','scxL0','scul0','scuL0','scxc0','scxC0','scuc0','scuC0','pauto0'],['Lscxlp_f'])
        self.Lsculp         = jacobian(self.Lscul,self.P_auto)
        self.Lsculp_fn      = Function('Lsculp',[self.xl,self.ul,self.xc,self.uc,self.scxl,self.scxL,self.scul,self.scuL,self.scxc,self.scxC,self.scuc,self.scuC,self.P_auto],[self.Lsculp],
                                       ['xl0','ul0','xc0','uc0','scxl0','scxL0','scul0','scuL0','scxc0','scxC0','scuc0','scuC0','pauto0'],['Lsculp_f'])
        self.Lscxcp         = jacobian(self.Lscxc,self.P_auto)
        self.Lscxcp_fn      = Function('Lscxcp',[self.xl,self.ul,self.xc,self.uc,self.scxl,self.scxL,self.scul,self.scuL,self.scxc,self.scxC,self.scuc,self.scuC,self.P_auto],[self.Lscxcp],
                                       ['xl0','ul0','xc0','uc0','scxl0','scxL0','scul0','scuL0','scxc0','scxC0','scuc0','scuC0','pauto0'],['Lscxcp_f'])
        self.Lscucp         = jacobian(self.Lscuc,self.P_auto)
        self.Lscucp_fn      = Function('Lscucp',[self.xl,self.ul,self.xc,self.uc,self.scxl,self.scxL,self.scul,self.scuL,self.scxc,self.scxC,self.scuc,self.scuC,self.P_auto],[self.Lscucp],
                                       ['xl0','ul0','xc0','uc0','scxl0','scxL0','scul0','scuL0','scxc0','scxC0','scuc0','scuC0','pauto0'],['Lscucp_f'])

    def system_derivatives_SubP2_ADMM_N(self):
        # gradients of the Lagrangian (augmented cost function with the soft constraints)
        self.Lscxl_N        = jacobian(self.J_2_soft_N,self.scxl)
        self.Lscxc_N        = jacobian(self.J_2_soft_N,self.scxc)
        # hessians
        self.Lscxlscxl_N    = jacobian(self.Lscxl_N,self.scxl)
        self.Lscxlscxl_N_fn = Function('LscxlscxlN',[self.xl,self.xc,self.scxl,self.scxL,self.scxc,self.scxC,self.P_auto],[self.Lscxlscxl_N],
                                       ['xl0','xc0','scxl0','scxL0','scxc0','scxC0','pauto0'],['LscxlscxlN_f'])
        self.Lscxlscxc_N    = jacobian(self.Lscxl_N,self.scxc)
        self.Lscxlscxc_N_fn = Function('LscxlscxcN',[self.xl,self.xc,self.scxl,self.scxL,self.scxc,self.scxC,self.P_auto],[self.Lscxlscxc_N],
                                       ['xl0','xc0','scxl0','scxL0','scxc0','scxC0','pauto0'],['LscxlscxcN_f'])
        self.Lscxcscxc_N    = jacobian(self.Lscxc_N,self.scxc)
        self.Lscxcscxc_N_fn = Function('LscxcscxcN',[self.xl,self.xc,self.scxl,self.scxL,self.scxc,self.scxC,self.P_auto],[self.Lscxcscxc_N],
                                       ['xl0','xc0','scxl0','scxL0','scxc0','scxC0','pauto0'],['LscxcscxcN_f'])
        # hessians w.r.t. the hyperparameters
        self.Lscxlp_N       = jacobian(self.Lscxl_N,self.P_auto)
        self.Lscxlp_N_fn    = Function('LscxlpN',[self.xl,self.xc,self.scxl,self.scxL,self.scxc,self.scxC,self.P_auto],[self.Lscxlp_N],
                                       ['xl0','xc0','scxl0','scxL0','scxc0','scxC0','pauto0'],['LscxlpN_f'])
        self.Lscxcp_N       = jacobian(self.Lscxc_N,self.P_auto)
        self.Lscxcp_N_fn    = Function('LscxcpN',[self.xl,self.xc,self.scxl,self.scxL,self.scxc,self.scxC,self.P_auto],[self.Lscxcp_N],
                                       ['xl0','xc0','scxl0','scxL0','scxc0','scxC0','pauto0'],['LscxcpN_f'])



    def Get_AuxSys_SubP2(self,opt_sol1_l,opt_sol1_c,opt_sol2,scxL,scuL,scxC_list,scuC_list,Pauto):
        xl      = opt_sol1_l['xl_traj']
        ul      = opt_sol1_l['ul_traj']
        xc_list      = opt_sol1_c['xc_traj'] # list that contains all the cables' states
        uc_list      = opt_sol1_c['uc_traj'] # list that contains all the cables' controls
        scxl    = opt_sol2['scxl_traj']
        scul    = opt_sol2['scul_traj']
        scxc_list    = opt_sol2['scxc_traj'] # list that contains all the cables' safe states
        scuc_list    = opt_sol2['scuc_traj'] # list that contains all the cables' safe controls
        Lscxlscxl    = (self.N+1)*[np.zeros((self.nxl,self.nxl))]
        Lscxlscul    = self.N*[np.zeros((self.nxl,self.nul))]
        Lscxlscxc    = (self.N+1)*[np.zeros((self.nxl,self.nxi*int(self.nq)))]
        Lscxlscuc    = self.N*[np.zeros((self.nxl,self.nui*int(self.nq)))]
        Lsculscul    = self.N*[np.zeros((self.nul,self.nul))]
        Lsculscxc    = self.N*[np.zeros((self.nul,self.nxi*int(self.nq)))]
        Lsculscuc    = self.N*[np.zeros((self.nul,self.nui*int(self.nq)))]
        Lscxcscxc    = (self.N+1)*[np.zeros((self.nxi*int(self.nq),self.nxi*int(self.nq)))]
        Lscxcscuc    = self.N*[np.zeros((self.nxi*int(self.nq),self.nui*int(self.nq)))]
        Lscucscuc    = self.N*[np.zeros((self.nui*int(self.nq),self.nui*int(self.nq)))]
        Lscxlp       = (self.N+1)*[np.zeros((self.nxl,self.n_Pauto))]
        Lsculp       = self.N*[np.zeros((self.nul,self.n_Pauto))]
        Lscxcp       = (self.N+1)*[np.zeros((self.nxi*int(self.nq),self.n_Pauto))]
        Lscucp       = self.N*[np.zeros((self.nui*int(self.nq),self.n_Pauto))]
        for k in range(self.N):
            xl_k     = xl[k,:]
            ul_k     = ul[k,:]
            xc_k     = np.concatenate([xc_list[i][k,:] for i in range(int(self.nq))])
            uc_k     = np.concatenate([uc_list[i][k,:] for i in range(int(self.nq))])
            scxl_k   = scxl[k,:]
            scxL_k   = scxL[k,:]
            scul_k   = scul[k,:]
            scuL_k   = scuL[k,:]
            scxc_k   = np.concatenate([scxc_list[i][k,:] for i in range(int(self.nq))])
            scxC_k   = np.concatenate([scxC_list[i][k,:] for i in range(int(self.nq))])
            scuc_k   = np.concatenate([scuc_list[i][k,:] for i in range(int(self.nq))])
            scuC_k   = np.concatenate([scuC_list[i][k,:] for i in range(int(self.nq))])
            Lscxlscxl[k] = self.Lscxlscxl_fn(xl0=xl_k,ul0=ul_k,xc0=xc_k,uc0=uc_k,scxl0=scxl_k,scxL0=scxL_k,scul0=scul_k,scuL0=scuL_k,scxc0=scxc_k,scxC0=scxC_k,scuc0=scuc_k,scuC0=scuC_k,pauto0=Pauto)['Lscxlscxl_f'].full()
            Lscxlscul[k] = self.Lscxlscul_fn(xl0=xl_k,ul0=ul_k,xc0=xc_k,uc0=uc_k,scxl0=scxl_k,scxL0=scxL_k,scul0=scul_k,scuL0=scuL_k,scxc0=scxc_k,scxC0=scxC_k,scuc0=scuc_k,scuC0=scuC_k,pauto0=Pauto)['Lscxlscul_f'].full()
            Lscxlscxc[k] = self.Lscxlscxc_fn(xl0=xl_k,ul0=ul_k,xc0=xc_k,uc0=uc_k,scxl0=scxl_k,scxL0=scxL_k,scul0=scul_k,scuL0=scuL_k,scxc0=scxc_k,scxC0=scxC_k,scuc0=scuc_k,scuC0=scuC_k,pauto0=Pauto)['Lscxlscxc_f'].full()
            Lscxlscuc[k] = self.Lscxlscuc_fn(xl0=xl_k,ul0=ul_k,xc0=xc_k,uc0=uc_k,scxl0=scxl_k,scxL0=scxL_k,scul0=scul_k,scuL0=scuL_k,scxc0=scxc_k,scxC0=scxC_k,scuc0=scuc_k,scuC0=scuC_k,pauto0=Pauto)['Lscxlscuc_f'].full()
            Lsculscul[k] = self.Lsculscul_fn(xl0=xl_k,ul0=ul_k,xc0=xc_k,uc0=uc_k,scxl0=scxl_k,scxL0=scxL_k,scul0=scul_k,scuL0=scuL_k,scxc0=scxc_k,scxC0=scxC_k,scuc0=scuc_k,scuC0=scuC_k,pauto0=Pauto)['Lsculscul_f'].full()
            Lsculscxc[k] = self.Lsculscxc_fn(xl0=xl_k,ul0=ul_k,xc0=xc_k,uc0=uc_k,scxl0=scxl_k,scxL0=scxL_k,scul0=scul_k,scuL0=scuL_k,scxc0=scxc_k,scxC0=scxC_k,scuc0=scuc_k,scuC0=scuC_k,pauto0=Pauto)['Lsculscxc_f'].full()
            Lsculscuc[k] = self.Lsculscuc_fn(xl0=xl_k,ul0=ul_k,xc0=xc_k,uc0=uc_k,scxl0=scxl_k,scxL0=scxL_k,scul0=scul_k,scuL0=scuL_k,scxc0=scxc_k,scxC0=scxC_k,scuc0=scuc_k,scuC0=scuC_k,pauto0=Pauto)['Lsculscuc_f'].full()
            Lscxcscxc[k] = self.Lscxcscxc_fn(xl0=xl_k,ul0=ul_k,xc0=xc_k,uc0=uc_k,scxl0=scxl_k,scxL0=scxL_k,scul0=scul_k,scuL0=scuL_k,scxc0=scxc_k,scxC0=scxC_k,scuc0=scuc_k,scuC0=scuC_k,pauto0=Pauto)['Lscxcscxc_f'].full()
            Lscxcscuc[k] = self.Lscxcscuc_fn(xl0=xl_k,ul0=ul_k,xc0=xc_k,uc0=uc_k,scxl0=scxl_k,scxL0=scxL_k,scul0=scul_k,scuL0=scuL_k,scxc0=scxc_k,scxC0=scxC_k,scuc0=scuc_k,scuC0=scuC_k,pauto0=Pauto)['Lscxcscuc_f'].full()
            Lscucscuc[k] = self.Lscucscuc_fn(xl0=xl_k,ul0=ul_k,xc0=xc_k,uc0=uc_k,scxl0=scxl_k,scxL0=scxL_k,scul0=scul_k,scuL0=scuL_k,scxc0=scxc_k,scxC0=scxC_k,scuc0=scuc_k,scuC0=scuC_k,pauto0=Pauto)['Lscucscuc_f'].full()
            Lscxlp[k]    = self.Lscxlp_fn(xl0=xl_k,ul0=ul_k,xc0=xc_k,uc0=uc_k,scxl0=scxl_k,scxL0=scxL_k,scul0=scul_k,scuL0=scuL_k,scxc0=scxc_k,scxC0=scxC_k,scuc0=scuc_k,scuC0=scuC_k,pauto0=Pauto)['Lscxlp_f'].full()
            Lsculp[k]    = self.Lsculp_fn(xl0=xl_k,ul0=ul_k,xc0=xc_k,uc0=uc_k,scxl0=scxl_k,scxL0=scxL_k,scul0=scul_k,scuL0=scuL_k,scxc0=scxc_k,scxC0=scxC_k,scuc0=scuc_k,scuC0=scuC_k,pauto0=Pauto)['Lsculp_f'].full()
            Lscxcp[k]    = self.Lscxcp_fn(xl0=xl_k,ul0=ul_k,xc0=xc_k,uc0=uc_k,scxl0=scxl_k,scxL0=scxL_k,scul0=scul_k,scuL0=scuL_k,scxc0=scxc_k,scxC0=scxC_k,scuc0=scuc_k,scuC0=scuC_k,pauto0=Pauto)['Lscxcp_f'].full()
            Lscucp[k]    = self.Lscucp_fn(xl0=xl_k,ul0=ul_k,xc0=xc_k,uc0=uc_k,scxl0=scxl_k,scxL0=scxL_k,scul0=scul_k,scuL0=scuL_k,scxc0=scxc_k,scxC0=scxC_k,scuc0=scuc_k,scuC0=scuC_k,pauto0=Pauto)['Lscucp_f'].full()
        # ternimal hessians
        xl_N     = xl[-1,:]
        xc_N     = np.concatenate([xc_list[i][-1,:] for i in range(int(self.nq))])
        scxl_N   = scxl[-1,:]
        scxL_N   = scxL[-1,:]
        scxc_N   = np.concatenate([scxc_list[i][-1,:] for i in range(int(self.nq))])
        scxC_N   = np.concatenate([scxC_list[i][-1,:] for i in range(int(self.nq))])
        Lscxlscxl[self.N] = self.Lscxlscxl_N_fn(xl0=xl_N,xc0=xc_N,scxl0=scxl_N,scxL0=scxL_N,scxc0=scxc_N,scxC0=scxC_N,pauto0=Pauto)['LscxlscxlN_f'].full()
        Lscxlscxc[self.N] = self.Lscxlscxc_N_fn(xl0=xl_N,xc0=xc_N,scxl0=scxl_N,scxL0=scxL_N,scxc0=scxc_N,scxC0=scxC_N,pauto0=Pauto)['LscxlscxcN_f'].full()
        Lscxcscxc[self.N] = self.Lscxcscxc_N_fn(xl0=xl_N,xc0=xc_N,scxl0=scxl_N,scxL0=scxL_N,scxc0=scxc_N,scxC0=scxC_N,pauto0=Pauto)['LscxcscxcN_f'].full()
        Lscxlp[self.N]    = self.Lscxlp_N_fn(xl0=xl_N,xc0=xc_N,scxl0=scxl_N,scxL0=scxL_N,scxc0=scxc_N,scxC0=scxC_N,pauto0=Pauto)['LscxlpN_f'].full()
        Lscxcp[self.N]    = self.Lscxcp_N_fn(xl0=xl_N,xc0=xc_N,scxl0=scxl_N,scxL0=scxL_N,scxc0=scxc_N,scxC0=scxC_N,pauto0=Pauto)['LscxcpN_f'].full()

        auxsys2 = {
            "Lscxlscxl":Lscxlscxl,
            "Lscxlscul":Lscxlscul,
            "Lscxlscxc":Lscxlscxc,
            "Lscxlscuc":Lscxlscuc,
            "Lsculscul":Lsculscul,
            "Lsculscxc":Lsculscxc,
            "Lsculscuc":Lsculscuc,
            "Lscxcscxc":Lscxcscxc,
            "Lscxcscuc":Lscxcscuc,
            "Lscucscuc":Lscucscuc,
            "Lscxlp":Lscxlp,
            "Lsculp":Lsculp,
            "Lscxcp":Lscxcp,
            "Lscucp":Lscucp
        }

        return auxsys2

    
    def ADMM_SubP3(self,xl_traj,scxl_traj,scxL_traj,ul_traj,scul_traj,scuL_traj,xc_traj,scxc_traj,scxC_traj,uc_traj,scuc_traj,scuC_traj,p,pi):
        scxL_traj_new = np.zeros((self.N+1,self.nxl))
        scuL_traj_new = np.zeros((self.N,self.nul))
        scxC_traj_new = [np.zeros((self.N+1,self.nxi)) for _ in range(int(self.nq))]
        scuC_traj_new = [np.zeros((self.N,self.nui)) for _ in range(int(self.nq))]
        for k in range(self.N):
            scxL_new  = scxL_traj[k,:] + p*(xl_traj[k,:] - scxl_traj[k,:])
            scuL_new  = scuL_traj[k,:] + p*(ul_traj[k,:] - scul_traj[k,:])
            scxL_traj_new[k:k+1,:] = scxL_new
            scuL_traj_new[k:k+1,:] = scuL_new
            for i in range(int(self.nq)):
                scxI_new = scxC_traj[i][k,:] + pi*(xc_traj[i][k,:] - scxc_traj[i][k,:])
                scxC_traj_new[i][k:k+1,:] = scxI_new
                scuI_new = scuC_traj[i][k,:] + pi*(uc_traj[i][k,:] - scuc_traj[i][k,:])
                scuC_traj_new[i][k:k+1,:] = scuI_new
        scxL_new  = scxL_traj[self.N,:] + p*(xl_traj[self.N,:] - scxl_traj[self.N,:])
        scxL_traj_new[self.N:self.N+1,:] = scxL_new
        for i in range(int(self.nq)):
            scxI_new = scxC_traj[i][self.N,:] + pi*(xc_traj[i][self.N,:] - scxc_traj[i][self.N,:])
            scxC_traj_new[i][self.N:self.N+1,:] = scxI_new

        opt_sol3 = {"scxL_traj_new":scxL_traj_new,
                    "scuL_traj_new":scuL_traj_new,
                    "scxC_traj_new":scxC_traj_new,
                    "scuC_traj_new":scuC_traj_new
                    }
        
        return opt_sol3
    
    def system_derivatives_SubP3_ADMM(self):
        scxL_update = self.p*(self.xl - self.scxl)
        scuL_update = self.p*(self.ul - self.scul)
        scxC_update = self.pi*(self.xc - self.scxc)
        scuC_update = self.pi*(self.uc - self.scuc)
        self.dscxL_updatedp    = jacobian(scxL_update,self.P_auto)
        self.dscxL_updatedp_fn = Function('dscxL_updatedp',[self.xl,self.scxl],[self.dscxL_updatedp],['xl0','scxl0'],['dscxL_updatedp_f'])
        self.dscuL_updatedp    = jacobian(scuL_update,self.P_auto)
        self.dscuL_updatedp_fn = Function('dscuL_updatedp',[self.ul,self.scul],[self.dscuL_updatedp],['ul0','scul0'],['dscuL_updatedp_f'])
        self.dscxC_updatedp    = jacobian(scxC_update,self.P_auto)
        self.dscxC_updatedp_fn = Function('dscxC_updatedp',[self.xc,self.scxc],[self.dscxC_updatedp],['xc0','scxc0'],['dscxC_updatedp_f'])
        self.dscuC_updatedp    = jacobian(scuC_update,self.P_auto)
        self.dscuC_updatedp_fn = Function('dscuC_updatedp',[self.uc,self.scuc],[self.dscuC_updatedp],['uc0','scuc0'],['dscuC_updatedp_f'])


    def Get_AuxSys_SubP3(self,opt_sol1_l,opt_sol1_c,opt_sol2):
        xl      = opt_sol1_l['xl_traj']
        ul      = opt_sol1_l['ul_traj']
        xc_list = opt_sol1_c['xc_traj']
        uc_list = opt_sol1_c['uc_traj']
        scxl    = opt_sol2['scxl_traj']
        scul    = opt_sol2['scul_traj']
        scxc_list    = opt_sol2['scxc_traj']
        scuc_list    = opt_sol2['scuc_traj']
        dscxL_updatedp = (self.N+1)*[np.zeros((self.nxl,self.n_Pauto))]
        dscuL_updatedp = self.N*[np.zeros((self.nul,self.n_Pauto))]
        dscxC_updatedp = (self.N+1)*[np.zeros((self.nxi*int(self.nq),self.n_Pauto))]
        dscuC_updatedp = self.N*[np.zeros((self.nui*int(self.nq),self.n_Pauto))]
        for k in range(self.N):
            xl_k     = xl[k,:]
            ul_k     = ul[k,:]
            xc_k     = np.concatenate([xc_list[i][k,:] for i in range(int(self.nq))])
            uc_k     = np.concatenate([uc_list[i][k,:] for i in range(int(self.nq))])
            scxl_k   = scxl[k,:]
            scul_k   = scul[k,:]
            scxc_k   = np.concatenate([scxc_list[i][k,:] for i in range(int(self.nq))])
            scuc_k   = np.concatenate([scuc_list[i][k,:] for i in range(int(self.nq))])
            dscxL_updatedp[k] = self.dscxL_updatedp_fn(xl0=xl_k,scxl0=scxl_k)['dscxL_updatedp_f'].full()
            dscuL_updatedp[k] = self.dscuL_updatedp_fn(ul0=ul_k,scul0=scul_k)['dscuL_updatedp_f'].full()
            dscxC_updatedp[k] = self.dscxC_updatedp_fn(xc0=xc_k,scxc0=scxc_k)['dscxC_updatedp_f'].full()
            dscuC_updatedp[k] = self.dscuC_updatedp_fn(uc0=uc_k,scuc0=scuc_k)['dscuC_updatedp_f'].full()
        xl_N     = xl[-1,:]
        scxl_N   = scxl[-1,:]
        xc_N     = np.concatenate([xc_list[i][-1,:] for i in range(int(self.nq))])
        scxc_N   = np.concatenate([scxc_list[i][-1,:] for i in range(int(self.nq))])
        dscxL_updatedp[self.N]= self.dscxL_updatedp_fn(xl0=xl_N,scxl0=scxl_N)['dscxL_updatedp_f'].full()
        dscxC_updatedp[self.N]= self.dscxC_updatedp_fn(xc0=xc_N,scxc0=scxc_N)['dscxC_updatedp_f'].full()

        auxSys3 = {
            "dscxL_updatedp":dscxL_updatedp,
            "dscuL_updatedp":dscuL_updatedp,
            "dscxC_updatedp":dscxC_updatedp,
            "dscuC_updatedp":dscuC_updatedp
        }
        return auxSys3


    
    def Sigmoid_fun(self,x):
        sigmoid = 1/(1+exp(-x))
        return sigmoid
    
    
    def adaptive_penlaty(self,r,s,p_prev):
        eta = 0.01
        e   = 1e-5
        rou_min, rou_max = 1e-2, 1e2
        rou_new = p_prev*np.exp(eta*(r/(s+e)-1))
        rou = np.clip(rou_new,rou_min, rou_max)

        return rou


    # ================= [新版 JAX 加速的 ADMM 主循环] =================
    def ADMM_forward_MPC(self, Ref_xl, Ref_ul, ref_xc, ref_uq, xl_init, xq_init, P_weight1, P_weight2):
        """
        使用 JAX 全加速的 ADMM 前向求解过程
        包含: Subproblem 1 (Load & Cable DDP), Subproblem 2 (Consensus), Subproblem 3 (Dual Update)
        """
        # --- 1. 初始化变量 (Initialization) ---
        N = self.N
        nxl, nul = self.nxl, self.nul
        nxi, nui = self.nxi, self.nui
        nq = int(self.nq)
        
        # 初始猜测 (Warm Start)
        scxl_traj = np.zeros((N+1, nxl))
        scul_traj = np.zeros((N, nul))
        scxL_traj = np.zeros((N+1, nxl)) # Dual multiplier for Load
        scuL_traj = np.zeros((N, nul))   # Dual multiplier for Load Control
        
        scxc_traj = [np.zeros((N+1, nxi)) for _ in range(nq)]
        scuc_traj = [np.zeros((N, nui)) for _ in range(nq)]
        scxC_traj = [np.zeros((N+1, nxi)) for _ in range(nq)] # Dual multiplier for Cable
        scuC_traj = [np.zeros((N, nui)) for _ in range(nq)]   # Dual multiplier for Cable Control

        # 用于存储梯度计算所需的历史信息
        Opt_Sol1_l = []
        Opt_Sol1_cddp = []
        Opt_Sol1_c = []
        Opt_Sol2 = []
        Opt_Sol3 = []

        # --- 2. ADMM 循环 (ADMM Loop) ---
        max_iter_ADMM = 2 
        
        for i_ADMM in range(max_iter_ADMM):
            
            # --- 准备 Flatten 的数据用于传参 ---
            scxl_flat = scxl_traj.flatten()
            scul_flat = scul_traj.flatten()
            scxL_flat = scxL_traj.flatten()
            scuL_flat = scuL_traj.flatten()
            scxc_flat = [x.flatten() for x in scxc_traj]
            scuc_flat = [x.flatten() for x in scuc_traj]
            scxC_flat = [x.flatten() for x in scxC_traj]
            scuC_flat = [x.flatten() for x in scuC_traj]

            # ========================================================
            # [Step 1] Subproblem 1: Load (JAX DDP)
            # ========================================================
            Paral_arr = np.concatenate((xl_init, Ref_xl, Ref_ul, scxl_flat, scxL_flat, scul_flat, scuL_flat, P_weight1))
            
            # 调用 JAX 版 Load 求解器
            opt_sol_l_batch, opt_sol_l_extra = self.MPC_Load_DDP_Planning_SubP1([Paral_arr])
            
            # 提取结果 (Batch=1)
            xl_traj = np.array(opt_sol_l_batch['xl_traj'][0]) 
            ul_traj = np.array(opt_sol_l_batch['ul_traj'][0]) 
            derivs_l = opt_sol_l_extra[0]
            
            opt_sol_l = {
                'xl_traj': xl_traj, 'ul_traj': ul_traj,
                'K_FB': derivs_l['K_FB'], 'Quu_inv': derivs_l['Quu_inv'], 
                'Qxu': derivs_l['Qxu'], 'Fx': derivs_l['Fx'], 'Fu': derivs_l['Fu']
            }

            # ========================================================
            # [Step 2] Subproblem 1: Cable (JAX DDP)
            # ========================================================
            ParaC = []
            for i in range(nq):
                xi_init_i = xq_init[i*nxi : (i+1)*nxi]
                parai = np.concatenate([
                    xi_init_i, ref_xc[i], ref_uq[i*nui*N : (i+1)*nui*N], # 注意：此处虽然 ref_uq 在循环外不常用，但保持对齐更好
                    scxc_flat[i], scxC_flat[i], scuc_flat[i], scuC_flat[i], P_weight2
                ])
                # 修正：上面的 ref_uq 切片在 SubP1 可能不关键（因为主要靠 ref_xc），但在 SubP2 数据对齐很关键
                # SubP1 的 ParaC 构造里 ref_uq 只有 nui 长度（单步参考），还是 N 步？
                # 回看 MPC_Cable_DDP_Planning_SubP1 的逻辑，它期望 ref_uq 是 [N*nui] 还是 [nui]? 
                # 原代码 ParaC 构造里 ref_uq 是 ref_uq[i*nui:(i+1)*nui] (只有4个元素)。
                # 让我们保持 SubP1 的调用习惯（如果它只需要定值参考），但 SubP2 必须改。
                
                # --- 重新确认 SubP1 Cable 的输入 ---
                # 原代码: ref_uq[i*nui:(i+1)*nui] -> 长度 4
                # MPC_Cable... 函数里: len_ref_u = nu (4)。所以 SubP1 只要一个常数参考。
                # 所以这里 SubP1 的构造保持原样即可：
                parai_fixed = np.concatenate([
                    xi_init_i, ref_xc[i], ref_uq[i*nui:(i+1)*nui], # SubP1 只需要 step 0 的参考或者常数
                    scxc_flat[i], scxC_flat[i], scuc_flat[i], scuC_flat[i], P_weight2
                ])
                ParaC.append(parai_fixed)
            
            opt_solc_jax, OPt_sol_c = self.MPC_Cable_DDP_Planning_SubP1(ParaC)
            
            xc_traj_list = [np.array(t) for t in opt_solc_jax['xc_traj']]
            uc_traj_list = [np.array(t) for t in opt_solc_jax['uc_traj']]
            opt_solc = {'xc_traj': xc_traj_list, 'uc_traj': uc_traj_list}

            # ========================================================
           # ========================================================
            # ========================================================
            # [Step 3] Subproblem 2: Consensus (JAX Parallel Opt)
            # ========================================================
            # 1. 准备数据堆叠 (List -> Stacked Array)
            # 将 list of arrays 堆叠为 (nq, N+1, nxi) 这种形式，方便扁平化
            # 注意: xc_traj_list 是 list of (N+1, nxi)
            xc_stack = np.stack(xc_traj_list)   # (nq, N+1, nxi)
            uc_stack = np.stack(uc_traj_list)   # (nq, N, nui)
            
            scxc_stack = np.stack(scxc_traj)    # (nq, N+1, nxi)
            scuc_stack = np.stack(scuc_traj)    # (nq, N, nui)
            
            scxC_stack = np.stack(scxC_traj)    # (nq, N+1, nxi)
            scuC_stack = np.stack(scuC_traj)    # (nq, N, nui)

            # 2. 处理 Reference 数据 (Load & Cable)
            # ref_xc 是 list, 每个元素是 (N+1)*nxi 的扁平数组
            # 我们需要将其堆叠并reshape为 (nq, N+1, nxi)
            x_ref_stack = np.zeros((nq, N+1, nxi))
            for i in range(nq):
                x_ref_stack[i, :, :] = ref_xc[i].reshape(N+1, nxi)

            # ref_uq 可能是单步 (nq*nui) 或全轨迹 (nq*nui*N)
            u_ref_stack = np.zeros((nq, N, nui))
            is_ref_uq_single_step = (ref_uq.size == nq * nui)
            
            for i in range(nq):
                if is_ref_uq_single_step:
                    # 单步参考 -> 广播到全时间轴
                    u_ref_sing = ref_uq[i*nui : (i+1)*nui]
                    u_ref_stack[i, :, :] = np.tile(u_ref_sing, (N, 1))
                else:
                    # 全轨迹参考
                    u_start = i * nui * N
                    u_end   = (i + 1) * nui * N
                    u_ref_stack[i, :, :] = ref_uq[u_start:u_end].reshape(N, nui)

            # 3. 构建结构化参数字典 (Para2_dict)
            # [关键修改] 这里不再使用 np.concatenate，而是直接传字典
            Para2_dict = {
                'xl': xl_traj.flatten(),       # (N+1)*nxl
                'ul': ul_traj.flatten(),       # N*nul
                'scxL': scxL_traj.flatten(),   # (N+1)*nxl
                'scuL': scuL_traj.flatten(),   # N*nul
                
                # Cable 数据扁平化 (Flatten) 以匹配 ADMM_SubP2 内部的解包逻辑
                'xc': xc_stack.flatten(),      # nq*(N+1)*nxi
                'uc': uc_stack.flatten(),      # nq*N*nui
                'scxC': scxC_stack.flatten(),
                'scuC': scuC_stack.flatten(),
                
                # Reference
                'ref_xc': x_ref_stack.flatten(), 
                'ref_uc': u_ref_stack.flatten(),
                
                # 惩罚参数
                'p': P_weight1[-1],
                'pi': P_weight2[-1]
            }

            # 4. 调用 JAXopt 版 SubP2
            # 此时传入的是字典，与 ADMM_SubP2 的第一行代码匹配
            opt_sol2 = self._subp2_jit(Para2_dict)
            
            # 5. 解包结果并更新轨迹
            # ADMM_SubP2 返回的是字典，直接读取
            # 注意: JAX 返回的可能是 device array list，转为 numpy array 以便后续计算
            scxl_traj = np.array(opt_sol2['scxl_opt'])
            scul_traj = np.array(opt_sol2['scul_opt'])[:N, :]
            
            # Cable 结果解包: opt_sol2['scxc_opt'] 是 list of arrays
            scxc_res = opt_sol2['scxc_opt'] 
            scxc_traj = [np.array(x) for x in scxc_res]
            
            scuc_res = opt_sol2['scuc_opt']
            scuc_traj = [np.array(x)[:N, :] for x in scuc_res]
            # ========================================================
            # [Step 4] Dual Update
            # ========================================================
            p_val = P_weight1[-1]
            pi_val = P_weight2[-1]
            
            scxL_traj += p_val * (xl_traj - scxl_traj)
            scuL_traj += p_val * (ul_traj - scul_traj)
            
            for i in range(nq):
                scxC_traj[i] += pi_val * (xc_traj_list[i] - scxc_traj[i])
                scuC_traj[i] += pi_val * (uc_traj_list[i] - scuc_traj[i])

            # 记录历史
            Opt_Sol1_l.append(opt_sol_l)
            Opt_Sol1_cddp.append(OPt_sol_c)
            Opt_Sol1_c.append(opt_solc)
            Opt_Sol2.append(opt_sol2)
            Opt_Sol3.append({
                "scxL_traj_new": scxL_traj.copy(),
                "scuL_traj_new": scuL_traj.copy(),
                "scxC_traj_new": [x.copy() for x in scxC_traj],
                "scuC_traj_new": [x.copy() for x in scuC_traj]
            })

        opt_sol = {
            'xl_traj': xl_traj, 'ul_traj': ul_traj, 'scxl_traj': scxl_traj, 'scul_traj': scul_traj,
            'xc_traj': xc_traj_list, 'uc_traj': uc_traj_list, 'scxc_traj': scxc_traj, 'scuc_traj': scuc_traj,
            'Kfbl_traj': opt_sol_l['K_FB']
        }

        # 写完后向的子问题2记得改回来
        # return opt_sol, Opt_Sol1_l, Opt_Sol1_cddp, Opt_Sol1_c, Opt_Sol2, Opt_Sol3
        return (
            to_cpu_numpy(opt_sol),
            to_cpu_numpy(Opt_Sol1_l),
            to_cpu_numpy(Opt_Sol1_cddp),
            to_cpu_numpy(Opt_Sol1_c),
            to_cpu_numpy(Opt_Sol2),
            to_cpu_numpy(Opt_Sol3)
        )

            
    def DDP_Load_Gradient(self,opt_sol,auxSysl, scxl_grad, scxL_grad, scul_grad, scuL_grad, p):
        Quuinv, Qxu, K_fb, F, G  = opt_sol['Quu_inv'], opt_sol['Qxu'], opt_sol['K_FB'], opt_sol['Fx'], opt_sol['Fu']
        HxNp, Hxp, Hup = auxSysl['HxNp'], auxSysl['Hxp'], auxSysl['Hup']
        S          = (self.N+1)*[np.zeros((self.nxl,self.n_Pauto))]
        S[self.N]  = HxNp + scxL_grad[self.N] - p*scxl_grad[self.N] # reduced to HxNp only in the single-agent problem
        v_FF       = self.N*[np.zeros((self.nul,self.n_Pauto))]
        xl_grad    = (self.N+1)*[np.zeros((self.nxl,self.n_Pauto))] 
        ul_grad    = self.N*[np.zeros((self.nul,self.n_Pauto))]
        #-------Backward recursion-------#         
        for k in reversed(range(self.N)): 
            Hxp_k    = Hxp[k] + scxL_grad[k] - p*scxl_grad[k]
            Hup_k    = Hup[k] + scuL_grad[k] - p*scul_grad[k]
            v_FF[k]  = -Quuinv[k]@(Hup_k + G[k].T@S[k+1])
            S[k]     = Hxp_k + F[k].T@S[k+1] + Qxu[k]@v_FF[k] # s[0] not used
        #-------Foreward recursion-------#
        for k in range(self.N):
            ul_grad[k]  = K_fb[k]@xl_grad[k]+v_FF[k]
            xl_grad[k+1]= F[k]@xl_grad[k]+G[k]@ul_grad[k]

        grad_outl ={"xl_grad":xl_grad,
                   "ul_grad":ul_grad
                }
        
        return grad_outl
    
    # =========================================================================
    # [新增] JAX Core Functions for Backward Pass (Static & JIT)
    # 将这些静态方法放在 class MPC_Planner 内部（作为 staticmethod）
    # =========================================================================
    @staticmethod
    @partial(jax.jit, static_argnames=['dims'])
    def _jax_ddp_gradient_core(Quuinv_seq, Qxu_seq, K_fb_seq, F_seq, G_seq, 
                               HxNp, Hxp_seq, Hup_seq, 
                               scxI_grad_seq, scxi_grad_seq, scuI_grad_seq, scui_grad_seq,
                               pi, dims):
        """
        使用 jax.lax.scan 替代 Python 循环，实现 DDP 梯度的 GPU 加速计算。
        包含一次后向扫描 (Backward) 和一次前向扫描 (Forward)。
        """
        N, nxi, nui = dims
        
        # --- 1. Backward Recursion (计算 S 和 v_FF) ---
        # 边界条件 S[N]
        S_N = HxNp + scxI_grad_seq[-1] - pi * scxi_grad_seq[-1]
        
        def backward_step(S_next, inputs):
            # 解包当前时刻的输入
            (Quuinv, Qxu, F, G, Hxp, Hup, scxI_g, scxi_g, scuI_g, scui_g) = inputs
            
            # 计算当前时刻的梯度项
            Hxp_k = Hxp + scxI_g - pi * scxi_g
            Hup_k = Hup + scuI_g - pi * scui_g
            
            # v_FF[k] 计算
            term = Hup_k + G.T @ S_next
            v_FF_k = -Quuinv @ term
            
            # S[k] 计算 (Riccati 递归)
            S_k = Hxp_k + F.T @ S_next + Qxu @ v_FF_k
            
            return S_k, v_FF_k

        # 准备扫描输入 (注意：我们需要逆序扫描 0 到 N-1)
        # scan_inputs 的所有数组都需要是 (N, ...) 形状
        scan_inputs = (
            Quuinv_seq[::-1], Qxu_seq[::-1], F_seq[::-1], G_seq[::-1],
            Hxp_seq[::-1], Hup_seq[::-1],
            scxI_grad_seq[:-1][::-1], scxi_grad_seq[:-1][::-1], # 取前 N 个并翻转
            scuI_grad_seq[::-1], scui_grad_seq[::-1]            # 取前 N 个并翻转
        )
        
        # 执行后向扫描
        _, v_FF_reversed = jax.lax.scan(backward_step, S_N, scan_inputs)
        v_FF_seq = v_FF_reversed[::-1] # 翻转回正常时序 0..N-1

        # --- 2. Forward Recursion (计算 xl_grad, ul_grad) ---
        xi_grad_0 = jnp.zeros((nxi, HxNp.shape[1])) # 初始状态梯度为 0
        
        def forward_step(xi_grad_k, inputs):
            (K_fb, v_FF, F, G) = inputs
            
            # ui_grad[k] = K_fb[k] @ xi_grad[k] + v_FF[k]
            ui_grad_k = K_fb @ xi_grad_k + v_FF
            
            # xi_grad[k+1] = F[k] @ xi_grad[k] + G[k] @ ui_grad[k]
            xi_grad_next = F @ xi_grad_k + G @ ui_grad_k
            
            return xi_grad_next, (xi_grad_k, ui_grad_k)

        # 准备前向扫描输入
        fwd_inputs = (K_fb_seq, v_FF_seq, F_seq, G_seq)
        
        # 执行前向扫描
        xi_grad_N, (xi_grad_seq_short, ui_grad_seq) = jax.lax.scan(forward_step, xi_grad_0, fwd_inputs)
        
        # 拼接完整的 xi_grad (包含 N+1 个点)
        xi_grad_seq = jnp.concatenate([xi_grad_seq_short, xi_grad_N[None, ...]], axis=0)
        
        return xi_grad_seq, ui_grad_seq

    @staticmethod
    @partial(jax.jit, static_argnames=['dims'])
    def _jax_subp2_gradient_core(L_mats_tuple, grads_tuple, params_tuple, dims):
        """
        使用 jax.vmap 替代 Python 循环，实现 Subproblem 2 梯度的并行计算。
        这会一次性求解所有时间步的线性方程组。
        """
        # 解包矩阵 (全部是 Stack 后的数组，形状为 (N, ...))
        (Lscxlscxl, Lscxlscul, Lscxlscxc, Lscxlscuc, 
         Lsculscul, Lsculscxc, Lsculscuc, 
         Lscxcscxc, Lscxcscuc, Lscucscuc) = L_mats_tuple
         
        (Lscxlp, Lsculp, Lscxcp, Lscucp,
         xl_grad, ul_grad, xc_grad, uc_grad,
         scxL_grad, scuL_grad, scxC_grad, scuC_grad) = grads_tuple
         
        p, pi = params_tuple
        nxl, nul, nxi, nui, nq = dims
        
        # 定义单步计算函数 (将被 vmap)
        def solve_step_k(Lxlxl, Lxlul, Lxlxc, Lxluc,
                         Lulul, Lulxc, Luluc,
                         Lxcxc, Lxcuc, Lucuc,
                         Lxlp_k, Lulp_k, Lxcp_k, Lucp_k,
                         xl_g, ul_g, xc_g, uc_g,
                         xL_g, uL_g, xC_g, uC_g):
            
            # 1. 构建 Hessian 矩阵 (分块矩阵拼接)
            # 使用 jnp.block 进行高效拼接
            row1 = jnp.block([Lxlxl, Lxlul, Lxlxc, Lxluc])
            row2 = jnp.block([Lxlul.T, Lulul, Lulxc, Luluc])
            row3 = jnp.block([Lxlxc.T, Lulxc.T, Lxcxc, Lxcuc])
            row4 = jnp.block([Lxluc.T, Luluc.T, Lxcuc.T, Lucuc])
            
            L_hessian = jnp.block([[row1], [row2], [row3], [row4]])
            
            # 数值稳定性：增加微小正则项防止奇异
            L_hessian = L_hessian + 1e-6 * jnp.eye(L_hessian.shape[0])

            # 2. 构建 RHS 向量
            # 公式: RHS = Lp - p*grad_primal - grad_dual
            rhs_xl = Lxlp_k - p * xl_g - xL_g
            rhs_ul = Lulp_k - p * ul_g - uL_g
            rhs_xc = Lxcp_k - pi * xc_g - xC_g
            rhs_uc = Lucp_k - pi * uc_g - uC_g
            
            L_trajp = jnp.concatenate([rhs_xl, rhs_ul, rhs_xc, rhs_uc], axis=0)
            
            # 3. 求解线性方程: grad = -H^{-1} @ RHS
            grad_all = -jnp.linalg.solve(L_hessian, L_trajp)
            
            # 4. 拆分结果
            idx = 0
            g_xl = grad_all[idx : idx+nxl]; idx += nxl
            g_ul = grad_all[idx : idx+nul]; idx += nul
            g_xc = grad_all[idx : idx+nxi*nq]; idx += nxi*nq
            g_uc = grad_all[idx : ];
            
            return g_xl, g_ul, g_xc, g_uc

        # 使用 vmap 在时间轴 (axis 0) 上并行
        scxl_g_seq, scul_g_seq, scxc_g_seq, scuc_g_seq = jax.vmap(solve_step_k)(
            Lscxlscxl, Lscxlscul, Lscxlscxc, Lscxlscuc, 
            Lsculscul, Lsculscxc, Lsculscuc, 
            Lscxcscxc, Lscxcscuc, Lscucscuc,
            Lscxlp, Lsculp, Lscxcp, Lscucp,
            xl_grad, ul_grad, xc_grad, uc_grad,
            scxL_grad, scuL_grad, scxC_grad, scuC_grad
        )
        
        return scxl_g_seq, scul_g_seq, scxc_g_seq, scuc_g_seq

    # =========================================================================
    # [Updated] DDP_Cable_Gradient (替换原函数)
    # =========================================================================
    def DDP_Cable_Gradient(self, opt_sol, auxSysi, scxi_grad, scxI_grad, scui_grad, scuI_grad, pi):
        # 1. 准备数据：将字典中的列表转换为堆叠的 JAX 数组 (Stacked Arrays)
        # 假设 opt_sol 中的矩阵已经是 (N, dim, dim) 形状，如果是 list 需要 stack
        def to_jax(x): return jnp.array(x)

        Quuinv = to_jax(opt_sol['Quu_inv']) 
        Qxu    = to_jax(opt_sol['Qxu'])     
        K_fb   = to_jax(opt_sol['K_FB'])    
        F      = to_jax(opt_sol['Fx'])      
        G      = to_jax(opt_sol['Fu'])      
        
        HxNp = to_jax(auxSysi['HxNp'])
        Hxp  = to_jax(auxSysi['Hxp']) 
        Hup  = to_jax(auxSysi['Hup'])
        
        scxI_grad = to_jax(scxI_grad) 
        scxi_grad = to_jax(scxi_grad)
        scuI_grad = to_jax(scuI_grad) 
        scui_grad = to_jax(scui_grad)

        dims = (self.N, self.nxi, self.nui)

        # 2. 调用静态 JAX 核心计算函数
        xi_grad_seq, ui_grad_seq = self._jax_ddp_gradient_core(
            Quuinv, Qxu, K_fb, F, G,
            HxNp, Hxp, Hup,
            scxI_grad, scxi_grad, scuI_grad, scui_grad,
            pi, dims
        )

        # 3. 格式还原 (转回 List of Numpy Arrays 以兼容旧代码接口)
        xi_grad_np = np.array(xi_grad_seq)
        ui_grad_np = np.array(ui_grad_seq)
        
        # 拆分为 list
        xi_grad_list = [xi_grad_np[k] for k in range(self.N + 1)]
        ui_grad_list = [ui_grad_np[k] for k in range(self.N)]

        grad_outi = {
            "xi_grad": xi_grad_list,
            "ui_grad": ui_grad_list
        }
        
        return grad_outi
    
    def DDP_Cable_Gradient_Batched(self, opt_solc_list, auxSysi_list, scxi_grad_list, scxI_grad_list, scui_grad_list, scuI_grad_list, pi):
        """
        [真正的 Batch 版] 并行处理所有缆索的 DDP 梯度
        """
        # ==============================================================
        # 1. 数据堆叠 (Stacking): 将 List of Dicts 转换为 Stacked Arrays
        #    目标形状: (nq, N, dim, dim)
        # ==============================================================
        
        # 辅助函数：从 list 中提取某个 key 的数据并堆叠
        def get_stack(key, src_list):
            # src_list 是 nq 个字典的列表
            # 假设每个矩阵已经是 numpy array，直接 stack
            return jnp.array([item[key] for item in src_list])

        # 提取矩阵 (Batch size = nq)
        Quuinv = get_stack('Quu_inv', opt_solc_list) # (nq, N, nui, nui)
        Qxu    = get_stack('Qxu', opt_solc_list)
        K_fb   = get_stack('K_FB', opt_solc_list)
        F      = get_stack('Fx', opt_solc_list)
        G      = get_stack('Fu', opt_solc_list)

        HxNp = get_stack('HxNp', auxSysi_list)
        Hxp  = get_stack('Hxp', auxSysi_list)
        Hup  = get_stack('Hup', auxSysi_list)

        # 梯度堆叠 (输入已经是 list of (N+1, dim) arrays)
        # 这里的输入 list 长度也是 nq
        scxi_grad = jnp.array(scxi_grad_list) # (nq, N+1, nxi, n_Pauto)
        scxI_grad = jnp.array(scxI_grad_list)
        scui_grad = jnp.array(scui_grad_list) # (nq, N, nui, n_Pauto)
        scuI_grad = jnp.array(scuI_grad_list)

        dims = (self.N, self.nxi, self.nui)

        # ==============================================================
        # 2. 调用 JAX 并行核心 (vmap over cables)
        # ==============================================================
        # 对 _jax_ddp_gradient_core 进行向量化映射 (vmap)
        # in_axes=(0,...) 表示第0维是 Batch 维 (即 nq)
        # None 表示该参数不需要向量化 (如 dims, pi)
        
        batch_core = jax.vmap(self._jax_ddp_gradient_core, in_axes=(0,0,0,0,0, 0,0,0, 0,0,0,0, None, None))
        
        xi_grad_seq, ui_grad_seq = batch_core(
            Quuinv, Qxu, K_fb, F, G,
            HxNp, Hxp, Hup,
            scxI_grad, scxi_grad, scuI_grad, scui_grad,
            pi, dims
        )

        # ==============================================================
        # 3. 结果解包 (Back to List of Dicts 以兼容旧代码)
        # ==============================================================
        grad_outc = []
        for i in range(int(self.nq)):
            # 将 JAX Array 转回 Numpy List 结构
            # xi_grad_seq[i] 是 (N+1, nxi, n_Pauto)
            g_xi = [np.array(xi_grad_seq[i, k]) for k in range(self.N + 1)]
            g_ui = [np.array(ui_grad_seq[i, k]) for k in range(self.N)]
            grad_outc.append({'xi_grad': g_xi, 'ui_grad': g_ui})
            
        return grad_outc




    # =========================================================================
    # [Updated] SubP2_Gradient (替换原函数)
    # =========================================================================
    def SubP2_Gradient(self, auxSys2, grad_outl, grad_outc, scxL_grad, scuL_grad, scxC_grad, scuC_grad, p, pi):
        # 1. 数据准备：将输入全部转换为 (N, ...) 的 JAX 数组
        # 只需要前 N 个时间步用于循环计算 (终端步单独处理)
        def stack_arr(l): return jnp.array(l)

        # 提取矩阵
        Lscxlscxl = stack_arr(auxSys2['Lscxlscxl'][:self.N])
        Lscxlscul = stack_arr(auxSys2['Lscxlscul'])
        Lscxlscxc = stack_arr(auxSys2['Lscxlscxc'][:self.N])
        Lscxlscuc = stack_arr(auxSys2['Lscxlscuc'])
        Lsculscul = stack_arr(auxSys2['Lsculscul'])
        Lsculscxc = stack_arr(auxSys2['Lsculscxc'])
        Lsculscuc = stack_arr(auxSys2['Lsculscuc'])
        Lscxcscxc = stack_arr(auxSys2['Lscxcscxc'][:self.N])
        Lscxcscuc = stack_arr(auxSys2['Lscxcscuc'])
        Lscucscuc = stack_arr(auxSys2['Lscucscuc'])
        
        Lscxlp = stack_arr(auxSys2['Lscxlp'][:self.N])
        Lsculp = stack_arr(auxSys2['Lsculp'])
        Lscxcp = stack_arr(auxSys2['Lscxcp'][:self.N])
        Lscucp = stack_arr(auxSys2['Lscucp'])

        # 提取梯度输入
        xl_grad = stack_arr(grad_outl['xl_grad'][:self.N])
        ul_grad = stack_arr(grad_outl['ul_grad'])
        scxL_grad_in = stack_arr(scxL_grad[:self.N])
        scuL_grad_in = stack_arr(scuL_grad)
        scxC_grad_in = stack_arr(scxC_grad[:self.N])
        scuC_grad_in = stack_arr(scuC_grad)

        # 合并所有缆索的梯度 (从 list of dicts -> stacked array)
        # 目标: 将 nq 个缆索的梯度合并到一维 -> (N, nxi*nq)
        xc_grad_list = []
        uc_grad_list = []
        for k in range(self.N):
            # 将每个缆索在 k 时刻的梯度拼接
            x_k = np.concatenate([grad_outc[i]['xi_grad'][k] for i in range(int(self.nq))], axis=0)
            u_k = np.concatenate([grad_outc[i]['ui_grad'][k] for i in range(int(self.nq))], axis=0)
            xc_grad_list.append(x_k)
            uc_grad_list.append(u_k)
            
        xc_grad = jnp.array(xc_grad_list)
        uc_grad = jnp.array(uc_grad_list)

        # 2. 调用 JAX vmap 核心 (计算 0 到 N-1 步)
        L_mats_tuple = (Lscxlscxl, Lscxlscul, Lscxlscxc, Lscxlscuc, 
                        Lsculscul, Lsculscxc, Lsculscuc, 
                        Lscxcscxc, Lscxcscuc, Lscucscuc)
                        
        grads_tuple = (Lscxlp, Lsculp, Lscxcp, Lscucp,
                       xl_grad, ul_grad, xc_grad, uc_grad,
                       scxL_grad_in, scuL_grad_in, scxC_grad_in, scuC_grad_in)
                       
        params_tuple = (p, pi)
        dims = (self.nxl, self.nul, self.nxi, self.nui, int(self.nq))

        scxl_g_seq, scul_g_seq, scxc_g_seq, scuc_g_seq = self._jax_subp2_gradient_core(
            L_mats_tuple, grads_tuple, params_tuple, dims
        )

        # 3. 处理终端步 N (Separate calculation)
        # 终端步没有控制变量 u，矩阵结构不同，通常手动计算
        # 使用 JAX 保持一致性
        L_hessian_N = jnp.block([
            [jnp.array(auxSys2['Lscxlscxl'][self.N]), jnp.array(auxSys2['Lscxlscxc'][self.N])],
            [jnp.array(auxSys2['Lscxlscxc'][self.N]).T, jnp.array(auxSys2['Lscxcscxc'][self.N])]
        ])
        L_hessian_N += 1e-6 * jnp.eye(L_hessian_N.shape[0])
        
        xl_g_N = jnp.array(grad_outl['xl_grad'][self.N])
        xc_g_N = jnp.concatenate([grad_outc[i]['xi_grad'][self.N] for i in range(int(self.nq))], axis=0)
        xL_g_N = jnp.array(scxL_grad[self.N])
        xC_g_N = jnp.array(scxC_grad[self.N])
        
        rhs_xl_N = jnp.array(auxSys2['Lscxlp'][self.N]) - p * xl_g_N - xL_g_N
        rhs_xc_N = jnp.array(auxSys2['Lscxcp'][self.N]) - pi * xc_g_N - xC_g_N
        
        L_trajp_N = jnp.concatenate([rhs_xl_N, rhs_xc_N], axis=0)
        grad_N = -jnp.linalg.solve(L_hessian_N, L_trajp_N)
        
        scxl_grad_N = grad_N[0:self.nxl]
        scxc_grad_N = grad_N[self.nxl:]

        # 4. 结果打包 (Convert to List of Numpy Arrays)
        scxl_g_seq = np.array(scxl_g_seq); scul_g_seq = np.array(scul_g_seq)
        scxc_g_seq = np.array(scxc_g_seq); scuc_g_seq = np.array(scuc_g_seq)
        
        scxl_grad_list = [scxl_g_seq[k] for k in range(self.N)] + [np.array(scxl_grad_N)]
        scul_grad_list = [scul_g_seq[k] for k in range(self.N)]
        scxc_grad_list = [scxc_g_seq[k] for k in range(self.N)] + [np.array(scxc_grad_N)]
        scuc_grad_list = [scuc_g_seq[k] for k in range(self.N)]

        grad_out2 = {
            "scxl_grad": scxl_grad_list,
            "scul_grad": scul_grad_list,
            "scxc_grad": scxc_grad_list,
            "scuc_grad": scuc_grad_list
        }
        
        return grad_out2
    
    # def DDP_Cable_Gradient(self,opt_sol,auxSysi, scxi_grad, scxI_grad, scui_grad, scuI_grad, pi):
    #     Quuinv, Qxu, K_fb, F, G  = opt_sol['Quu_inv'], opt_sol['Qxu'], opt_sol['K_FB'], opt_sol['Fx'], opt_sol['Fu']
    #     HxNp, Hxp, Hup = auxSysi['HxNp'], auxSysi['Hxp'], auxSysi['Hup']
    #     S          = (self.N+1)*[np.zeros((self.nxi,self.n_Pauto))]
    #     S[self.N]  = HxNp + scxI_grad[self.N] - pi*scxi_grad[self.N] # reduced to HxNp only in the single-agent problem
    #     v_FF       = self.N*[np.zeros((self.nui,self.n_Pauto))]
    #     xi_grad    = (self.N+1)*[np.zeros((self.nxi,self.n_Pauto))] 
    #     ui_grad    = self.N*[np.zeros((self.nui,self.n_Pauto))]
    #     #-------Backward recursion-------#         
    #     for k in reversed(range(self.N)): 
    #         Hxp_k    = Hxp[k] + scxI_grad[k] - pi*scxi_grad[k]
    #         Hup_k    = Hup[k] + scuI_grad[k] - pi*scui_grad[k]
    #         v_FF[k]  = -Quuinv[k]@(Hup_k + G[k].T@S[k+1])
    #         S[k]     = Hxp_k + F[k].T@S[k+1] + Qxu[k]@v_FF[k] # s[0] not used
    #     #-------Foreward recursion-------#
    #     for k in range(self.N):
    #         ui_grad[k]  = K_fb[k]@xi_grad[k]+v_FF[k]
    #         xi_grad[k+1]= F[k]@xi_grad[k]+G[k]@ui_grad[k]

    #     grad_outi ={"xi_grad":xi_grad,
    #                "ui_grad":ui_grad
    #             }
        
    #     return grad_outi


    # def SubP2_Gradient(self,auxSys2,grad_outl,grad_outc,scxL_grad,scuL_grad,scxC_grad,scuC_grad,p,pi):
    #     xl_grad   = grad_outl['xl_grad']
    #     ul_grad   = grad_outl['ul_grad']
    #     Lscxlscxl = auxSys2['Lscxlscxl']
    #     Lscxlscul = auxSys2['Lscxlscul']
    #     Lscxlscxc = auxSys2['Lscxlscxc']
    #     Lscxlscuc = auxSys2['Lscxlscuc']
    #     Lsculscul = auxSys2['Lsculscul']
    #     Lsculscxc = auxSys2['Lsculscxc']
    #     Lsculscuc = auxSys2['Lsculscuc']
    #     Lscxcscxc = auxSys2['Lscxcscxc']
    #     Lscxcscuc = auxSys2['Lscxcscuc']
    #     Lscucscuc = auxSys2['Lscucscuc']
    #     Lscxlp    = auxSys2['Lscxlp']
    #     Lsculp    = auxSys2['Lsculp']
    #     Lscxcp    = auxSys2['Lscxcp']
    #     Lscucp    = auxSys2['Lscucp']
    #     scxl_grad = (self.N+1)*[np.zeros((self.nxl,self.n_Pauto))]
    #     scul_grad = self.N*[np.zeros((self.nul,self.n_Pauto))]
    #     scxc_grad = (self.N+1)*[np.zeros((self.nxi*int(self.nq),self.n_Pauto))]
    #     scuc_grad = self.N*[np.zeros((self.nui*int(self.nq),self.n_Pauto))]

    #     for k in range(self.N):
    #         L_hessian_k = vertcat(
    #                             horzcat(Lscxlscxl[k],   Lscxlscul[k],   Lscxlscxc[k],   Lscxlscuc[k]),
    #                             horzcat(Lscxlscul[k].T, Lsculscul[k],   Lsculscxc[k],   Lsculscuc[k]),
    #                             horzcat(Lscxlscxc[k].T, Lsculscxc[k].T, Lscxcscxc[k],   Lscxcscuc[k]),
    #                             horzcat(Lscxlscuc[k].T, Lsculscuc[k].T, Lscxcscuc[k].T, Lscucscuc[k])
    #                             )
    #         xl_grad_k   = xl_grad[k]
    #         ul_grad_k   = ul_grad[k]
    #         scxL_grad_k = scxL_grad[k]
    #         scuL_grad_k = scuL_grad[k]
    #         scxC_grad_k = scxC_grad[k]
    #         scuC_grad_k = scuC_grad[k]
    #         xc_grad_k   = grad_outc[0]['xi_grad'][k]
    #         uc_grad_k   = grad_outc[0]['ui_grad'][k]
    #         for i in range(1,int(self.nq)):
    #             xc_grad_k = np.vstack((xc_grad_k,grad_outc[i]['xi_grad'][k]))
    #             uc_grad_k = np.vstack((uc_grad_k,grad_outc[i]['ui_grad'][k]))
            
    #         L_trajp_k   = vertcat(
    #                             horzcat(Lscxlp[k] - p*xl_grad_k - scxL_grad_k),
    #                             horzcat(Lsculp[k] - p*ul_grad_k - scuL_grad_k),
    #                             horzcat(Lscxcp[k] - pi*xc_grad_k - scxC_grad_k),
    #                             horzcat(Lscucp[k] - pi*uc_grad_k - scuC_grad_k)
    #                             )
    #         # ================= [新增: 数值稳定性保护] =================
    #         # 1. 检查矩阵是否包含 NaN 或 Inf
    #         if not np.all(np.isfinite(L_hessian_k)):
    #             print(f"[Warning] L_hessian_k contains NaNs or Infs at step {k}! Resetting to Identity.")
    #             L_hessian_k = np.eye(L_hessian_k.shape[0]) * 1.0

    #         # 2. 安全计算特征值
    #         try:
    #             min_eigval = np.min(LA.eigvalsh(L_hessian_k + 1e-5*np.eye(L_hessian_k.shape[0])))
    #         except LA.LinAlgError:
    #             print(f"[Warning] Eigenvalue computation failed at step {k}. Forcing regularization.")
    #             min_eigval = -1.0 

    #         # 3. 修正非正定矩阵 (就地修改 L_hessian_k)
    #         if min_eigval < 1e-6:
    #             reg_val = abs(min_eigval) + 1e-3
    #             L_hessian_k += reg_val * np.eye(L_hessian_k.shape[0])
    #         # ========================================================

    #         # 4. 求逆并计算梯度
    #         # 注意：这里直接求逆即可，因为上面已经保证了 L_hessian_k 是正定的
    #         # 不需要再加额外的 reg*Identity，除非你想要双重保险
    #         inv_L_hessian_k = LA.inv(L_hessian_k)
            
    #         grad_subp2_k    = -inv_L_hessian_k @ L_trajp_k
            
    #         scxl_grad[k]    = grad_subp2_k[0:self.nxl,:]
    #         scul_grad[k]    = grad_subp2_k[self.nxl:(self.nxl+self.nul),:]
    #         scxc_grad[k]    = grad_subp2_k[(self.nxl+self.nul):(self.nxl+self.nul+self.nxi*int(self.nq)),:]
    #         scuc_grad[k]    = grad_subp2_k[(self.nxl+self.nul+self.nxi*int(self.nq)):(self.nxl+self.nul+self.nxi*int(self.nq)+self.nui*int(self.nq)),:]
    #         inv_L_hessian_k = LA.inv(L_hessian_k)
    #         # inv_L_hessian_k = LA.inv(L_hessian_k + reg*np.identity(self.nxl+self.nul+self.nxi*int(self.nq)+self.nui*int(self.nq)))
    #         grad_subp2_k    = -inv_L_hessian_k@L_trajp_k
    #         scxl_grad[k]    = grad_subp2_k[0:self.nxl,:]
    #         scul_grad[k]    = grad_subp2_k[self.nxl:(self.nxl+self.nul),:]
    #         scxc_grad[k]    = grad_subp2_k[(self.nxl+self.nul):(self.nxl+self.nul+self.nxi*int(self.nq)),:]
    #         scuc_grad[k]    = grad_subp2_k[(self.nxl+self.nul+self.nxi*int(self.nq)):(self.nxl+self.nul+self.nxi*int(self.nq)+self.nui*int(self.nq)),:]
    #     # terminal gradients
    #     L_hessian_N = vertcat(
    #                             horzcat(Lscxlscxl[self.N],   Lscxlscxc[self.N]),
    #                             horzcat(Lscxlscxc[self.N].T, Lscxcscxc[self.N])
    #                             )
    #     xl_grad_N   = xl_grad[self.N]
    #     xc_grad_N   = grad_outc[0]['xi_grad'][self.N]
    #     for i in range(1,int(self.nq)):
    #         xc_grad_N = np.vstack((xc_grad_N,grad_outc[i]['xi_grad'][self.N]))
    #     scxL_grad_N = scxL_grad[self.N]
    #     scxC_grad_N = scxC_grad[self.N]
    #     L_trajp_N   = vertcat(
    #                         horzcat(Lscxlp[self.N] - p*xl_grad_N - scxL_grad_N),
    #                         horzcat(Lscxcp[self.N] - pi*xc_grad_N - scxC_grad_N)
    #                         )
    #     inv_L_hessian_N = LA.inv(L_hessian_N)
    #     grad_subp2_N    = -inv_L_hessian_N@L_trajp_N
    #     scxl_grad[self.N] = grad_subp2_N[0:self.nxl,:]
    #     scxc_grad[self.N] = grad_subp2_N[self.nxl:(self.nxl+self.nxi*int(self.nq)),:]

    #     grad_out2 = {
    #                 "scxl_grad":scxl_grad,
    #                 "scul_grad":scul_grad,
    #                 "scxc_grad":scxc_grad,
    #                 "scuc_grad":scuc_grad
    #                 }
        
    #     return grad_out2
    

    def SubP3_Gradient(self,auxSys3,grad_outl,grad_outc,grad_out2,scxL_grad,scuL_grad,scxC_grad,scuC_grad,p,pi):
        xl_grad         = grad_outl['xl_grad']
        ul_grad         = grad_outl['ul_grad']
        scxl_grad       = grad_out2['scxl_grad']
        scul_grad       = grad_out2['scul_grad']
        scxc_grad       = grad_out2['scxc_grad']
        scuc_grad       = grad_out2['scuc_grad']
        dscxL_updatedp  = auxSys3['dscxL_updatedp']
        dscuL_updatedp  = auxSys3['dscuL_updatedp']
        dscxC_updatedp  = auxSys3['dscxC_updatedp']
        dscuC_updatedp  = auxSys3['dscuC_updatedp']
        scxL_grad_new   = (self.N+1)*[np.zeros((self.nxl,self.n_Pauto))]
        scuL_grad_new   = self.N*[np.zeros((self.nul,self.n_Pauto))]
        scxC_grad_new   = (self.N+1)*[np.zeros((self.nxi*int(self.nq),self.n_Pauto))]
        scuC_grad_new   = self.N*[np.zeros((self.nui*int(self.nq),self.n_Pauto))]
        for k in range(self.N):
            xc_grad_k   = grad_outc[0]['xi_grad'][k]
            uc_grad_k   = grad_outc[0]['ui_grad'][k]
            for i in range(1,int(self.nq)):
                xc_grad_k = np.vstack((xc_grad_k,grad_outc[i]['xi_grad'][k]))
                uc_grad_k = np.vstack((uc_grad_k,grad_outc[i]['ui_grad'][k]))
            scxL_grad_new[k] = scxL_grad[k] + p*(xl_grad[k] - scxl_grad[k]) + dscxL_updatedp[k]
            scuL_grad_new[k] = scuL_grad[k] + p*(ul_grad[k] - scul_grad[k]) + dscuL_updatedp[k]
            scxC_grad_new[k] = scxC_grad[k] + pi*(xc_grad_k - scxc_grad[k]) + dscxC_updatedp[k]
            scuC_grad_new[k] = scuC_grad[k] + pi*(uc_grad_k - scuc_grad[k]) + dscuC_updatedp[k]
        # terminal gradients
        xc_grad_N   = grad_outc[0]['xi_grad'][self.N]
        for i in range(1,int(self.nq)):
            xc_grad_N = np.vstack((xc_grad_N,grad_outc[i]['xi_grad'][self.N]))
        scxL_grad_new[self.N]= scxL_grad[self.N] + p*(xl_grad[self.N] - scxl_grad[self.N]) + dscxL_updatedp[self.N]
        scxC_grad_new[self.N]= scxC_grad[self.N] + pi*(xc_grad_N - scxc_grad[self.N]) + dscxC_updatedp[self.N]

        grad_out3 = {
            "scxL_grad":scxL_grad_new,
            "scuL_grad":scuL_grad_new,
            "scxC_grad":scxC_grad_new,
            "scuC_grad":scuC_grad_new
        }

        return grad_out3
    

    def ADMM_Gradient_Solver(self,Opt_Sol1_l, Opt_Sol1_cddp, Opt_Sol1_c, Opt_Sol2, Opt_Sol3, Ref_xl, Ref_ul, ref_xq, ref_uq, weight1, weight2):
        # initialize the gradient trajectories of SubP2 and SubP3
        scxl_grad = (self.N+1)*[np.zeros((self.nxl,self.n_Pauto))]
        scul_grad = self.N*[np.zeros((self.nul,self.n_Pauto))]
        scxL_grad = (self.N+1)*[np.zeros((self.nxl,self.n_Pauto))]
        scuL_grad = self.N*[np.zeros((self.nul,self.n_Pauto))]
        scxc_grad = (self.N+1)*[np.zeros((self.nxi*int(self.nq),self.n_Pauto))]
        scuc_grad = self.N*[np.zeros((self.nui*int(self.nq),self.n_Pauto))]
        scxC_grad = (self.N+1)*[np.zeros((self.nxi*int(self.nq),self.n_Pauto))]
        scuC_grad = self.N*[np.zeros((self.nui*int(self.nq),self.n_Pauto))]
        # initial trajectories, same as those used in the ADMM recursion in the forward pass
        scxl      = np.zeros((self.N+1,self.nxl))
        scul      = np.zeros((self.N,self.nul))
        for k in range(self.N):
            scul[k,:] = Ref_ul[k*self.nul:(k+1)*self.nul]
            scxl[k,:] = np.reshape(self.model_l_fn(xl0=scxl[k,:],ul0=scul[k,:])['mdynlf'].full(),self.nxl)
        scxl[self.N,:]= Ref_xl[self.N*self.nxl:(self.N+1)*self.nxl]
        scxc      = [np.zeros((self.N+1,self.nxi)) for _ in range(int(self.nq))] 
        scuc      = [np.zeros((self.N,self.nui)) for _ in range(int(self.nq))] 
        for i in range(int(self.nq)):
            for k in range(self.N):
                scuc[i][k,:] = ref_uq[i*self.nui:(i+1)*self.nui]
                scxc[i][k,:] = np.reshape(self.model_i_fn(xi0=scxc[i][k,:],ui0=scuc[i][k,:])['mdynif'].full(),self.nxi)
            scxc[i][self.N,:] = ref_xq[i][self.N*self.nxi:(self.N+1)*self.nxi]
        scxL      = np.zeros((self.N+1,self.nxl))
        scuL      = np.zeros((self.N,self.nul))
        scxC      = [np.zeros((self.N+1,self.nxi)) for _ in range(int(self.nq))] 
        scuC      = [np.zeros((self.N,self.nui)) for _ in range(int(self.nq))] 
        # lists for storing gradient trajectories
        Grad_Out1l = []
        Grad_Out1c = []
        Grad_Out2 = []
        Grad_Out3 = []
        self.max_iter_ADMM = 2
        Pauto     = np.concatenate((weight1,weight2))
        for i_ADMM in range(self.max_iter_ADMM):
            # gradients of Subproblem1
            opt_sol   = Opt_Sol1_l[i_ADMM]
            auxSysl   = self.Get_AuxSys_DDP_Load(opt_sol,Ref_xl,Ref_ul,scxl,scul,scxL,scuL,weight1)
            grad_outl = self.DDP_Load_Gradient(opt_sol,auxSysl, scxl_grad, scxL_grad, scul_grad, scuL_grad, weight1[-1])
            #修改并行
            opt_solc_list = []
            auxSysi_list = []
            scxi_grad_list = []
            scxI_grad_list = []
            scui_grad_list = []
            scuI_grad_list = []
            
            for i in range(int(self.nq)):
                # 准备数据 (CPU/CasADi计算)
                opt_solc = Opt_Sol1_cddp[i_ADMM][i]
                Ref_xi   = ref_xq[i]
                Ref_ui   = ref_uq[i*self.nui:(i+1)*self.nui]
                scxi     = scxc[i]
                scui     = scuc[i]
                scxI     = scxC[i]
                scuI     = scuC[i]
                
                # CasADi 导数计算 (串行，无法避免，除非重写AuxSys)
                auxSysi  = self.Get_AuxSys_DDP_Cable(opt_solc,Ref_xi,Ref_ui,scxi,scui,scxI,scuI,weight2)
                
                # 准备梯度输入数组
                # 注意：这里需要把 list of arrays 转为 array (N+1, dim)
                scxi_g_curr = np.zeros((self.N+1, self.nxi, self.n_Pauto))
                scxI_g_curr = np.zeros((self.N+1, self.nxi, self.n_Pauto))
                scui_g_curr = np.zeros((self.N, self.nui, self.n_Pauto))
                scuI_g_curr = np.zeros((self.N, self.nui, self.n_Pauto))
                
                for k in range(self.N):
                    scxi_g_curr[k] = np.reshape(scxc_grad[k][i*self.nxi:(i+1)*self.nxi,:],(self.nxi,self.n_Pauto))
                    scxI_g_curr[k] = np.reshape(scxC_grad[k][i*self.nxi:(i+1)*self.nxi,:],(self.nxi,self.n_Pauto))
                    scui_g_curr[k] = np.reshape(scuc_grad[k][i*self.nui:(i+1)*self.nui,:],(self.nui,self.n_Pauto))
                    scuI_g_curr[k] = np.reshape(scuC_grad[k][i*self.nui:(i+1)*self.nui,:],(self.nui,self.n_Pauto))
                scxi_g_curr[self.N] = np.reshape(scxc_grad[self.N][i*self.nxi:(i+1)*self.nxi,:],(self.nxi,self.n_Pauto))
                scxI_g_curr[self.N] = np.reshape(scxC_grad[self.N][i*self.nxi:(i+1)*self.nxi,:],(self.nxi,self.n_Pauto))
                
                # 存入列表
                opt_solc_list.append(opt_solc)
                auxSysi_list.append(auxSysi)
                scxi_grad_list.append(scxi_g_curr)
                scxI_grad_list.append(scxI_g_curr)
                scui_grad_list.append(scui_g_curr)
                scuI_grad_list.append(scuI_g_curr)

            # [Modified] 一次性并行计算所有缆索梯度
            grad_outc = self.DDP_Cable_Gradient_Batched(
                opt_solc_list, auxSysi_list, 
                scxi_grad_list, scxI_grad_list, scui_grad_list, scuI_grad_list, 
                weight2[-1]
            )
            # --- 3. Subproblem 2 Gradient ---
            opt_sol1_c = Opt_Sol1_c[i_ADMM]
            opt_sol2   = Opt_Sol2[i_ADMM]
            # Get_AuxSys_SubP2 内部可能已经处理了所有缆索的数据，这里通常是一次调用
            auxSys2    = self.Get_AuxSys_SubP2(opt_sol,opt_sol1_c,opt_sol2,scxL,scuL,scxC,scuC,Pauto)
            
            # SubP2_Gradient 已经被我们改写为 JAX vmap 版本，直接调用即可
            grad_out2  = self.SubP2_Gradient(auxSys2,grad_outl,grad_outc,scxL_grad,scuL_grad,scxC_grad,scuC_grad,weight1[-1],weight2[-1]) 
            
            # --- 4. Subproblem 3 Gradient ---
            auxSys3    = self.Get_AuxSys_SubP3(opt_sol,opt_sol1_c,opt_sol2)
            grad_out3  = self.SubP3_Gradient(auxSys3,grad_outl,grad_outc,grad_out2,scxL_grad,scuL_grad,scxC_grad,scuC_grad,weight1[-1],weight2[-1])

            # --- 5. Update for Next Iteration ---
            scxl = opt_sol2['scxl_traj']
            scul = opt_sol2['scul_traj']
            scxc = opt_sol2['scxc_traj']
            scuc = opt_sol2['scuc_traj']
            
            opt_sol3 = Opt_Sol3[i_ADMM]
            scxL = opt_sol3['scxL_traj_new']
            scuL = opt_sol3['scuL_traj_new']
            scxC = opt_sol3['scxC_traj_new']
            scuC = opt_sol3['scuC_traj_new']
            
            scxl_grad = grad_out2['scxl_grad']
            scul_grad = grad_out2['scul_grad']
            scxc_grad = grad_out2['scxc_grad']
            scuc_grad = grad_out2['scuc_grad']
            
            scxL_grad = grad_out3['scxL_grad']
            scuL_grad = grad_out3['scuL_grad']
            scxC_grad = grad_out3['scxC_grad']
            scuC_grad = grad_out3['scuC_grad']

            # Save Results
            Grad_Out1l.append(grad_outl)
            Grad_Out1c.append(grad_outc)
            Grad_Out2.append(grad_out2)
            Grad_Out3.append(grad_out3)
        
            return Grad_Out1l, Grad_Out1c, Grad_Out2, Grad_Out3

    

class Gradient_Solver:
    def __init__(self, sysm_para, horizon, xl, ul, scxl, scul, xi, ui, scxi, scui, P_auto, weight1, weight2):
        self.nxl    = xl.numel()
        self.nul    = ul.numel()
        self.nxi    = xi.numel()
        self.nui    = ui.numel()
        self.n_Pauto= P_auto.numel()
        self.npl    = weight1.numel()
        self.npi    = weight2.numel()
        self.nq     = int(sysm_para[8])
        self.N      = horizon
        self.xl     = xl
        self.ul     = ul
        self.xi     = xi
        self.ui     = ui
        self.scxl   = scxl
        self.scul   = scul
        self.scxi   = scxi
        self.scui   = scui
        self.Pauto  = P_auto
        self.xl_ref = SX.sym('xl_ref',self.nxl)
        self.xi_ref = SX.sym('xi_ref',self.nxi)
        # boundaries of the hyperparameters
        self.p_min  = 1e-2 # small value leads to numerical instability
        self.p_max  = 1e3
        #------------- loss definition -------------#
        # tracking loss
        self.w_track  = 1
        track_error_l = self.xl - self.xl_ref
        track_error_i = self.xi - self.xi_ref
        self.loss_track_l = track_error_l.T@track_error_l
        weight_i      = np.diag(np.array([1,1,1,0,0,0,1,0]))
        self.loss_track_i = track_error_i.T@weight_i@track_error_i
        # primal residual loss
        self.w_rp    = 1
        self.w_i_rp  = 0.5
        r_primal_xl  = self.xl - self.scxl
        r_primal_ul  = self.ul - self.scul
        self.loss_rpl = r_primal_xl.T@r_primal_xl + r_primal_ul.T@r_primal_ul
        self.loss_rpl_N = r_primal_xl.T@r_primal_xl
        r_primal_xi  = self.xi - self.scxi
        r_primal_ui  = self.ui - self.scui
        self.loss_rpi = r_primal_xi.T@r_primal_xi + r_primal_ui.T@r_primal_ui
        self.loss_rpi_N = r_primal_xi.T@r_primal_xi

    def Set_Parameters(self,tunable_para,p_min):
        weight       = np.zeros(self.n_Pauto)
        for j in range(self.n_Pauto):
            if (j==2*self.nxl+self.nul):
                weight[j]= p_min + (self.p_max - p_min) * 1/(1+np.exp(-tunable_para[j]))
            elif (j== 2*self.nxl+self.nul+2*self.nxi+self.nui + 1):
                weight[j]= p_min + (self.p_max - p_min) * 1/(1+np.exp(-tunable_para[j]))
            else:
                weight[j]= self.p_min + (self.p_max - self.p_min) * 1/(1+np.exp(-tunable_para[j])) # sigmoid boundedness
        return weight
    
    def Set_Parameters_evaluate(self,tunable_para,p_min):
        weight       = np.zeros(self.n_Pauto)
        for j in range(self.n_Pauto):
            if (j==2*self.nxl+self.nul):
                weight[j]= p_min + (self.p_max - p_min) * 1/(1+np.exp(-tunable_para[j]))
            elif (j== 2*self.nxl+self.nul+2*self.nxi+self.nui + 1):
                weight[j]= p_min + (self.p_max - p_min) * 1/(1+np.exp(-tunable_para[j]))
            else:
                weight[j]= self.p_min + (self.p_max - self.p_min) * 1/(1+np.exp(-tunable_para[j])) # sigmoid boundedness
        return weight

    def Set_Parameters_nn_l(self,tunable_para,pl_min):
        weight       = np.zeros(self.npl)
        for k in range(self.npl):
            if (k==self.npl-1):
                weight[k]= pl_min + (self.p_max - pl_min) * tunable_para[0,k]
            else:
                weight[k]= self.p_min + (self.p_max - self.p_min) * tunable_para[0,k] # sigmoid boundedness
        return weight
    
    def Set_Parameters_nn_i(self,tunable_para,pi_min):
        weight       = np.zeros(self.npi)
        for k in range(self.npi):
            if (k== self.npi-1):
                weight[k]= pi_min + (self.p_max - pi_min) * tunable_para[0,k]
            else:
                weight[k]= self.p_min + (self.p_max - self.p_min) * tunable_para[0,k] # sigmoid boundedness
        return weight
    
    def Set_Parameters_nn_l_evaluate(self,tunable_para,pl_min):
        weight       = np.zeros(self.npl)
        for k in range(self.npl):
            if (k==self.npl-1):
                weight[k]= pl_min + (self.p_max - pl_min) * tunable_para[0,k]
            else:
                weight[k]= self.p_min + (self.p_max - self.p_min) * tunable_para[0,k] # sigmoid boundedness
        return weight
    
    def Set_Parameters_nn_i_evaluate(self,tunable_para,pi_min):
        weight       = np.zeros(self.npi)
        for k in range(self.npi):
            if (k== self.npi-1):
                weight[k]= pi_min + (self.p_max - pi_min) * tunable_para[0,k]
            else:
                weight[k]= self.p_min + (self.p_max - self.p_min) * tunable_para[0,k] # sigmoid boundedness
        return weight

    def ChainRule_Gradient(self,tunable_para,p_min):
        Tunable      = SX.sym('Tp',1,self.n_Pauto)
        Weight       = SX.sym('wp',1,self.n_Pauto)
        for k in range(self.n_Pauto):
            if k==2*self.nxl+self.nul:
                Weight[k]= p_min + (self.p_max - p_min) * 1/(1+exp(-Tunable[k]))
            elif k== 2*self.nxl+self.nul+2*self.nxi+self.nui + 1:
                Weight[k]= p_min + (self.p_max - p_min) * 1/(1+exp(-Tunable[k]))
            else:
                Weight[k]= self.p_min + (self.p_max - self.p_min) * 1/(1 + exp(-Tunable[k])) # sigmoid boundedness
        dWdT         = jacobian(Weight,Tunable)
        dWdT_fn      = Function('dWdT',[Tunable],[dWdT],['Tp0'],['dWdT_f'])
        weight_grad  = dWdT_fn(Tp0=tunable_para)['dWdT_f'].full()

        return weight_grad
    
    def ChainRule_Gradient_nn_l(self,tunable_para,pl_min):
        Tunable      = SX.sym('Tp',1,self.npl)
        Weight       = SX.sym('wp',1,self.npl)
        for k in range(self.npl):
            if k==2*self.nxl+self.nul:
                Weight[k]= pl_min + (self.p_max - pl_min) * Tunable[k]
            else:
                Weight[k]= self.p_min + (self.p_max - self.p_min) * Tunable[k] # sigmoid boundedness
        dWdT         = jacobian(Weight,Tunable)
        dWdT_fn      = Function('dWdT',[Tunable],[dWdT],['Tp0'],['dWdT_f'])
        weight_grad  = dWdT_fn(Tp0=tunable_para)['dWdT_f'].full()
        return weight_grad
    
    def ChainRule_Gradient_nn_i(self,tunable_para,pi_min):
        Tunable      = SX.sym('Tp',1,self.npi)
        Weight       = SX.sym('wp',1,self.npi)
        for k in range(self.npi):
            if k== 2*self.nxi+self.nui:
                Weight[k]= pi_min + (self.p_max - pi_min) * Tunable[k]
            else:
                Weight[k]= self.p_min + (self.p_max - self.p_min) * Tunable[k] # sigmoid boundedness
        dWdT         = jacobian(Weight,Tunable)
        dWdT_fn      = Function('dWdT',[Tunable],[dWdT],['Tp0'],['dWdT_f'])
        weight_grad  = dWdT_fn(Tp0=tunable_para)['dWdT_f'].full()
        return weight_grad
    

    def loss(self,Opt_Sol1_l,Opt_Sol1_c,Opt_Sol2,Ref_xl,ref_xq):
        xl_traj   = Opt_Sol1_l[-1]['xl_traj']
        ul_traj   = Opt_Sol1_l[-1]['ul_traj']
        xc_list   = Opt_Sol1_c[-1]['xc_traj']
        uc_list   = Opt_Sol1_c[-1]['uc_traj']
        scxl_traj = Opt_Sol2[-1]['scxl_traj']
        scul_traj = Opt_Sol2[-1]['scul_traj']
        scxc_traj = Opt_Sol2[-1]['scxc_traj'] # list
        scuc_traj = Opt_Sol2[-1]['scuc_traj'] # list
        loss_track = 0
        loss_resid = 0
        for k in range(self.N):
            xl_k        = np.reshape(xl_traj[k,:],(self.nxl,1))
            ul_k        = np.reshape(ul_traj[k,:],(self.nul,1))
            scxl_k      = np.reshape(scxl_traj[k,:],(self.nxl,1))
            scul_k      = np.reshape(scul_traj[k,:],(self.nul,1))
            refxl_k     = np.reshape(Ref_xl[k*self.nxl:(k+1)*self.nxl],(self.nxl,1))
            error_k     = xl_k - refxl_k # load tracking error
            resid_xk    = xl_k - scxl_k  # load primal state residual
            resid_uk    = ul_k - scul_k  # load primal control residual
            loss_track += error_k.T@error_k # load tracking loss at k
            loss_resid += resid_xk.T@resid_xk + resid_uk.T@resid_uk
            for i in range(self.nq):
                xi_k        = np.reshape(xc_list[i][k,:],(self.nxi,1))
                ui_k        = np.reshape(uc_list[i][k,:],(self.nui,1))
                scxi_k      = np.reshape(scxc_traj[i][k,:],(self.nxi,1))
                scui_k      = np.reshape(scuc_traj[i][k,:],(self.nui,1))
                refxi_k     = ref_xq[i][k*self.nxi:(k+1)*self.nxi]
                di_k        = np.reshape(xi_k[0:3,0],(3,1))
                ti_k        = np.reshape(xi_k[6,0],(1,1))
                xdti_k      = np.vstack((di_k,ti_k))
                refdi_k     = np.reshape(refxi_k[0:3],(3,1))
                refti_k     = np.reshape(refxi_k[6],(1,1))
                refdti_k    = np.vstack((refdi_k,refti_k))
                error_ik    = xdti_k - refdti_k
                resid_xik   = xi_k - scxi_k
                resid_uik   = ui_k - scui_k
                loss_track += error_ik.T@error_ik
                loss_resid += self.w_i_rp*(resid_xik.T@resid_xik + resid_uik.T@resid_uik)
        xl_N        = np.reshape(xl_traj[self.N,:],(self.nxl,1))
        scxl_N      = np.reshape(scxl_traj[self.N,:],(self.nxl,1))
        refxl_N     = np.reshape(Ref_xl[self.N*self.nxl:(self.N+1)*self.nxl],(self.nxl,1))
        error_N     = xl_N - refxl_N
        resid_xN    = xl_N - scxl_N
        loss_track += error_N.T@error_N
        loss_resid += resid_xN.T@resid_xN
        for i in range(self.nq):
            xi_N        = np.reshape(xc_list[i][self.N,:],(self.nxi,1))
            scxi_N      = np.reshape(scxc_traj[i][self.N,:],(self.nxi,1))
            refxi_N     = ref_xq[i][self.N*self.nxi:(self.N+1)*self.nxi]
            di_N        = np.reshape(xi_N[0:3,0],(3,1))
            ti_N        = np.reshape(xi_N[6,0],(1,1))
            xdti_N      = np.vstack((di_N,ti_N))
            refdi_N     = np.reshape(refxi_N[0:3],(3,1))
            refti_N     = np.reshape(refxi_N[6],(1,1))
            refdti_N    = np.vstack((refdi_N,refti_N))
            error_iN    = xdti_N - refdti_N
            resid_xiN   = xi_N - scxi_N
            loss_track += error_iN.T@error_iN
            loss_resid += self.w_i_rp*resid_xiN.T@resid_xiN
        
        loss = self.w_track*loss_track + self.w_rp*loss_resid
        return loss
    

    def ChainRule(self,Opt_Sol1_l,Opt_Sol1_c,Opt_Sol2,Ref_xl,ref_xq,Grad_Out1l,Grad_Out1c,Grad_Out2):
        dltdxl          = jacobian(self.loss_track_l,self.xl)
        dltdxl_fn       = Function('dltdxl',[self.xl,self.xl_ref],[dltdxl],['xl0','refxl0'],['dltdxl_f'])
        dltdxi          = jacobian(self.loss_track_i,self.xi)
        dltdxi_fn       = Function('dltdxi',[self.xi,self.xi_ref],[dltdxi],['xi0','refxi0'],['dltdxi_f'])
        dlrpdxl         = jacobian(self.loss_rpl,self.xl)
        dlrpdxl_fn      = Function('dlrpdxl',[self.xl,self.scxl,self.ul,self.scul],[dlrpdxl],['xl0','scxl0','ul0','scul0'],['dlrpdxl_f'])
        dlrpdul         = jacobian(self.loss_rpl,self.ul)
        dlrpdul_fn      = Function('dlrpdul',[self.xl,self.scxl,self.ul,self.scul],[dlrpdul],['xl0','scxl0','ul0','scul0'],['dlrpdul_f'])
        dlrpdscxl       = jacobian(self.loss_rpl,self.scxl)
        dlrpdscxl_fn    = Function('dlrpdscxl',[self.xl,self.scxl,self.ul,self.scul],[dlrpdscxl],['xl0','scxl0','ul0','scul0'],['dlrpdscxl_f'])
        dlrpdscul       = jacobian(self.loss_rpl,self.scul)
        dlrpdscul_fn    = Function('dlrpdscul',[self.xl,self.scxl,self.ul,self.scul],[dlrpdscul],['xl0','scxl0','ul0','scul0'],['dlrpdscul_f'])
        dlrpdxi         = jacobian(self.loss_rpi,self.xi)
        dlrpdxi_fn      = Function('dlrpdxi',[self.xi,self.scxi,self.ui,self.scui],[dlrpdxi],['xi0','scxi0','ui0','scui0'],['dlrpdxi_f'])
        dlrpdui         = jacobian(self.loss_rpi,self.ui)
        dlrpdui_fn      = Function('dlrpdui',[self.xi,self.scxi,self.ui,self.scui],[dlrpdui],['xi0','scxi0','ui0','scui0'],['dlrpdui_f'])
        dlrpdscxi       = jacobian(self.loss_rpi,self.scxi)
        dlrpdscxi_fn    = Function('dlrpdscxi',[self.xi,self.scxi,self.ui,self.scui],[dlrpdscxi],['xi0','scxi0','ui0','scui0'],['dlrpdscxi_f'])
        dlrpdscui       = jacobian(self.loss_rpi,self.scui)
        dlrpdscui_fn    = Function('dlrpdscui',[self.xi,self.scxi,self.ui,self.scui],[dlrpdscui],['xi0','scxi0','ui0','scui0'],['dlrpdscui_f'])
        dlrpdxlN        = jacobian(self.loss_rpl_N,self.xl)
        dlrpdxlN_fn     = Function('dlrpdxlN',[self.xl,self.scxl],[dlrpdxlN],['xl0','scxl0'],['dlrpdxlN_f'])
        dlrpdscxlN      = jacobian(self.loss_rpl_N,self.scxl)
        dlrpdscxlN_fn   = Function('dlrpdscxlN',[self.xl,self.scxl],[dlrpdscxlN],['xl0','scxl0'],['dlrpdscxlN_f'])
        dlrpdxiN        = jacobian(self.loss_rpi_N,self.xi)
        dlrpdxiN_fn     = Function('dlrpdxiN',[self.xi,self.scxi],[dlrpdxiN],['xi0','scxi0'],['dlrpdxiN_f'])
        dlrpdscxiN      = jacobian(self.loss_rpi_N,self.scxi)
        dlrpdscxiN_fn   = Function('dlrpdscxiN',[self.xi,self.scxi],[dlrpdscxiN],['xi0','scxi0'],['dlrpdscxiN_f'])
        dltdw           = 0
        dlrpdw          = 0
        # load trajectories
        xl_traj         = Opt_Sol1_l[-1]['xl_traj']
        ul_traj         = Opt_Sol1_l[-1]['ul_traj']
        scxl_traj       = Opt_Sol2[-1]['scxl_traj']
        scul_traj       = Opt_Sol2[-1]['scul_traj']
        # load gradient trajectories
        xl_grad         = Grad_Out1l[-1]['xl_grad']
        ul_grad         = Grad_Out1l[-1]['ul_grad']
        scxl_grad       = Grad_Out2[-1]['scxl_grad']
        scul_grad       = Grad_Out2[-1]['scul_grad']
        # cable trajectories
        xc_traj         = Opt_Sol1_c[-1]['xc_traj'] # a list
        uc_traj         = Opt_Sol1_c[-1]['uc_traj'] # a list
        scxc_traj       = Opt_Sol2[-1]['scxc_traj'] # a list
        scuc_traj       = Opt_Sol2[-1]['scuc_traj'] # a list
        # cable gradient trajectories
        grad_outc       = Grad_Out1c[-1] # a list that contains both state and control gradients
        scxc_grad       = Grad_Out2[-1]['scxc_grad']
        scuc_grad       = Grad_Out2[-1]['scuc_grad']
        # loss
        loss   = self.loss(Opt_Sol1_l,Opt_Sol1_c,Opt_Sol2,Ref_xl,ref_xq)
        for k in range(self.N):
            if k==1:
                test = 1
            # gradient of the load tracking errors
            dltdxl_k    = dltdxl_fn(xl0=xl_traj[k,:],refxl0=Ref_xl[k*self.nxl:(k+1)*self.nxl])['dltdxl_f'].full()
            dltldw      = dltdxl_k@xl_grad[k]
            # print('dltldwr1=',dltldw[0,2*self.nxl],'dltldwpi=',dltldw[0,self.n_Pauto-1])
            dltdw      += dltldw
            # gradient of the load primal residuals
            dlrpdxl_k   = dlrpdxl_fn(xl0=xl_traj[k,:],scxl0=scxl_traj[k,:],ul0=ul_traj[k,:],scul0=scul_traj[k,:])['dlrpdxl_f'].full()
            dlrpdscxl_k = dlrpdscxl_fn(xl0=xl_traj[k,:],scxl0=scxl_traj[k,:],ul0=ul_traj[k,:],scul0=scul_traj[k,:])['dlrpdscxl_f'].full()
            dlrpdul_k   = dlrpdul_fn(xl0=xl_traj[k,:],scxl0=scxl_traj[k,:],ul0=ul_traj[k,:],scul0=scul_traj[k,:])['dlrpdul_f'].full()
            dlrpdscul_k = dlrpdscul_fn(xl0=xl_traj[k,:],scxl0=scxl_traj[k,:],ul0=ul_traj[k,:],scul0=scul_traj[k,:])['dlrpdscul_f'].full()
            dlrpdw     += dlrpdxl_k@xl_grad[k] + dlrpdscxl_k@scxl_grad[k] + dlrpdul_k@ul_grad[k] + dlrpdscul_k@scul_grad[k]
            for i in range(self.nq):
                # gradient of the cable tracking errors
                xi_traj     = xc_traj[i]
                ui_traj     = uc_traj[i]
                scxi_traj   = scxc_traj[i]
                scui_traj   = scuc_traj[i]
                refxi_k     = ref_xq[i][k*self.nxi:(k+1)*self.nxi]
                dltdxi_k    = dltdxi_fn(xi0=xi_traj[k,:],refxi0=refxi_k)['dltdxi_f'].full()
                grad_outi   = grad_outc[i]
                xi_grad     = grad_outi['xi_grad']
                dltidw      = dltdxi_k@xi_grad[k]
                # print('dltidwr4=',dltidw[0,2*self.nxl+self.nul+2*self.nxi+self.nui],'dltidwpl=',dltidw[0,2*self.nxl+self.nul],'dltidwpi=',dltidw[0,2*self.nxl+self.nul+2*self.nxi+self.nui+1])
                dltdw      += dltidw
                # gradient of the cable primal residuals
                ui_grad     = grad_outi['ui_grad']
                scxi_grad_k = scxc_grad[k][i*self.nxi:(i+1)*self.nxi,:]
                scui_grad_k = scuc_grad[k][i*self.nui:(i+1)*self.nui,:]
                dlrpdxi_k   = dlrpdxi_fn(xi0=xi_traj[k,:],scxi0=scxi_traj[k,:],ui0=ui_traj[k,:],scui0=scui_traj[k,:])['dlrpdxi_f'].full()
                dlrpdscxi_k = dlrpdscxi_fn(xi0=xi_traj[k,:],scxi0=scxi_traj[k,:],ui0=ui_traj[k,:],scui0=scui_traj[k,:])['dlrpdscxi_f'].full()
                dlrpdui_k   = dlrpdui_fn(xi0=xi_traj[k,:],scxi0=scxi_traj[k,:],ui0=ui_traj[k,:],scui0=scui_traj[k,:])['dlrpdui_f'].full()
                dlrpdscui_k = dlrpdscui_fn(xi0=xi_traj[k,:],scxi0=scxi_traj[k,:],ui0=ui_traj[k,:],scui0=scui_traj[k,:])['dlrpdscui_f'].full()
                dlrpdw     += self.w_i_rp*(dlrpdxi_k@xi_grad[k] + dlrpdscxi_k@scxi_grad_k + dlrpdui_k@ui_grad[k] + dlrpdscui_k@scui_grad_k)
        # terminal gradients
        dltdxl_N    = dltdxl_fn(xl0=xl_traj[self.N,:],refxl0=Ref_xl[self.N*self.nxl:(self.N+1)*self.nxl])['dltdxl_f'].full()
        dltdw      += dltdxl_N@xl_grad[self.N]
        dlrpdxl_N   = dlrpdxlN_fn(xl0=xl_traj[self.N,:],scxl0=scxl_traj[self.N,:])['dlrpdxlN_f'].full()
        dlrpdscxl_N = dlrpdscxlN_fn(xl0=xl_traj[self.N,:],scxl0=scxl_traj[self.N,:])['dlrpdscxlN_f'].full()
        dlrpdw     += dlrpdxl_N@xl_grad[self.N] + dlrpdscxl_N@scxl_grad[self.N]
        for i in range(self.nq):
            xi_traj     = xc_traj[i]
            scxi_traj   = scxc_traj[i]
            refxi_N     = ref_xq[i][self.N*self.nxi:(self.N+1)*self.nxi]
            dltdxi_N    = dltdxi_fn(xi0=xi_traj[self.N,:],refxi0=refxi_N)['dltdxi_f'].full()
            grad_outi   = grad_outc[i]
            xi_grad     = grad_outi['xi_grad']
            dltdw      += dltdxi_N@xi_grad[self.N]
            scxi_grad_N = scxc_grad[self.N][i*self.nxi:(i+1)*self.nxi,:]
            dlrpdxi_N   = dlrpdxiN_fn(xi0=xi_traj[self.N,:],scxi0=scxi_traj[self.N,:])['dlrpdxiN_f'].full()
            dlrpdscxi_N = dlrpdscxiN_fn(xi0=xi_traj[self.N,:],scxi0=scxi_traj[self.N,:])['dlrpdscxiN_f'].full()
            dlrpdw     += self.w_i_rp*(dlrpdxi_N@xi_grad[self.N] + dlrpdscxi_N@scxi_grad_N)
        # total gradient
        dldw        = self.w_track*dltdw + self.w_rp*dlrpdw

        return dldw, loss
  





















    





        

    

                


                    







    


        



    


    

    

    

        
        
            





    
