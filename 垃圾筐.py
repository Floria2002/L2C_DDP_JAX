








# 




    def MPC_Load_DDP_Planning_SubP1(self, ParaL):
        """
        并行版 Subproblem-0（Load）
        """
        # === [修正] Batch Size 应该由输入数据的长度决定，而不是无人机数量 ===
        B   = len(ParaL)           # <--- 改这一行 (原来是 int(self.nq))
        
        N   = int(self.N)
        nx  = 13                   # Load 状态: pl(3)+vl(3)+ql(4)+wl(3)
        nu  = 6                    # Load 控制: Fl(3)+Ml(3)

        # ---------- 1) 逐任务拆包 -> 列表 ----------
        x0_list, u_guess_list = [], []
        weight_list, ref_list = [], []
        scx_seq, scxL_seq, scu_seq, scuL_seq, p1_list = [], [], [], [], []

        for i in range(B):
            Parai   = ParaL[i] # 现在 B=1，这里就不会越界了

            # --- 切片解析 (逻辑与 Cable 相同，但基于 nx=13, nu=6) ---
            # 1. 初始状态
            xi_fb   = Parai[0:nx]
            
            # 2. 参考轨迹 (状态)
            # 长度: nx * (N+2) -> 包含了 ref_0 ... ref_{N+1} ? 通常是 N+1 个点
            # 参照 Cable 代码: Ref_xi 取段 [nx : nx + nx*(N+1)]
            # 注意：原代码注释写 nx*(N+2)，但切片逻辑可能是根据实际数据排布来的。
            # 这里假设 ParaL 的排布结构是 [x0(nx), Ref_x(nx*(N+1)), Ref_u(nu), ADMM_vars..., Weights...]
            # 我们严格对齐 Cable 的切片索引计算方式：
            
            idx_start_ref_x = nx
            idx_end_ref_x   = nx + nx*(N+1) # 长度 nx*(N+1)
            Ref_xi          = Parai[idx_start_ref_x : idx_end_ref_x]
            
            # 3. 参考控制 (单步/初始猜测用)
            idx_start_ref_u = idx_end_ref_x
            idx_end_ref_u   = idx_start_ref_u + nu # 长度 nu
            Ref_ui          = Parai[idx_start_ref_u : idx_end_ref_u]

            # 4. ADMM 变量 (sc_x, sc_xL, sc_u, sc_uL)
            # sc_x: [N+1, nx]
            n_scxi_start = idx_end_ref_u
            scxi         = Parai[n_scxi_start : n_scxi_start + nx*(N+1)]
            
            # sc_xL: [N+1, nx]
            n_scxI_start = n_scxi_start + nx*(N+1)
            scxI         = Parai[n_scxI_start : n_scxI_start + nx*(N+1)]
            
            # sc_u: [N, nu]
            n_scui_start = n_scxI_start + nx*(N+1)
            scui         = Parai[n_scui_start : n_scui_start + nu*N]
            
            # sc_uL: [N, nu]
            n_scuI_start = n_scui_start + nu*N
            scuI         = Parai[n_scuI_start : n_scuI_start + nu*N]
            
            # 5. 权重
            n_weig_start = n_scuI_start + nu*N
            # 假设权重部分长度为 self.npi (或者手动计算 2*nx + nu + 1)
            weight2      = Parai[n_weig_start : n_weig_start + getattr(self, 'npi', 2*nx+nu+1)]

            # --- 数据处理与列表添加 ---
            
            # 初始状态
            x0_list.append(np.asarray(xi_fb, dtype=np.float32).reshape(nx,))

            # 控制初值：如果有 ADMM 历史解 scui 且长度对，就用 scui；否则用 Ref_ui 复制
            u0 = np.asarray(scui, dtype=np.float32).reshape(N, nu) if len(scui) == N*nu \
                else np.tile(np.asarray(Ref_ui, dtype=np.float32).reshape(1, nu), (N, 1))
            u_guess_list.append(u0)

            # 参考轨迹解析
            xref_all = np.asarray(Ref_xi, dtype=np.float32).reshape(N+1, nx)
            x_ref    = xref_all[0]   # 广播用或首个参考
            x_ref_T  = xref_all[-1]  # 终端参考

            # 权重解析
            w2 = np.asarray(weight2, dtype=np.float32)
            # w2 结构: [Q(nx), Qf(nx), R(nu), p1(1)]
            Q  = np.diag(np.maximum(w2[0:nx],            1e-8))
            Qf = np.diag(np.maximum(w2[nx:2*nx],        1e-8))
            R  = np.diag(np.maximum(w2[2*nx:2*nx+nu],   1e-8))
            p1_val = float(w2[-1])

            weight_list.append(dict(Q=Q, R=R, Qf=Qf))
            ref_list.append(dict(x_ref=x_ref, x_ref_T=x_ref_T))
            
            # ADMM 序列添加
            scx_seq.append(np.asarray(scxi, dtype=np.float32).reshape(N+1, nx))
            scxL_seq.append(np.asarray(scxI, dtype=np.float32).reshape(N+1, nx))
            scu_seq.append(np.asarray(scui, dtype=np.float32).reshape(N,   nu))
            scuL_seq.append(np.asarray(scuI, dtype=np.float32).reshape(N,   nu))
            
            # p1 只添加一次 (每机一个 p1)
            p1_list.append(p1_val)

        # ---------- 2) 打包成 batch (PyTree) ----------
        def _stack_list(lst):
            return jnp.stack([jnp.asarray(x, dtype=jnp.float32) for x in lst], axis=0)

        x0_b     = _stack_list(x0_list)       # [B, 13]
        u_init_b = _stack_list(u_guess_list)  # [B, N, 6]

        params_b = dict(
            # --- 动力学物理量 (Load) ---
            dt = jnp.ones((B,), dtype=jnp.float32) * jnp.float32(getattr(self, 'dt', 0.02)),
            # 负载质量 (ml)
            ml = jnp.ones((B,), dtype=jnp.float32) * jnp.float32(getattr(self, 'ml', 1.0)), 
            # 负载惯量 (Jl) - [B, 3, 3]
            Jl = _stack_list([getattr(self, 'Jl', np.eye(3, dtype=np.float32)) for _ in range(B)]), 
            # 质心位置 (rg) - [B, 3]
            rg = _stack_list([getattr(self, 'rg', np.zeros(3, dtype=np.float32)) for _ in range(B)]),
            # 重力
            g  = jnp.ones((B,), dtype=jnp.float32) * jnp.float32(9.81),

            # --- 代价所需 ---
            Q   = _stack_list([w['Q'] for w in weight_list]),    # [B, 13, 13]
            R   = _stack_list([w['R'] for w in weight_list]),    # [B, 6, 6]
            Qf  = _stack_list([w['Qf'] for w in weight_list]),   # [B, 13, 13]
            x_ref   = _stack_list([r['x_ref']   for r in ref_list]),   # [B, 13]
            x_ref_T = _stack_list([r['x_ref_T'] for r in ref_list]),   # [B, 13]

            # --- ADMM 软约束 ---
            p1   = jnp.asarray(p1_list, dtype=jnp.float32),      # [B]
            sc_x = _stack_list(scx_seq),    # [B, N+1, 13]
            sc_xL= _stack_list(scxL_seq),   # [B, N+1, 13]
            sc_u = _stack_list(scu_seq),    # [B, N,  6]
            sc_uL= _stack_list(scuL_seq),   # [B, N,  6]
        )

        # ---------- 3) iLQR 配置与调用 ----------
        # 使用与 Cable 类似的配置，参数可按需调整
        cfg = ILQRConfig(max_iters=5, tol_g_norm=1e-3, reg_init=1e-6, reg_mult_inc=2.0, reg_mult_dec=0.5)

        results = ilqr_ddp_batched(
            x0_b        = x0_b,
            u_init_b    = u_init_b,
            params_b    = params_b,
            # 调用 Load 专用的动力学与代价函数
            dynamics_fn = lambda x,u,p: self.jax_load_dynamics(x,u,p), 
            cost_fn     = lambda x,u,p: self.jax_load_stage_cost(x,u,p),
            term_cost_fn= lambda x,p:   self.jax_load_terminal_cost(x,p),
            cfg         = cfg,
        )

        xs_b = jax.device_get(results.xs)   # [B, N+1, 13]
        us_b = jax.device_get(results.us)   # [B, N,  6]

        # ---------- 4) 结果还原 ----------
        xl_traj = [xs_b[i] for i in range(B)]
        ul_traj = [us_b[i] for i in range(B)]
        opt_soll = {"xl_traj": xl_traj, "ul_traj": ul_traj}
        OPt_sol_l = []  # 预留扩展
        
        return opt_soll, OPt_sol_l

    def jax_load_stage_cost(self, x: jnp.ndarray, u: jnp.ndarray, p: dict) -> jnp.ndarray:
        """
        Load 阶段代价函数 (Subproblem-0)
        对应 CasADi 中的 Jl_k
        """
        # 1. 解析参数
        Q   = p['Q']        # [13, 13]
        R   = p['R']        # [6, 6]
        xr  = p['x_ref']    # [13] 目标状态 (Inertial Frame)
        ur  = p.get('u_ref', jnp.zeros_like(u)) # [6] 目标控制 (CasADi逻辑中有 ctrl_error)

        # 2. 状态解包 (x 是动力学积分出来的状态)
        pl = x[0:3]         # {I}
        vl = x[3:6]         # {Bl} (Body Frame)
        ql = x[6:10]        # Quaternion
        wl = x[10:13]       # {Bl}

        # 3. 旋转矩阵 Rl ({Bl} -> {I})
        q0, q1, q2, q3 = ql
        Rl = jnp.array([
            [2*(q0*q0+q1*q1)-1,   2*(q1*q2 - q0*q3),   2*(q0*q2 + q1*q3)],
            [2*(q0*q3 + q1*q2),   2*(q0*q0+q2*q2)-1,   2*(q2*q3 - q0*q1)],
            [2*(q1*q3 - q0*q2),   2*(q0*q1 + q2*q3),   2*(q0*q0+q3*q3)-1]
        ], dtype=jnp.float32)

        # 4. 构造用于对比的有效状态 (Effective State in Inertial Frame)
        # 将体坐标系速度 vl 转为 惯性系速度 v_I
        v_I = Rl @ vl
        x_eff = jnp.concatenate([pl, v_I, ql, wl], axis=0)

        # 5. 计算跟踪误差
        track_error = x_eff - xr
        ctrl_error  = u - ur

        # 6. 基础二次型代价 (Tracking Cost)
        cost = 0.5 * (track_error @ (Q @ track_error) + ctrl_error @ (R @ ctrl_error))

        # 7. ADMM 软约束 (Path Cost / Consensus)
        # 对应 CasADi: p/2 * resid_xl.T @ resid_xl
        if ('p1' in p) and ('sc_x' in p) and ('sc_xL' in p):
            p1 = p['p1']
            # 处理 batch/sequence 维度，取当前时刻数据
            scx  = p['sc_x'][0]  if p['sc_x'].ndim  > 1 else p['sc_x']
            scxL = p['sc_xL'][0] if p['sc_xL'].ndim > 1 else p['sc_xL']
            
            # 构造 ADMM 目标: target = z - u/rho
            x_target = scx - scxL / p1
            
            # 计算残差 (使用转换后的全局状态 x_eff 进行一致性约束)
            cost = cost + 0.5 * p1 * jnp.sum((x_eff - x_target)**2)

        # 对应 CasADi: p/2 * resid_ul.T @ resid_ul
        if ('p1' in p) and ('sc_u' in p) and ('sc_uL' in p):
            p1 = p['p1']
            scu  = p['sc_u'][0]  if p['sc_u'].ndim  > 1 else p['sc_u']
            scuL = p['sc_uL'][0] if p['sc_uL'].ndim > 1 else p['sc_uL']
            
            u_target = scu - scuL / p1
            cost = cost + 0.5 * p1 * jnp.sum((u - u_target)**2)

        return cost.astype(jnp.float32)


    def jax_load_terminal_cost(self, x: jnp.ndarray, p: dict) -> jnp.ndarray:
        """
        Load 终端代价函数 (Subproblem-0)
        对应 CasADi 中的 Jl_N
        """
        # 1. 解析参数
        Qf  = p['Qf']       # [13, 13]
        xrT = p['x_ref_T']  # [13]

        # 2. 状态解包
        pl = x[0:3]
        vl = x[3:6]         # {Bl}
        ql = x[6:10]
        wl = x[10:13]

        # 3. 旋转矩阵 Rl
        q0, q1, q2, q3 = ql
        Rl = jnp.array([
            [2*(q0*q0+q1*q1)-1,   2*(q1*q2 - q0*q3),   2*(q0*q2 + q1*q3)],
            [2*(q0*q3 + q1*q2),   2*(q0*q0+q2*q2)-1,   2*(q2*q3 - q0*q1)],
            [2*(q1*q3 - q0*q2),   2*(q0*q1 + q2*q3),   2*(q0*q0+q3*q3)-1]
        ], dtype=jnp.float32)

        # 4. 构造有效状态
        v_I = Rl @ vl
        x_eff_T = jnp.concatenate([pl, v_I, ql, wl], axis=0)

        # 5. 终端跟踪误差
        track_error_T = x_eff_T - xrT

        # 6. 基础终端代价
        cost = 0.5 * (track_error_T @ (Qf @ track_error_T))

        # 7. ADMM 终端软约束
        if ('p1' in p) and ('sc_x' in p) and ('sc_xL' in p):
            p1 = p['p1']
            # 取序列最后一个点
            scx  = p['sc_x'][-1]  if p['sc_x'].ndim  > 1 else p['sc_x']
            scxL = p['sc_xL'][-1] if p['sc_xL'].ndim > 1 else p['sc_xL']
            
            x_target = scx - scxL / p1
            cost = cost + 0.5 * p1 * jnp.sum((x_eff_T - x_target)**2)

        return cost.astype(jnp.float32)
