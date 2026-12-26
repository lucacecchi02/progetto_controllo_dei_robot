import numpy as np
import matplotlib.pyplot as plt
import roboticstoolbox as rtb
from spatialmath import SE3

# ==============================================================================
# 0. FUNZIONI CINEMATICHE CUSTOM
# ==============================================================================
ABB_LINKS = [
    {'d': 0.290, 'a': 0.0,   'alpha': -np.pi/2},
    {'d': 0.0,   'a': 0.270, 'alpha': 0.0},
    {'d': 0.0,   'a': 0.070, 'alpha': -np.pi/2},
    {'d': 0.302, 'a': 0.0,   'alpha': np.pi/2},
    {'d': 0.0,   'a': 0.0,   'alpha': -np.pi/2},
    {'d': 0.072, 'a': 0.0,   'alpha': 0.0}
]

def dh_matrix(q, d, a, alpha):
    return np.array([
        [np.cos(q), -np.sin(q)*np.cos(alpha),  np.sin(q)*np.sin(alpha), a*np.cos(q)],
        [np.sin(q),  np.cos(q)*np.cos(alpha), -np.cos(q)*np.sin(alpha), a*np.sin(q)],
        [0,          np.sin(alpha),            np.cos(alpha),           d],
        [0,          0,                        0,                       1]
    ])

def forward_kinematics_chain(q):
    T = np.eye(4)
    points = [np.zeros(3)]
    z_axes = [np.array([0,0,1])]
    for i in range(6):
        L = ABB_LINKS[i]
        Ti = dh_matrix(q[i], L['d'], L['a'], L['alpha'])
        T = T @ Ti
        points.append(T[:3, 3])
        z_axes.append(T[:3, 2])
    return points, z_axes, T

def differential_kinematics(q):
    points, z_axes, T_ee = forward_kinematics_chain(q)
    p_e = T_ee[:3, 3]
    J = np.zeros((6, 6))
    for i in range(6):
        J[0:3, i] = np.cross(z_axes[i], (p_e - points[i]))
        J[3:6, i] = z_axes[i]
    return J

def damped_pinv(J):
    rows, cols = J.shape
    det_val = np.linalg.det(J @ J.T)
    w = np.sqrt(np.abs(det_val))
    epsilon, mu_max = 0.005, 0.1
    mu = 0.0 if w >= epsilon else mu_max * (1 - (w / epsilon))**2
    I = np.eye(rows)
    try:
        inv_term = np.linalg.inv(J @ J.T + mu * I)
    except np.linalg.LinAlgError:
        inv_term = np.linalg.inv(J @ J.T + (mu + 1e-6) * I)
    return J.T @ inv_term

# ==============================================================================
# 1. FUNZIONI DEL CLIK 2° ORDINE (LA TRAIETTORIA)
# ==============================================================================
def desired_trajectory(s, center, s_dot=0.0, s_ddot=0.0):
    x_d, dx_d, ddx_d = np.zeros(3), np.zeros(6), np.zeros(6)
    cx, cy, cz = center[0], center[1], center[2]
    
    Ax, Ay, Az = 0.08, 0.15, 0.10
    wx, wy, wz = 1 * 2 * np.pi, 2 * 2 * np.pi, 3 * 2 * np.pi

    x_d[0] = cx + Ax * np.sin(wx * s)
    x_d[1] = cy + Ay * np.sin(wy * s + np.pi/2)
    x_d[2] = cz + Az * np.cos(wz * s)

    dx_d[0] = Ax * wx * np.cos(wx * s) * s_dot
    dx_d[1] = Ay * wy * np.cos(wy * s + np.pi/2) * s_dot
    dx_d[2] = -Az * wz * np.sin(wz * s) * s_dot

    ddx_d[0] = -Ax * (wx**2) * np.sin(wx * s) * (s_dot**2) + Ax * wx * np.cos(wx * s) * s_ddot
    ddx_d[1] = -Ay * (wy**2) * np.sin(wy * s + np.pi/2) * (s_dot**2) + Ay * wy * np.cos(wy * s + np.pi/2) * s_ddot
    ddx_d[2] = -Az * (wz**2) * np.cos(wz * s) * (s_dot**2) - Az * wz * np.sin(wz * s) * s_ddot

    ampiezza_tilt = np.deg2rad(22.0)
    angolo_y = ampiezza_tilt * np.sin(wx * s)
    vel_angolare_y = ampiezza_tilt * wx * np.cos(wx * s) * s_dot

    dx_d[3], dx_d[4], dx_d[5] = 0.0, vel_angolare_y, 0.0
    ddx_d[3] = 0.0
    ddx_d[4] = -ampiezza_tilt * (wx**2) * np.sin(wx * s) * (s_dot**2) + ampiezza_tilt * wx * np.cos(wx * s) * s_ddot
    ddx_d[5] = 0.0

    R_tilt_y = np.array([
        [ np.cos(angolo_y), 0.0, np.sin(angolo_y)],
        [ 0.0,              1.0, 0.0             ],
        [-np.sin(angolo_y), 0.0, np.cos(angolo_y)]
    ])
    Rd_target = R_tilt_y @ SE3.Ry(np.pi/2).R

    return x_d, dx_d, ddx_d, Rd_target

Kp_kin = np.eye(6) * 400.0
Kd_kin = np.eye(6) * 40.0

def control_law_clik(q, dq, x_d, dx_d, ddx_d, Rd_target, J_prev, dt):
    points, z_axes, T_curr = forward_kinematics_chain(q)
    x_curr = T_curr[:3, 3]
    Rc = T_curr[:3, :3]
    J = differential_kinematics(q)

    v_curr = J @ dq
    de = dx_d - v_curr

    e_pos = x_d - x_curr
    e_ori = 0.5 * (np.cross(Rc[:,0], Rd_target[:,0]) + np.cross(Rc[:,1], Rd_target[:,1]) + np.cross(Rc[:,2], Rd_target[:,2]))
    e = np.concatenate([e_pos, e_ori])

    a_cmd = ddx_d + Kd_kin @ de + Kp_kin @ e
    
    J_dot = (J - J_prev) / dt
    
    Js = damped_pinv(J)
    ddq = Js @ (a_cmd - J_dot @ dq)

    return ddq, e, J

# ==============================================================================
# 2. PARAMETRI DEL CONTROLLORE DINAMICO ROBUSTO
# ==============================================================================
MODEL_ACCURACY = 0.15     
PAYLOAD_ACCURACY = 0.15    
KP_DYN = 400.0
KD_DYN = 40.0
dt = 0.001

def robust_controller(q, dq, qd, dqd, ddqd, robot_model):
    e = qd - q
    de = dqd - dq
    v = ddqd + KD_DYN * de + KP_DYN * e
    tau = robot_model.rne(q, dq, v)
    return np.clip(tau, -250, 250)

if __name__ == "__main__":
    print("Inizializzazione modelli dinamici...")
    links_params = [
        dict(d=0.290, a=0, alpha=-np.pi/2, m=3.067, r=[9.77e-05, -0.00012, 0.238], I=[0.0142, 0.0144, 0.0104]),
        dict(d=0, a=0.270, alpha=0, m=3.909, r=[0.00078, -0.0021, 0.101], I=[0.0603, 0.0415, 0.0259]),
        dict(d=0, a=0.070, alpha=-np.pi/2, m=2.944, r=[0.0228, 0.00106, 0.0579], I=[0.0083, 0.0167, 0.0126]),
        dict(d=0.302, a=0, alpha=np.pi/2, m=1.328, r=[0.2247, 0.0001, 0.0004], I=[0.0028, 0.0058, 0.0057]),
        dict(d=0, a=0, alpha=-np.pi/2, m=0.546, r=[-0.00109, 3.7e-05, 0.062], I=[0.0004, 0.0004, 0.0003]),
        dict(d=0.072, a=0, alpha=0, m=0.137, r=[-0.00706, -0.00017, -1.32e-06], I=[0.001, 0.001, 0.001])
    ]
    robot_real = rtb.DHRobot([rtb.RevoluteDH(**p) for p in links_params])
    links_model = []
    for p in links_params:
        p_bad = p.copy(); p_bad['m'] *= MODEL_ACCURACY; p_bad['I'] = [val * MODEL_ACCURACY for val in p_bad['I']]
        links_model.append(rtb.RevoluteDH(**p_bad))
    robot_model = rtb.DHRobot(links_model)

    massa_payload_vera = 2.5
    centro_massa_payload = [0.02, -0.03, 0.05]
    robot_real.payload(massa_payload_vera, centro_massa_payload)
    I_intrinseca_vera = np.diag([0.05, 0.06, 0.05])
    robot_real.links[5].I = robot_real.links[5].I + I_intrinseca_vera

    massa_sbagliata = massa_payload_vera * PAYLOAD_ACCURACY
    robot_model.payload(massa_sbagliata, centro_massa_payload)
    I_intrinseca_sbagliata = I_intrinseca_vera * PAYLOAD_ACCURACY
    robot_model.links[5].I = robot_model.links[5].I + I_intrinseca_sbagliata

    # ==========================================================================
    # CASCATA: GENERAZIONE CINEMATICA (SOLO LISSAJOUS)
    # ==========================================================================
    print("Pre-calcolo traiettoria giunti (CLIK 2° Ordine - Newton Numerico)...")
    
    T_liss = 20.0
    steps_liss = int(T_liss / dt)
    t_liss_vec = np.linspace(0, T_liss, steps_liss)
    
    centro_operativo = np.array([0.38, 0.0, 0.35])
    
    # 1. Trovo il punto di partenza sulla curva
    x_inizio_liss, _, _, R_inizio_liss = desired_trajectory(0.0, centro_operativo, 0.0, 0.0)
    q_home = np.array([0, -0.5, 0.5, 0, 0.5, 0])
    
    T_start_liss = SE3.Rt(R_inizio_liss, x_inizio_liss)
    sol_start = robot_real.ikine_LM(T_start_liss, q0=q_home)
    q_start_liss = sol_start.q.flatten()
    q_start_liss = np.unwrap(np.vstack([q_home, q_start_liss]), axis=0)[1]

    # 2. Genero s(t) morbido
    s_traj = rtb.jtraj(np.array([0.0]), np.array([1.0]), t_liss_vec)
    s_vec = s_traj.q.flatten()
    s_dot_vec = s_traj.qd.flatten()
    s_ddot_vec = s_traj.qdd.flatten()

    Q_ref   = np.zeros((steps_liss, 6))
    Qd_ref  = np.zeros((steps_liss, 6))
    Qdd_ref = np.zeros((steps_liss, 6))

    q_curr = q_start_liss.copy()
    dq_curr = np.zeros(6)
    J_prev = differential_kinematics(q_curr)

    # 3. Inseguimento CLIK
    for i in range(steps_liss):

        Q_ref[i] = q_curr.copy()
        Qd_ref[i] = dq_curr.copy()
        
        s_corr, s_dot_corr, s_ddot_corr = s_vec[i], s_dot_vec[i], s_ddot_vec[i]
        x_d, dx_d, ddx_d, Rd_target = desired_trajectory(s_corr, centro_operativo, s_dot_corr, s_ddot_corr)

        ddq, e_curr, J_curr = control_law_clik(q_curr, dq_curr, x_d, dx_d, ddx_d, Rd_target, J_prev, dt)
        J_prev = J_curr

        Qdd_ref[i] = ddq.copy()

        ddq = np.clip(ddq, -100.0, 100.0)
        dq_curr = dq_curr + ddq * dt
        dq_curr = np.clip(dq_curr, -15.0, 15.0)
        q_curr = q_curr + dq_curr * dt


    # Forza a zero le velocità per precisione numerica
    Qd_ref[0], Qd_ref[-1] = np.zeros(6), np.zeros(6)
    Qdd_ref[0], Qdd_ref[-1] = np.zeros(6), np.zeros(6)

    # --- CALCOLO DEI LIMITI DI STABILITÀ (ALFA) ---
    print("Calcolo dei bound di Lyapunov (Lente di stabilità)...")
    norm_M_tilde_max = 0.0; norm_delta_G_max = 0.0
    
    max_dqd = np.max(np.linalg.norm(Qd_ref, axis=1)); max_ddqd = np.max(np.linalg.norm(Qdd_ref, axis=1))

    for qi in Q_ref[::100]:
        M = robot_real.inertia(qi); Mc = robot_model.inertia(qi); M_inv = np.linalg.inv(M)
        norm_M_tilde_max = max(norm_M_tilde_max, np.linalg.norm(np.eye(6) - M_inv @ Mc, ord=2))
        norm_delta_G_max = max(norm_delta_G_max, np.linalg.norm(M_inv @ (robot_real.gravload(qi) - robot_model.gravload(qi))))

    k_ce = 0.5
    alpha_1 = norm_M_tilde_max * max_ddqd + norm_delta_G_max + k_ce * (max_dqd**2)
    alpha_2 = norm_M_tilde_max * KP_DYN
    alpha_3 = norm_M_tilde_max * KD_DYN + 2 * k_ce * max_dqd
    alpha_4 = k_ce
    beta_1 = 1.0 / KP_DYN; beta_2 = 1.0 / KD_DYN
    denominatore_y = 1.0 - (beta_1 * alpha_2)

    # ==========================================================================
    # 3. CASCATA: SIMULAZIONE DINAMICA ROBUSTA
    # ==========================================================================
    print("Avvio simulazione dinamica completa...")
    
    # IL ROBOT PARTE GIA' SULLA CURVA!
    q = q_start_liss.copy()
    dq = np.zeros(6)

    norm_e_hist, norm_de_hist = [], []
    err_trk_hist, err_dls_hist, err_tot_hist = [], [], []
    err_ori_trk_hist, err_ori_dls_hist, err_ori_tot_hist = [], [], []

    for i in range(steps_liss):
        # 1. CT controlla l'errore
        tau = robust_controller(q, dq, Q_ref[i], Qd_ref[i], Qdd_ref[i], robot_model)
        
        # 2. Il robot reale si muove
        ddq = robot_real.accel(q, dq, tau)
        dq += ddq * dt
        q += dq * dt

        # Salvataggio Dati
        if i % 10 == 0:
            norm_e_hist.append(np.linalg.norm(Q_ref[i] - q))
            norm_de_hist.append(np.linalg.norm(Qd_ref[i] - dq))

            _, _, T_curr = forward_kinematics_chain(q)
            _, _, T_dls = forward_kinematics_chain(Q_ref[i])

            p_real = T_curr[:3, 3]
            p_dls = T_dls[:3, 3]
            
            s = s_vec[i]
            p_teo = np.array([
                centro_operativo[0] + 0.08 * np.sin(1 * 2 * np.pi * s),
                centro_operativo[1] + 0.15 * np.sin(2 * 2 * np.pi * s + np.pi/2),
                centro_operativo[2] + 0.10 * np.cos(3 * 2 * np.pi * s)
            ])

            err_trk_hist.append(np.linalg.norm(p_dls - p_real) * 1000.0)
            err_dls_hist.append(np.linalg.norm(p_dls - p_teo) * 1000.0)
            err_tot_hist.append(np.linalg.norm(p_real - p_teo) * 1000.0)

            R_real = T_curr[:3, :3]
            R_dls = T_dls[:3, :3]
            
            angolo_y = np.deg2rad(22.0) * np.sin(1 * 2 * np.pi * s)
            R_tilt_y = np.array([[np.cos(angolo_y), 0.0, np.sin(angolo_y)], [0.0, 1.0, 0.0], [-np.sin(angolo_y), 0.0, np.cos(angolo_y)]])
            R_teo = R_tilt_y @ SE3.Ry(np.pi/2).R

            e_ori_trk = 0.5 * (np.cross(R_real[:,0], R_dls[:,0]) + np.cross(R_real[:,1], R_dls[:,1]) + np.cross(R_real[:,2], R_dls[:,2]))
            e_ori_dls = 0.5 * (np.cross(R_dls[:,0], R_teo[:,0]) + np.cross(R_dls[:,1], R_teo[:,1]) + np.cross(R_dls[:,2], R_teo[:,2]))
            e_ori_tot = 0.5 * (np.cross(R_real[:,0], R_teo[:,0]) + np.cross(R_real[:,1], R_teo[:,1]) + np.cross(R_real[:,2], R_teo[:,2]))

            err_ori_trk_hist.append(np.linalg.norm(e_ori_trk))
            err_ori_dls_hist.append(np.linalg.norm(e_ori_dls))
            err_ori_tot_hist.append(np.linalg.norm(e_ori_tot))

    t_hist = t_liss_vec[::10]

    # ==============================================================================
    # PLOTTING DELLO SPAZIO DELLE FASI
    # ==============================================================================
    print("Generazione grafico lineare...")
    plt.figure(figsize=(10, 10))
    de_ax = np.linspace(0, 50, 5000)

    y_para_up = (beta_1 * alpha_1 + beta_1 * alpha_3 * de_ax + beta_1 * alpha_4 * de_ax**2) / denominatore_y
    y_para_right = (de_ax - beta_2 * alpha_1 - beta_2 * alpha_3 * de_ax - beta_2 * alpha_4 * de_ax**2) / (beta_2 * alpha_2)

    plt.plot(de_ax, y_para_up, 'r--', lw=3, label='Confine Teorico Superiore')
    plt.plot(de_ax, y_para_right, 'r-.', lw=3, label='Confine Teorico Inferiore')
    
    plt.plot(norm_de_hist, norm_e_hist, 'b-', lw=3, label='Traiettoria Reale (Lissajous)')
    plt.plot(norm_de_hist[0], norm_e_hist[0], 'go', ms=12, label='Start Inseguimento')

    plt.title(f"Piano delle Fasi Rigoroso: Lente di Stabilità (UUB)\n(Braccio ABB: {MODEL_ACCURACY*100}%), Payload Stimato: {PAYLOAD_ACCURACY*100}%)", fontsize=14)
    plt.xlabel(r"$||\dot{e}||$ (Errore Velocità)")
    plt.ylabel(r"$||e||$ (Errore Posizione)")
    plt.grid(True, linestyle=':')
    plt.legend()

    LIMITE_X = 4
    LIMITE_Y = 0.4
    plt.xlim(0, LIMITE_X)
    plt.ylim(0, LIMITE_Y)
    plt.show()

    # ==============================================================================
    # PLOTTING ERRORI
    # ==============================================================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

    ax1.plot(t_hist, err_tot_hist, 'b-', lw=2.5, label='Errore Totale (Realtà vs Teoria)')
    ax1.plot(t_hist, err_dls_hist, 'r--', lw=2.5, label='Deviazione Algoritmica (CLIK)')
    ax1.plot(t_hist, err_trk_hist, 'k-', lw=1.5, label='Errore Tracking Dinamico (CT)')
    ax1.set_title(f"Scomposizione Errore Globale (Accuratezza Modello: {MODEL_ACCURACY*100}%)", fontsize=14)
    ax1.set_ylabel("Errore Posizione [mm]")
    ax1.legend()
    ax1.grid(True, linestyle=':')

    ax2.plot(t_hist, err_ori_tot_hist, 'b-', lw=2.5, label='Errore Totale')
    ax2.plot(t_hist, err_ori_dls_hist, 'r--', lw=2.5, label='Deviazione Algoritmica (CLIK)')
    ax2.plot(t_hist, err_ori_trk_hist, 'k-', lw=1.5, label='Errore Tracking Dinamico (CT)')
    ax2.set_xlabel("Tempo [s]")
    ax2.set_ylabel("Errore Orientamento (Norma)")
    ax2.legend()
    ax2.grid(True, linestyle=':')

    plt.tight_layout()
    plt.show()