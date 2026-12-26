import numpy as np
import matplotlib.pyplot as plt
import roboticstoolbox as rtb
from spatialmath import SE3
from matplotlib.animation import FuncAnimation
import imageio_ffmpeg

# Lasciamo che sia il pacchetto a fornire il percorso esatto a Matplotlib
plt.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
# Aumentiamo limite memoria per video lunghi
plt.rcParams['animation.embed_limit'] = 100.0

# --- SELETTORE CONTROLLORE ---
CONTROL = 'LI_SLOTINE'  # 'LI_SLOTINE' o 'BACKSTEPPING'

# ==============================================================================
# 1. FUNZIONI MATEMATICHE DI SUPPORTO E DLS
# ==============================================================================
def skew(v):
    return np.array([
        [ 0,    -v[2],  v[1]],
        [ v[2],  0,    -v[0]],
        [-v[1],  v[0],  0   ]
    ])

def inertia_matrix(v):
    return np.array([
        [v[0], 0,    0,    v[1], v[2], 0   ],
        [0,    v[1], 0,    v[0], 0,    v[2]],
        [0,    0,    v[2], 0,    v[0], v[1]]
    ])

def get_payload_regressor(robot, q, dq, dq_r, ddq_r):
    T = robot.fkine(q)
    R = T.R
    J0 = robot.jacob0(q)

    dt_eps = 1e-4
    q_next = q + dq * dt_eps
    J0_next = robot.jacob0(q_next)
    J0_dot = (J0_next - J0) / dt_eps

    g0 = np.array([0, 0, -9.81])
    w0_r = J0[3:6, :] @ dq_r
    alpha0_r = J0[3:6, :] @ ddq_r + J0_dot[3:6, :] @ dq_r
    a0_r = J0[0:3, :] @ ddq_r + J0_dot[0:3, :] @ dq_r - g0

    w_e = R.T @ w0_r
    alpha_e = R.T @ alpha0_r
    a_e = R.T @ a0_r

    X_cart = np.zeros((6, 10))
    X_cart[0:3, 0] = a_e
    S_w = skew(w_e)
    S_alpha = skew(alpha_e)
    X_cart[0:3, 1:4] = S_alpha + S_w @ S_w
    X_cart[3:6, 1:4] = -skew(a_e)

    P_alpha = inertia_matrix(alpha_e)
    P_w = inertia_matrix(w_e)
    X_cart[3:6, 4:10] = P_alpha + S_w @ P_w

    Je = robot.jacobe(q)
    return Je.T @ X_cart

def damped_pinv(J):
    rows, cols = J.shape
    det_val = np.linalg.det(J @ J.T)
    w = np.sqrt(np.abs(det_val))

    # Parametri DLS
    epsilon = 0.005
    mu_max  = 0.1

    if w >= epsilon:
        mu = 0.0
    else:
        mu = mu_max * (1 - (w / epsilon))**2

    I = np.eye(rows)
    try:
        inv_term = np.linalg.inv(J @ J.T + mu * I)
    except np.linalg.LinAlgError:
        inv_term = np.linalg.inv(J @ J.T + (mu + 1e-6) * I)
    return J.T @ inv_term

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
        p_i = points[i]
        z_i = z_axes[i]
        J[0:3, i] = np.cross(z_i, (p_e - p_i))
        J[3:6, i] = z_i
    return J

# ==============================================================================
# 2. SETUP ROBOT (REALTÀ VS CONTROLLORE)
# ==============================================================================
L_real = [
    rtb.RevoluteDH(d=0.290, a=0, alpha=-np.pi/2, m=3.067, r=[9.77e-05, -0.00012, 0.238], I=[0.0142, 0.0144, 0.0104]),
    rtb.RevoluteDH(d=0, a=0.270, alpha=0, m=3.909, r=[0.00078, -0.0021, 0.101], I=[0.0603, 0.0415, 0.0259]),
    rtb.RevoluteDH(d=0, a=0.070, alpha=-np.pi/2, m=2.944, r=[0.0228, 0.00106, 0.0579], I=[0.0083, 0.0167, 0.0126]),
    rtb.RevoluteDH(d=0.302, a=0, alpha=np.pi/2, m=1.328, r=[0.2247, 0.0001, 0.0004], I=[0.0028, 0.0058, 0.0057]),
    rtb.RevoluteDH(d=0, a=0, alpha=-np.pi/2, m=0.546, r=[-0.00109, 3.7e-05, 0.062], I=[0.0004, 0.0004, 0.0003]),
    rtb.RevoluteDH(d=0.072, a=0, alpha=0, m=0.137, r=[-0.00706, -0.00017, -1.32e-06], I=[0.001, 0.001, 0.001])
]

robot_real = rtb.DHRobot(L_real, name="ABB IRB 120 (Reale)")
robot_ctrl = rtb.DHRobot([l.copy() for l in L_real], name="ABB IRB 120 (Modello)")

massa_vera = 2.5
sbalzo_x_vero = 0.02
sbalzo_y_vero = -0.03
sbalzo_z_vero = 0.05
robot_real.payload(0.0, [0, 0, 0])
robot_ctrl.payload(0.0, [0, 0, 0])

# Inerzie vere per il Caso 3
Ixx_vero = 0.05
Iyy_vero = 0.06
Izz_vero = 0.05

# CALCOLO TARGET REALI AL SENSORE (TEOREMA DI STEINER)
Ixx_target = Ixx_vero + massa_vera * (sbalzo_y_vero**2 + sbalzo_z_vero**2)
Iyy_target = Iyy_vero + massa_vera * (sbalzo_x_vero**2 + sbalzo_z_vero**2)
Izz_target = Izz_vero + massa_vera * (sbalzo_x_vero**2 + sbalzo_y_vero**2)

I6_originale = robot_real.links[5].I.copy()

# ==============================================================================
# 3. GENERAZIONE TRAIETTORIE (JTRAJ + S + FADE DA Q_PICK)
# ==============================================================================
dt = 0.001

T_liss = 20.0 
steps_liss = int(T_liss / dt)
t_liss_vec = np.linspace(0, T_liss, steps_liss)

N_cycles = 1.0 

s_traj = rtb.jtraj(np.array([0.0]), np.array([1.0]), t_liss_vec)
s_vec = s_traj.q.flatten()
s_dot_vec = s_traj.qd.flatten()

# Centro: spostato in alto e comodamente in avanti
cx, cy, cz = 0.35, 0.0, 0.45

# Ampiezze: compatte per non distendere il gomito
Ax, Ay, Az = 0.10, 0.15, 0.10

# 3. Moltiplica per N_cycles
w_base = (2 * np.pi * N_cycles) / T_liss

# =======================================================================
# 1. TRASLAZIONE: Interi PICCOLI (3, 4, 5)
# =======================================================================
wx = 3.0 * w_base
wy = 4.0 * w_base
wz = 5.0 * w_base

# SWEEP: Frequenza aumenta del 50%
f_sweep = 1.0 + 0.50 * s_vec
amp_ang_ori = 0.5  # Riduci da 1.0 (60 gradi) a 0.4 (circa 23 gradi)

# --- ECCITAZIONE PERSISTENTE MIRATA ---
w_roll_vec  = (23.0 * w_base) * f_sweep
w_pitch_vec = (19.0 * w_base) * f_sweep
w_yaw_vec   = (17.0 * w_base) * f_sweep

# Integrazione della fase usando s_dot
phase_roll  = np.cumsum(w_roll_vec * s_dot_vec) * dt
phase_pitch = np.cumsum(w_pitch_vec * s_dot_vec) * dt
phase_yaw   = np.cumsum(w_yaw_vec * s_dot_vec) * dt

# Posizione iniziale esatta (Indice 0)
roll0  = amp_ang_ori * np.sin(phase_roll[0])
pitch0 = np.pi/4 + amp_ang_ori * np.sin(phase_pitch[0])
yaw0   = amp_ang_ori * np.sin(phase_yaw[0])

x0_liss = cx + Ax * np.sin(wx * s_vec[0] * T_liss)
y0_liss = cy + Ay * np.sin(wy * s_vec[0] * T_liss + np.pi/2)
z0_liss = cz + Az * np.cos(wz * s_vec[0] * T_liss)

T_start_liss = SE3(x0_liss, y0_liss, z0_liss) * SE3.RPY([roll0, pitch0, yaw0], order='xyz')

q_home = np.array([0, -0.5, 0.5, 0, 0.5, 0])
sol_start = robot_ctrl.ikine_LM(T_start_liss, q0=q_home)
q_start_liss = sol_start.q

# ==============================================================================
# --- CALCOLO DEL PUNTO DI PICK CON OFFSET ---
# ==============================================================================
# Un offset tridimensionale puro
offset_pos = np.array([-0.04, -0.04, 0.04])
angolo_errore = np.deg2rad(5.0)

T_pick = SE3(x0_liss + offset_pos[0], y0_liss + offset_pos[1], z0_liss + offset_pos[2]) * SE3.RPY([roll0, pitch0 + angolo_errore, yaw0], order='xyz')

sol_pick = robot_ctrl.ikine_LM(T_pick, q0=q_start_liss)
q_pick = sol_pick.q
print(f"Vettore q_pick per la slide: {np.round(q_pick, 4).tolist()}")
# ==============================================================================
# FASE 1: ATTESA IN Q_PICK
# ==============================================================================
T_app = 3.0
steps_app = int(T_app/dt)
q_app = np.tile(q_pick, (steps_app, 1))
qd_app = np.zeros((steps_app, 6))
qdd_app = np.zeros((steps_app, 6))

q_liss = np.zeros((steps_liss, 6))
dq_liss = np.zeros((steps_liss, 6))
ddq_liss = np.zeros((steps_liss, 6))

# ==============================================================================
# FASE 2: MOTORE CLIK OFFLINE (SECONDO ORDINE VALIDATO)
# ==============================================================================
print("Pre-calcolo numerico della Traiettoria Operativa Desiderata (Pos, Vel, Acc)...")
p_d_traj = np.zeros((steps_liss, 3))
R_d_traj = np.zeros((steps_liss, 3, 3))
v_d_traj = np.zeros((steps_liss, 6))
a_d_traj = np.zeros((steps_liss, 6))

for i in range(steps_liss):
    s_corr = s_vec[i]
    roll  = amp_ang_ori * np.sin(phase_roll[i])
    pitch = np.pi/4 + amp_ang_ori * np.sin(phase_pitch[i])
    yaw   = amp_ang_ori * np.sin(phase_yaw[i])

    T_des = SE3(
        cx + Ax * np.sin(wx * s_corr * T_liss),
        cy + Ay * np.sin(wy * s_corr * T_liss + np.pi/2),
        cz + Az * np.cos(wz * s_corr * T_liss)
    ) * SE3.RPY([roll, pitch, yaw], order='xyz')

    p_d_traj[i] = T_des.t
    R_d_traj[i] = T_des.R

v_d_traj[:, 0:3] = np.gradient(p_d_traj, dt, axis=0)
a_d_traj[:, 0:3] = np.gradient(v_d_traj[:, 0:3], dt, axis=0)

for i in range(steps_liss):
    if i == 0:
        R_dot = (R_d_traj[1] - R_d_traj[0]) / dt
    elif i == steps_liss - 1:
        R_dot = (R_d_traj[-1] - R_d_traj[-2]) / dt
    else:
        R_dot = (R_d_traj[i+1] - R_d_traj[i-1]) / (2*dt)
    S_omega = R_dot @ R_d_traj[i].T
    v_d_traj[i, 3] = S_omega[2, 1]
    v_d_traj[i, 4] = S_omega[0, 2]
    v_d_traj[i, 5] = S_omega[1, 0]

a_d_traj[:, 3:6] = np.gradient(v_d_traj[:, 3:6], dt, axis=0)

print("Esecuzione CLIK del Secondo Ordine (Kinematic Newton)...")
q_curr = q_pick.copy()
dq_curr = np.zeros(6)

# Guadagni CLIK validati
Kp_clik = np.eye(6) * 400.0
Kd_clik = np.eye(6) * 40.0  # 2 * sqrt(400)

def calcola_J_dot(q_val, dq_val):
    J_0 = differential_kinematics(q_val)
    q_next = q_val + dq_val * 1e-4
    J_next = differential_kinematics(q_next)
    return (J_next - J_0) / 1e-4

for i in range(steps_liss):
    # 1. Posizione e Orientazione Attuale
    _, _, T_curr_mat = forward_kinematics_chain(q_curr)
    p_curr = T_curr_mat[:3, 3]
    R_curr = T_curr_mat[:3, :3]

    # 2. Jacobiano e Velocità Operativa Attuale
    J_curr = differential_kinematics(q_curr)
    v_curr = J_curr @ dq_curr

    # 3. Calcolo Errori Operativi
    e_pos = p_d_traj[i] - p_curr
    e_ori = 0.5 * (np.cross(R_curr[:,0], R_d_traj[i][:,0]) +
                   np.cross(R_curr[:,1], R_d_traj[i][:,1]) +
                   np.cross(R_curr[:,2], R_d_traj[i][:,2]))
    e = np.concatenate([e_pos, e_ori])

    de = v_d_traj[i] - v_curr

    # 4. Accelerazione Operativa di Comando (Legge 2° Ordine)
    a_cmd = a_d_traj[i] + Kd_clik @ de + Kp_clik @ e

    # 5. Risoluzione nello spazio dei Giunti (DLS)
    J_dot = calcola_J_dot(q_curr, dq_curr)
    J_dls = damped_pinv(J_curr)
    ddq_curr = J_dls @ (a_cmd - J_dot @ dq_curr)

    # 6. Saturazioni e Integrazione
    ddq_curr = np.clip(ddq_curr, -200.0, 200.0)
    dq_curr = dq_curr + ddq_curr * dt
    dq_curr = np.clip(dq_curr, -15.0, 15.0)
    q_curr = q_curr + dq_curr * dt

    # 7. Salvataggio in memoria
    q_liss[i] = q_curr
    dq_liss[i] = dq_curr
    ddq_liss[i] = ddq_curr

# ==============================================================================
# FASE 3 E ASSEMBLAGGIO
# ==============================================================================
T_ret = 3.0
steps_ret = int(T_ret/dt)
t_ret_vec = np.linspace(0, T_ret, steps_ret)

q_home_adjusted = np.unwrap(np.vstack([q_liss[-1], q_home]), axis=0)[1]
q_ret   = np.tile(q_home_adjusted, (steps_ret, 1))
qd_ret  = np.zeros((steps_ret, 6))
qdd_ret = np.zeros((steps_ret, 6))

Q_ref   = np.vstack([q_app,   q_liss,   q_ret])
Qd_ref  = np.vstack([qd_app,  dq_liss,  qd_ret])
Qdd_ref = np.vstack([qdd_app, ddq_liss, qdd_ret])

idx_start_liss = steps_app
idx_end_liss   = steps_app + steps_liss
total_steps = len(Q_ref)

# ==============================================================================
# 4. SETUP CONTROLLORE ADATTIVO
# ==============================================================================
pi_hat = np.zeros(10)

if CONTROL == 'BACKSTEPPING':

    Gamma = np.diag([
        3.0,
        0.03, 0.05, 0.066,
        1.5, 0.5, 1.5,
        0.0, 0.0, 0.0
    ])

elif CONTROL == 'LI_SLOTINE':
    Gamma = np.diag([
        5.0,                  # Massa
        0.0565, 0.32, 0.117,   # Baricentri

        # [Rossa(X), Blu(Y), Verde(Z)]
        345.0, 281.0, 56.0,   # Il compromesso finale

        0.0, 0.0, 0.0
    ])

Lambda = np.diag([40.0, 40.0, 40.0, 28.0, 28.0, 28.0])
Kd = np.diag([140.0, 140.0, 140.0, 60.0, 60.0, 60.0])
# Guadagno Esclusivo Backstepping
K1_bs = np.diag([300.0, 300.0, 300.0, 50.0, 50.0, 50.0])

# ==============================================================================
# 5. FORWARD DYNAMICS 
# ==============================================================================
def forward_dynamics(q, dq, tau, step_idx):
    if step_idx >= idx_start_liss and step_idx < idx_end_liss:
        robot_real.payload(massa_vera, [sbalzo_x_vero, sbalzo_y_vero, sbalzo_z_vero])

        nuova_inerzia = I6_originale.copy()
        nuova_inerzia[0, 0] += Ixx_vero
        nuova_inerzia[1, 1] += Iyy_vero
        nuova_inerzia[2, 2] += Izz_vero
        robot_real.links[5].I = nuova_inerzia
    else:
        robot_real.payload(0.0, [0, 0, 0])
        robot_real.links[5].I = I6_originale

    return robot_real.accel(q, dq, tau)

# ==============================================================================
# 6. MAIN LOOP
# ==============================================================================
if __name__ == "__main__":
    q = q_home.copy()
    dq = np.zeros(6)

    q_real, x_real, tau_hist, pi_hat_hist = [], [], [], []

    Kp_pd = np.diag([280.0, 280.0, 280.0, 12.0, 12.0, 12.0])
    Kd_pd = np.diag([55.0, 60.0, 55.0, 2.5, 2.5, 2.5])

    print(f"Simulazione Adattiva [{CONTROL}] in corso... Durata: {total_steps*dt:.1f}s")

    pi_hat = np.zeros(10)
    pi_hat_dot = np.zeros(10)

    for i in range(total_steps):
        e = Q_ref[i] - q
        de = Qd_ref[i] - dq

        if i < idx_start_liss:
            # FASE 1: ANDATA (PD_GRAV)
            G = robot_ctrl.gravload(q)
            tau = G + Kp_pd @ e + Kd_pd @ de

            pi_hat = np.zeros(10)
            pi_hat_dot = np.zeros(10)

        elif i >= idx_start_liss and i < idx_end_liss:
            # FASE 2: LISSAJOUS ADATTIVA
            s = de + Lambda @ e
            dq_r = Qd_ref[i] + Lambda @ e
            ddq_r = Qdd_ref[i] + Lambda @ de

            Y_payload = get_payload_regressor(robot_ctrl, q, dq, dq_r, ddq_r)

            tempo_assestamento = 0.5
            passi_assestamento = int(tempo_assestamento / dt)
            istante_fase2 = i - idx_start_liss

            if istante_fase2 < passi_assestamento:
                pi_hat_dot = np.zeros(10)
            else:
                pi_hat_dot = Gamma @ Y_payload.T @ s

            pi_hat = pi_hat + pi_hat_dot * dt

            pi_hat[0] = np.clip(pi_hat[0], 0.01, 5.0)
            pi_hat[1:4] = np.clip(pi_hat[1:4], -0.2, 0.2)

            m_est = pi_hat[0]
            cx_est = pi_hat[1] / m_est
            cy_est = pi_hat[2] / m_est
            cz_est = pi_hat[3] / m_est

            min_Ixx = m_est * (cy_est**2 + cz_est**2)
            min_Iyy = m_est * (cx_est**2 + cz_est**2)
            min_Izz = m_est * (cx_est**2 + cy_est**2)

            I_max = 0.15
            pi_hat[4] = np.clip(pi_hat[4], min_Ixx, I_max)
            pi_hat[5] = np.clip(pi_hat[5], min_Iyy, I_max)
            pi_hat[6] = np.clip(pi_hat[6], min_Izz, I_max)
            pi_hat[7:10] = 0.0

            if i == idx_start_liss:
                pi_hat[0]=0.3
                pi_hat[4:7] = 0.0001

            pi_hat[7:10] = 0.0

            tau_rob = robot_ctrl.rne(q, dq_r, ddq_r)
            tau_adattivo = Y_payload @ pi_hat

            if CONTROL == 'LI_SLOTINE':
                tau = tau_rob + tau_adattivo + Kd @ s
            elif CONTROL == 'BACKSTEPPING':
                tau = tau_rob + tau_adattivo + Kd @ s + K1_bs @ e

        else:
            # FASE 3: RITORNO (PD_GRAV)
            G = robot_ctrl.gravload(q)
            tau = G + Kp_pd @ e + Kd_pd @ de

            pi_hat = np.zeros(10)
            pi_hat_dot = np.zeros(10)

        tau = np.clip(tau, -200.0, 200.0)

        ddq = forward_dynamics(q, dq, tau, i)
        ddq = np.clip(ddq, -100.0, 100.0)

        dq = dq + ddq * dt
        q = q + dq * dt

        q_real.append(q.copy())
        x_real.append(robot_real.fkine(q).t)
        tau_hist.append(tau.copy())
        pi_hat_hist.append(pi_hat.copy())

    q_real = np.array(q_real)
    x_real = np.array(x_real)
    tau_hist = np.array(tau_hist)
    pi_hat_hist = np.array(pi_hat_hist)
    time = np.linspace(0, total_steps*dt, total_steps)

    # ==============================================================================
    # 7. PLOTTING
    # ==============================================================================
    i1 = idx_start_liss
    i2 = idx_end_liss
    t_fase2 = time[i1:i2]

    # --- GRAFICO CONVERGENZA MASSA ---
    plt.figure(figsize=(10, 5))
    plt.plot(t_fase2, pi_hat_hist[i1:i2, 0], 'k-', lw=2, label='Massa Stimata [kg]')
    plt.axhline(y=massa_vera, color='r', linestyle='--', lw=2, label=f'Target Massa ({massa_vera} kg)')
    plt.title(f'Convergenza Massa Payload ({CONTROL})')
    plt.ylabel('Massa [kg]')
    plt.xlabel('Tempo [s]')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --- GRAFICO CONVERGENZA BARICENTRI ---
    m_est_vec = pi_hat_hist[i1:i2, 0]
    m_est_vec = np.clip(m_est_vec, 0.01, 10.0)

    cx_est = pi_hat_hist[i1:i2, 1] / m_est_vec
    cy_est = pi_hat_hist[i1:i2, 2] / m_est_vec
    cz_est = pi_hat_hist[i1:i2, 3] / m_est_vec

    plt.figure(figsize=(10, 5))
    plt.plot(t_fase2, cx_est, 'r-', label='Stima $c_x$')
    plt.plot(t_fase2, cy_est, 'g-', label='Stima $c_y$')
    plt.plot(t_fase2, cz_est, 'b-', label='Stima $c_z$')

    plt.axhline(y=sbalzo_x_vero, color='r', linestyle='--', alpha=0.6, label='Target $c_x$')
    plt.axhline(y=sbalzo_y_vero, color='g', linestyle='--', alpha=0.6, label='Target $c_y$')
    plt.axhline(y=sbalzo_z_vero, color='b', linestyle='--', alpha=0.6, label='Target $c_z$')

    plt.title(f'Convergenza Baricentri Payload ({CONTROL})')
    plt.ylabel('Posizione [m]')
    plt.xlabel('Tempo [s]')
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --- GRAFICO INERZIE GREZZE ---
    plt.figure(figsize=(10, 5))
    plt.plot(t_fase2, pi_hat_hist[i1:i2, 4], 'r-', lw=1.5, label=r'Stima Grezza $I_{xx}$')
    plt.plot(t_fase2, pi_hat_hist[i1:i2, 5], 'b-', lw=1.5, label=r'Stima Grezza $I_{yy}$')
    plt.plot(t_fase2, pi_hat_hist[i1:i2, 6], 'g-', lw=1.5, label=r'Stima Grezza $I_{zz}$')

    plt.axhline(y=Ixx_target, color='r', linestyle='--', lw=2, label=f'Target $I_{{xx}}$ ({Ixx_target:.4f})')
    plt.axhline(y=Iyy_target, color='b', linestyle='--', lw=2, label=f'Target $I_{{yy}}$ ({Iyy_target:.4f})')
    plt.axhline(y=Izz_target, color='g', linestyle='--', lw=2, label=f'Target $I_{{zz}}$ ({Izz_target:.4f})')

    plt.ylim(-0.02, I_max + 0.02)
    plt.title(f'Convergenza Parametri Inerziali - DATI GREZZI ({CONTROL})')
    plt.ylabel(r'Inerzia [kg$\cdot$m$^2$]')
    plt.xlabel('Tempo [s]')
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ==============================================================================
    # 7.5 SCOMPOSIZIONE DEGLI ERRORI
    # ==============================================================================
    print("Ricalcolo Errori per i grafici...")

    x_real_zoom = x_real[i1:i2]
    q_real_zoom = q_real[i1:i2]

    traj_x_teorica = cx + Ax * np.sin(wx * s_vec * T_liss)
    traj_y_teorica = cy + Ay * np.sin(wy * s_vec * T_liss + np.pi/2)
    traj_z_teorica = cz + Az * np.cos(wz * s_vec * T_liss)
    traj_teorica_zoom = np.column_stack((traj_x_teorica, traj_y_teorica, traj_z_teorica))

    target_xyz_dls_zoom = np.array([robot_ctrl.fkine(q_val).t for q_val in q_liss])

    err_pos_geometria_dls = np.linalg.norm(target_xyz_dls_zoom - traj_teorica_zoom, axis=1) * 1000
    err_pos_tracking_dinamico = np.linalg.norm(x_real_zoom - target_xyz_dls_zoom, axis=1) * 1000
    err_pos_totale = np.linalg.norm(x_real_zoom - traj_teorica_zoom, axis=1) * 1000

    err_ori_geometria_dls, err_ori_tracking_dinamico, err_ori_totale = [], [], []

    for i in range(steps_liss):
        R_teorica = SE3.RPY([
            amp_ang_ori * np.sin(phase_roll[i]),
            np.pi/4 + amp_ang_ori * np.sin(phase_pitch[i]),
            amp_ang_ori * np.sin(phase_yaw[i])
        ], order='xyz').R

        R_dls = robot_ctrl.fkine(q_liss[i]).R
        R_real = robot_real.fkine(q_real_zoom[i]).R

        def calc_ori_err(R1, R2):
            e_cross = 0.5 * (np.cross(R1[:,0], R2[:,0]) + np.cross(R1[:,1], R2[:,1]) + np.cross(R1[:,2], R2[:,2]))
            return np.linalg.norm(e_cross) * (180.0 / np.pi)

        err_ori_geometria_dls.append(calc_ori_err(R_dls, R_teorica))
        err_ori_tracking_dinamico.append(calc_ori_err(R_real, R_dls))
        err_ori_totale.append(calc_ori_err(R_real, R_teorica))

    err_ori_geometria_dls = np.array(err_ori_geometria_dls)
    err_ori_tracking_dinamico = np.array(err_ori_tracking_dinamico)
    err_ori_totale = np.array(err_ori_totale)

    # --- PLOT ERRORI ---
    plt.figure(figsize=(10, 5))
    plt.plot(t_fase2, err_pos_tracking_dinamico, 'b', lw=2)
    plt.title(f'Errore di Tracciamento Dinamico (Posizione) - {CONTROL}')
    plt.ylabel('Errore [mm]')
    plt.xlabel('Tempo [s]')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(t_fase2, err_pos_totale, 'k', lw=2.5, label='Errore Totale (Realtà vs Curva Ideale)')
    plt.plot(t_fase2, err_pos_geometria_dls, 'r--', lw=2.5, label='Errore Cinematico (Navigatore DLS)')
    plt.title(f'Confronto Errori Posizione - {CONTROL}')
    plt.ylabel('Errore [mm]')
    plt.xlabel('Tempo [s]')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(t_fase2, err_ori_tracking_dinamico, 'b', lw=2)
    plt.title(f'Errore di Tracciamento Dinamico (Orientazione) - {CONTROL}')
    plt.ylabel('Errore [Gradi °]')
    plt.xlabel('Tempo [s]')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(t_fase2, err_ori_totale, 'k', lw=2.5, label='Errore Totale (Realtà vs Curva Ideale)')
    plt.plot(t_fase2, err_ori_geometria_dls, 'r--', lw=2.5, label='Errore Cinematico (Navigatore DLS)')
    plt.title(f'Confronto Errori Orientazione - {CONTROL}')
    plt.ylabel('Errore [Gradi °]')
    plt.xlabel('Tempo [s]')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --- COPPIE MOTORI ---
    plt.figure(figsize=(10, 5))
    colors = ['r', 'g', 'b', 'c', 'm', 'y']
    for j in range(6):
        plt.plot(t_fase2, tau_hist[i1:i2,j], color=colors[j], label=f'Giunto {j+1}')
    plt.title(f'Coppie Motori ({CONTROL}) (Traiettoria Lissajous)')
    plt.ylabel('Coppia [Nm]')
    plt.xlabel('Tempo [s]')
    plt.legend(loc='upper right', ncol=3)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ==============================================================================
    # --- CALCOLO E PLOT MANIPOLABILITÀ E CONDIZIONAMENTO ---
    # ==============================================================================
    print("Calcolo Indici di Singolarità...")
    manip_zoom = []
    cond_zoom = []

    for q_val in q_real_zoom:
        J = differential_kinematics(q_val)
        w = np.sqrt(np.abs(np.linalg.det(J @ J.T)))
        manip_zoom.append(w)
        cond_zoom.append(np.linalg.cond(J))

    plt.figure(figsize=(10, 8))
    plt.subplot(2, 1, 1)
    plt.plot(t_fase2, manip_zoom, color='purple', lw=1.5)
    plt.title('Indice di Manipolabilità di Yoshikawa (Fase Traiettoria)')
    plt.ylabel('w')
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(t_fase2, cond_zoom, color='orange', lw=1.5)
    plt.yscale('log')
    plt.title('Numero di Condizionamento (Scala Log)')
    plt.ylabel('cond(J)')
    plt.xlabel('Tempo [s]')
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    # ==============================================================================
    # 8. GRAFICO 3D E ANIMAZIONE
    # ==============================================================================
    target_xyz_full = np.array([robot_ctrl.fkine(q_val).t for q_val in Q_ref])

    # Calcoliamo quanti step servono al CLIK per agganciarsi (es. 0.5 secondi)
    crop_aggancio = int(0.5 / dt)
    i1_pulito = idx_start_liss + crop_aggancio

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    # Il verde fa l'andata e copre anche lo scattino di aggancio
    ax.plot(target_xyz_full[:i1_pulito,0], target_xyz_full[:i1_pulito,1], target_xyz_full[:i1_pulito,2], 'g--', label='Andata')
    # Il rosso parte a curva già agganciata
    ax.plot(target_xyz_full[i1_pulito:idx_end_liss,0], target_xyz_full[i1_pulito:idx_end_liss,1], target_xyz_full[i1_pulito:idx_end_liss,2], 'r-', label='Lissajous')
    ax.plot(target_xyz_full[idx_end_liss:,0], target_xyz_full[idx_end_liss:,1], target_xyz_full[idx_end_liss:,2], 'g--', label='Ritorno')
    
    ax.plot(x_real[:,0], x_real[:,1], x_real[:,2], 'b-', alpha=0.5, label='Reale')
    ax.set_title(f'Confronto Traiettoria 3D ({CONTROL})')
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.legend()
    plt.show()

    print("Generazione Animazione...")
    def anim_func(q_data, interval=20):
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        ax.set_xlim(0.0, 0.7)
        ax.set_ylim(-0.4, 0.4)
        ax.set_zlim(0.0, 0.7)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.view_init(elev=20, azim=135)

        i1 = idx_start_liss
        i2 = idx_end_liss
        
        # Riapplichiamo la stessa pulizia estetica all'animazione
        ax.plot(target_xyz_full[:i1_pulito,0], target_xyz_full[:i1_pulito,1], target_xyz_full[:i1_pulito,2], 'g--', lw=2, label='Andata')
        ax.plot(target_xyz_full[i1_pulito:i2,0], target_xyz_full[i1_pulito:i2,1], target_xyz_full[i1_pulito:i2,2], 'r-', lw=2, label='Lissajous')
        ax.plot(target_xyz_full[i2:,0], target_xyz_full[i2:,1], target_xyz_full[i2:,2], 'g--', lw=2, label='Ritorno')

        line, = ax.plot([], [], [], 'k-o', lw=4, label='Robot')
        trail, = ax.plot([], [], [], 'b-', lw=1.5, alpha=0.7, label='Reale')

        ax.legend()
        path_x, path_y, path_z = [], [], []

        def update(frame):
             # Svuota la scia blu quando l'animazione ricomincia (es. al salvataggio)
            if frame == 0:
                path_x.clear()
                path_y.clear()
                path_z.clear()
            T_all = robot_ctrl.fkine_all(q_data[frame])
            xs = [t.t[0] for t in T_all]
            ys = [t.t[1] for t in T_all]
            zs = [t.t[2] for t in T_all]
            line.set_data(xs, ys)
            line.set_3d_properties(zs)

            ee = T_all[-1].t
            path_x.append(ee[0])
            path_y.append(ee[1])
            path_z.append(ee[2])
            trail.set_data(path_x, path_y)
            trail.set_3d_properties(path_z)
            return line, trail

        return FuncAnimation(fig, update, frames=len(q_data), interval=interval, blit=False)

    ani = anim_func(q_real[::100], interval=50)
    from IPython.display import HTML, display
    display(HTML(ani.to_jshtml()))

    from matplotlib.animation import FFMpegWriter
    ani.save('robot_simulation.gif', writer='pillow', fps=25)