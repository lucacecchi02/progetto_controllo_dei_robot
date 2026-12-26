import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import roboticstoolbox as rtb
from spatialmath import SE3
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
import imageio_ffmpeg

# Lasciamo che sia il pacchetto a fornire il percorso esatto a Matplotlib
plt.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
# Aumentiamo limite memoria per video lunghi
plt.rcParams['animation.embed_limit'] = 100.0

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

    w_e = R.T @ w0_r; alpha_e = R.T @ alpha0_r; a_e = R.T @ a0_r

    X_cart = np.zeros((6, 10))
    X_cart[0:3, 0] = a_e
    S_w = skew(w_e); S_alpha = skew(alpha_e)
    X_cart[0:3, 1:4] = S_alpha + S_w @ S_w
    X_cart[3:6, 1:4] = -skew(a_e)

    P_alpha = inertia_matrix(alpha_e); P_w = inertia_matrix(w_e)
    X_cart[3:6, 4:10] = P_alpha + S_w @ P_w

    Je = robot.jacobe(q)
    return Je.T @ X_cart

def damped_pinv(J):
    rows, cols = J.shape
    det_val = np.linalg.det(J @ J.T)
    w = np.sqrt(np.abs(det_val))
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
# 1.5 LEGGE DI CONTROLLO CLIK 
# ==============================================================================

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
# 2. SETUP ROBOT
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

# ==============================================================================
# 3. GENERAZIONE TRAIETTORIE (PARTENZA "DRAGSTER" LINEARE)
# ==============================================================================
dt = 0.0005
T_liss = 20.0
steps_liss = int(T_liss / dt)
t_liss = np.linspace(0, T_liss, steps_liss)
cx, cy, cz = 0.45, 0.0, 0.40
Ax, Ay, Az = 0.10, 0.20, 0.15

# Quanti "giri" o nodi completi vogliamo far fare al robot in 20 secondi
N_cycles = 1.0

# Posizione iniziale (a t=0 tutti i seni valgono 0, partiamo dal centro)
roll0  = 0.0
pitch0 = np.pi/4
yaw0   = 0.0
T_start_liss = SE3(cx, cy, cz) * SE3.RPY([roll0, pitch0, yaw0], order='xyz')

q_home = np.array([0, -0.5, 0.5, 0, 0.5, 0])
sol_start = robot_ctrl.ikine_LM(T_start_liss, q0=q_home)
q_start_liss = sol_start.q
print(f"q0 lissajous: {np.round(q_start_liss, 4).tolist()}")

# ==============================================================================
# --- CALCOLO DEL PUNTO DI PICK CON OFFSET ---
# ==============================================================================
offset_pos = np.array([-0.04, 0.0, 0.04])
angolo_errore = np.deg2rad(5.0)

T_pick = SE3(cx + offset_pos[0], cy + offset_pos[1], cz + offset_pos[2]) * SE3.RPY([roll0, pitch0 + angolo_errore, yaw0], order='xyz')
sol_pick = robot_ctrl.ikine_LM(T_pick, q0=q_start_liss)
q_pick = sol_pick.q
print(f"Vettore q_pick per la slide: {np.round(q_pick, 4).tolist()}")
# ==============================================================================
# FASE 1: ANDATA (POSTURA A GRADINO VERSO IL PUNTO DI PICK)
# ==============================================================================
T_app = 3.0
steps_app = int(T_app/dt)
t_app_vec = np.linspace(0, T_app, steps_app)

q_app = np.tile(q_pick, (steps_app, 1))
qd_app = np.zeros((steps_app, 6))
qdd_app = np.zeros((steps_app, 6))

print("Calcolo IK Traiettoria (Partenza Aggressiva con Fade-In)...")
# ==============================================================================
# FASE 2: TRAIETTORIA (CLIK 2° ORDINE VALIDATO)
# ==============================================================================
q_liss = np.zeros((steps_liss, 6))
dq_liss = np.zeros((steps_liss, 6))
ddq_liss = np.zeros((steps_liss, 6))

# Partiamo fisicamente dal punto sfasato di 5° (q_pick)
q_curr = q_pick.copy()
dq_curr = np.zeros(6)
J_prev = differential_kinematics(q_curr)

print("Calcolo IK Traiettoria (CLIK 2° Ordine - Newton Numerico Sincronizzato)...")
R_prev = T_start_liss.R
v_angular_prev = np.zeros(3)

# Generiamo la legge di moto jtraj
s_traj = rtb.jtraj(np.array([0.0]), np.array([1.0]), t_liss)
s_vec = s_traj.q.flatten()
s_dot_vec = s_traj.qd.flatten()
s_ddot_vec = s_traj.qdd.flatten() # Necessario per l'accelerazione analitica

for i in range(steps_liss):
    # 1. SALVATAGGIO SINCRONO (Fix dell'Errore di Integrazione!)
    q_liss[i] = q_curr.copy()
    dq_liss[i] = dq_curr.copy()

    s_corr = s_vec[i]
    s_dot_corr = s_dot_vec[i]
    s_ddot_corr = s_ddot_vec[i]

    theta = 2 * np.pi * N_cycles * s_corr
    theta_dot = 2 * np.pi * N_cycles * s_dot_corr
    theta_ddot = 2 * np.pi * N_cycles * s_ddot_corr

    # Posizione Desiderata
    curr_x = cx + Ax * np.sin(1 * theta)
    curr_y = cy + Ay * np.sin(2 * theta)
    curr_z = cz + Az * np.sin(3 * theta)
    x_d = np.array([curr_x, curr_y, curr_z])

    # Orientazione Desiderata
    roll  = 0.40 * np.sin(2 * theta)
    pitch = np.pi/4 + 0.40 * np.sin(1 * theta)
    yaw   = 0.40 * np.sin(3 * theta)
    T_des = SE3(curr_x, curr_y, curr_z) * SE3.RPY([roll, pitch, yaw], order='xyz')
    Rd_target = T_des.R

    # Velocità Lineare Analitica
    dx = Ax * 1 * np.cos(1 * theta) * theta_dot
    dy = Ay * 2 * np.cos(2 * theta) * theta_dot
    dz = Az * 3 * np.cos(3 * theta) * theta_dot
    v_linear = np.array([dx, dy, dz])

    # Accelerazione Lineare Analitica
    ddx = -Ax * 1**2 * np.sin(1 * theta) * theta_dot**2 + Ax * 1 * np.cos(1 * theta) * theta_ddot
    ddy = -Ay * 2**2 * np.sin(2 * theta) * theta_dot**2 + Ay * 2 * np.cos(2 * theta) * theta_ddot
    ddz = -Az * 3**2 * np.sin(3 * theta) * theta_dot**2 + Az * 3 * np.cos(3 * theta) * theta_ddot
    a_linear = np.array([ddx, ddy, ddz])

    # Velocità e Accelerazione Angolare (Numerica)
    if i == 0:
        v_angular = np.zeros(3)
        a_angular = np.zeros(3)
    else:
        R_dot = (Rd_target - R_prev) / dt
        S_omega = R_dot @ Rd_target.T
        v_angular = np.array([S_omega[2, 1], S_omega[0, 2], S_omega[1, 0]])
        a_angular = (v_angular - v_angular_prev) / dt

    R_prev = Rd_target.copy()
    v_angular_prev = v_angular.copy()

    dx_d = np.concatenate([v_linear, v_angular])
    ddx_d = np.concatenate([a_linear, a_angular])

    # 2. CHIAMATA AL CLIK VALIDATO
    ddq, e_curr, J_curr = control_law_clik(q_curr, dq_curr, x_d, dx_d, ddx_d, Rd_target, J_prev, dt)
    J_prev = J_curr
    
    # 3. SALVATAGGIO ACCELERAZIONE
    ddq_liss[i] = ddq.copy()

    # 4. INTEGRAZIONE PER IL PASSO SUCCESSIVO
    ddq = np.clip(ddq, -100.0, 100.0)
    dq_curr = dq_curr + ddq * dt
    dq_curr = np.clip(dq_curr, -15.0, 15.0)
    q_curr = q_curr + dq_curr * dt

# ==============================================================================
# FASE 3: RITORNO (POSTURA A GRADINO)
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
# 4. SETUP CONTROLLORE SLOTINE-LI ADATTIVO (TUNING FINALE IMPATTO)
# ==============================================================================
pi_hat = np.zeros(10)

Gamma = np.diag([
    13,                   # MASSA
    0.13, 0.5, 0.275,   # BARICENTRI
    0.0, 0.0, 0.0,
    0.0, 0.0, 0.0
])


Lambda = np.diag([90.0, 90.0, 90.0, 55.0, 55.0, 55.0])
Kd = np.diag([350.0, 350.0, 350.0, 140.0, 140.0, 140.0])
# ==============================================================================
# 5. FORWARD DYNAMICS (Con simulazione realistica della presa a gradino)
# ==============================================================================
# --- CALCOLO TARGET REALI (TEOREMA DI STEINER) ---
# Inerzie proprie dell'oggetto (Intrinseche)
Ixx_vero, Iyy_vero, Izz_vero = 0.05, 0.06, 0.05

# Inerzie totali rispetto al polso (Steiner: I_tot = I_cm + m*d^2)
Ixx_target = Ixx_vero + massa_vera * (sbalzo_y_vero**2 + sbalzo_z_vero**2)
Iyy_target = Iyy_vero + massa_vera * (sbalzo_x_vero**2 + sbalzo_z_vero**2)
Izz_target = Izz_vero + massa_vera * (sbalzo_x_vero**2 + sbalzo_y_vero**2)

I6_originale = robot_real.links[5].I.copy() # Serve per la forward_dynamics

def forward_dynamics(q, dq, tau, step_idx):
    t_curr = step_idx * dt

    if t_curr >= T_app and t_curr < (T_app + T_liss):


        robot_real.payload(massa_vera, [sbalzo_x_vero, sbalzo_y_vero, sbalzo_z_vero])

        # Anche l'inerzia intrinseca deve crescere con la rampa
        nuova_I = I6_originale.copy()
        nuova_I[0,0] += Ixx_vero
        nuova_I[1,1] += Iyy_vero
        nuova_I[2,2] += Izz_vero
        robot_real.links[5].I = nuova_I

    else:
        robot_real.payload(0.0, [0, 0, 0])
        robot_real.links[5].I = I6_originale

    return robot_real.accel(q, dq, tau)

# ==============================================================================
# 6. MAIN LOOP (ARCHITETTURA IBRIDA: PD_GRAV + SLOTINE-LI)
# ==============================================================================
if __name__ == "__main__":

    # IMPORTANTE: Il robot parte da Home per "vedere" il gradino iniziale
    q = q_home.copy()
    dq = np.zeros(6)

    q_real, x_real, tau_hist, pi_hat_hist = [], [], [], []

# --- GUADAGNI PER IL PD_GRAV (Fasi di Postura 1 e 3) ---

    # Polso leggermente più rigido per tenere la posizione (15.0)

    Kp_pd = np.diag([280.0, 280.0, 280.0, 12.0, 12.0, 12.0])

    # 1.5 sul polso: è il limite massimo per non far tornare i picchi a 140 Nm

    Kd_pd = np.diag([55.0, 60.0, 55.0, 1.5, 1.5, 1.5])
    print(f"Simulazione Ibrida in corso... Durata: {total_steps*dt:.1f}s")

    for i in range(total_steps):
        # Errore base valido per tutti i controllori
        e = Q_ref[i] - q
        de = Qd_ref[i] - dq

        # --- MACCHINA A STATI DEL CONTROLLORE ---
        if i < idx_start_liss:
            # ==========================================
            # FASE 1: POSTURA (Avvicinamento) -> PD_GRAV
            # ==========================================
            G = robot_ctrl.gravload(q)
            tau = G + Kp_pd @ e + Kd_pd @ de

            # Lo Slotine-Li è spento, parametri a zero
            pi_hat = np.zeros(10)
            pi_hat_dot = np.zeros(10)

        elif i >= idx_start_liss and i < idx_end_liss:
            # ==========================================
            # FASE 2: TRAIETTORIA (Lissajous) -> SLOTINE-LI ADATTIVO
            # ==========================================
            s = de + Lambda @ e
            dq_r = Qd_ref[i] + Lambda @ e
            ddq_r = Qdd_ref[i] + Lambda @ de

            Y_payload = get_payload_regressor(robot_ctrl, q, dq, dq_r, ddq_r)

            pi_hat_dot = Gamma @ Y_payload.T @ s

            pi_hat = pi_hat + pi_hat_dot * dt

            # Impediamo fisicamente alla stima di superare i 5 kg
            pi_hat[0] = np.clip(pi_hat[0], 0.01, 5.0)
            pi_hat[1:4] = np.clip(pi_hat[1:4], -0.2, 0.2)

            # Ricalcolo Inerzie geometriche per i plot
            m_est = pi_hat[0] if pi_hat[0] > 0.01 else 0.01 # Evita divisioni per zero iniziali
            # limitiamo il baricentro a max 1 metro.
            cx_est = np.clip(pi_hat[1] / m_est, -1.0, 1.0)
            cy_est = np.clip(pi_hat[2] / m_est, -1.0, 1.0)
            cz_est = np.clip(pi_hat[3] / m_est, -1.0, 1.0)

            # Non le stimiamo (Gamma è 0), ma diamo al controllore
            # i valori target corretti così può compensarli
            pi_hat[4] = Ixx_target
            pi_hat[5] = Iyy_target
            pi_hat[6] = Izz_target
            pi_hat[7:10] = 0.0 # Prodotti d'inerzia trascurabili

            # Legge di Controllo Slotine-Li
            tau_rob = robot_ctrl.rne(q, dq_r, ddq_r)
            tau_adattivo = Y_payload @ pi_hat
            tau = tau_rob + tau_adattivo + Kd @ s

        else:
            # ==========================================
            # FASE 3: POSTURA (Ritorno) -> PD_GRAV
            # ==========================================
            G = robot_ctrl.gravload(q)
            tau = G + Kp_pd @ e + Kd_pd @ de

            # Lo Slotine-Li si spegne
            pi_hat = np.zeros(10)
            pi_hat_dot = np.zeros(10)

        # Limite di sicurezza sui motori (saturazione realistica)
        tau = np.clip(tau, -200.0, 200.0)

        # --- INTEGRAZIONE DINAMICA FISICA ---
        ddq = forward_dynamics(q, dq, tau, i)
        # Impedisce a Coriolis di esplodere
        ddq = np.clip(ddq, -100.0, 100.0)
        dq = dq + ddq * dt
        q = q + dq * dt

        # --- SALVATAGGIO DATI ---
        q_real.append(q.copy())
        x_real.append(robot_real.fkine(q).t)
        tau_hist.append(tau.copy())
        pi_hat_hist.append(pi_hat.copy())

    # --- CONVERSIONE IN NUMPY ARRAY ---
    q_real = np.array(q_real)
    x_real = np.array(x_real)
    tau_hist = np.array(tau_hist)
    pi_hat_hist = np.array(pi_hat_hist)
    time = np.linspace(0, total_steps*dt, total_steps)

    target_xyz_full = np.array([robot_real.fkine(qr).t for qr in Q_ref])
    err = np.linalg.norm(target_xyz_full - x_real, axis=1) * 1000

    # ==============================================================================
    # 7. PLOTTING
    # ==============================================================================
    # Indici per isolare solo la Fase 2 (Lissajous)
    i1 = idx_start_liss
    i2 = idx_end_liss
    t_fase2 = time[i1:i2]

    # 1. PLOT MASSA
    plt.figure(figsize=(10, 5))
    plt.plot(time, pi_hat_hist[:, 0], 'b-', lw=2, label=r'Massa Stimata ($\hat{m}$)')
    plt.axhline(y=massa_vera, color='r', linestyle='--', lw=2, label=f'Massa Reale ({massa_vera} kg)')
    plt.axvline(x=T_app, color='g', linestyle=':', label='Inizio Apprendimento')
    plt.axvline(x=T_app + T_liss, color='g', linestyle=':', label='Fine Apprendimento')
    plt.title('Apprendimento Adattivo della Massa (Slotine-Li)')
    plt.ylabel('Massa [kg]')
    plt.xlabel('Tempo [s]')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# 2. PLOT BARICENTRI IN METRI 
        
    m_est_vec = pi_hat_hist[i1:i2, 0]
    m_est_vec = np.clip(m_est_vec, 0.01, 10.0)

    cx_est = pi_hat_hist[i1:i2, 1] / m_est_vec
    cy_est = pi_hat_hist[i1:i2, 2] / m_est_vec
    cz_est = pi_hat_hist[i1:i2, 3] / m_est_vec

    plt.figure(figsize=(10, 5))
    plt.plot(t_fase2, cx_est, 'c-', lw=2, label=r'Asse X ($\hat{c}_x$)')
    plt.plot(t_fase2, cy_est, 'y-', lw=2, label=r'Asse Y ($\hat{c}_y$)')
    plt.plot(t_fase2, cz_est, 'm-', lw=2, label=r'Asse Z ($\hat{c}_z$)')

    # Usiamo direttamente gli sbalzi veri in metri
    plt.axhline(y=sbalzo_x_vero, color='c', linestyle=':', lw=2, label=f'Reale X ({sbalzo_x_vero} m)')
    plt.axhline(y=sbalzo_y_vero, color='y', linestyle=':', lw=2, label=f'Reale Y ({sbalzo_y_vero} m)')
    plt.axhline(y=sbalzo_z_vero, color='r', linestyle='--', lw=2, label=f'Reale Z ({sbalzo_z_vero} m)')

    plt.axvline(x=T_app, color='g', linestyle=':')
    plt.axvline(x=T_app + T_liss, color='g', linestyle=':')
    plt.title('Apprendimento Adattivo del Baricentro 3D (Slotine-Li)')
    plt.ylabel('Posizione [m]')
    plt.xlabel('Tempo [s]')
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    # 3. PLOT ERRORE (SOLO FASE 2)
    plt.figure(figsize=(10, 5))
    plt.plot(t_fase2, err[i1:i2], 'k', lw=1.5)
    plt.title('Errore di Inseguimento Cartesiano (Solo Fase Adattiva)')
    plt.ylabel('Errore [mm]')
    plt.xlabel('Tempo [s]')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ==============================================================================
    # 7.5 SCOMPOSIZIONE DEGLI ERRORI (ZOOM SULLA FASE ADATTIVA LISSAJOUS)
    # ==============================================================================
    print("Calcolo Scomposizione Errori (Posizione e Orientazione)...")

    x_real_zoom = x_real[i1:i2]
    q_real_zoom = q_real[i1:i2]

    # 1. BERSAGLIO MATEMATICO (Teoria Pura)
    # Aggiornato con il tempo scalato s_vec
    theta_vec = 2 * np.pi * N_cycles * s_vec 

    traj_x = cx + Ax * np.sin(1 * theta_vec)
    traj_y = cy + Ay * np.sin(2 * theta_vec)
    traj_z = cz + Az * np.sin(3 * theta_vec)

    traj_teorica_zoom = np.column_stack((traj_x, traj_y, traj_z))

    # 2. BERSAGLIO DLS 
    target_xyz_dls_zoom = np.array([robot_ctrl.fkine(q_val).t for q_val in q_liss])

    # --- ERRORI DI POSIZIONE (in millimetri) ---
    err_pos_geometria_dls = np.linalg.norm(target_xyz_dls_zoom - traj_teorica_zoom, axis=1) * 1000
    err_pos_tracking_dinamico = np.linalg.norm(x_real_zoom - target_xyz_dls_zoom, axis=1) * 1000
    err_pos_totale = np.linalg.norm(x_real_zoom - traj_teorica_zoom, axis=1) * 1000

    # --- ERRORI DI ORIENTAZIONE (in gradi) ---
    err_ori_geometria_dls = []
    err_ori_tracking_dinamico = []
    err_ori_totale = []

    for i in range(steps_liss):
        theta = theta_vec[i]

# Orientazione Matematica Pura 
        roll  = 0.40 * np.sin(2 * theta)
        pitch = np.pi/4 + 0.40 * np.sin(1 * theta)
        yaw   = 0.40 * np.sin(3 * theta)
        R_teorica = SE3.RPY([roll, pitch, yaw], order='xyz').R

        # Orientazione DLS
        R_dls = robot_ctrl.fkine(q_liss[i]).R

        # Orientazione Reale
        R_real = robot_real.fkine(q_real_zoom[i]).R

        # Helper per l'errore (Disallineamento triadi)
        def calc_ori_err(R1, R2):
            e_cross = 0.5 * (np.cross(R1[:,0], R2[:,0]) + np.cross(R1[:,1], R2[:,1]) + np.cross(R1[:,2], R2[:,2]))
            return np.linalg.norm(e_cross) * (180.0 / np.pi)

        err_ori_geometria_dls.append(calc_ori_err(R_dls, R_teorica))
        err_ori_tracking_dinamico.append(calc_ori_err(R_real, R_dls))
        err_ori_totale.append(calc_ori_err(R_real, R_teorica))

    err_ori_geometria_dls = np.array(err_ori_geometria_dls)
    err_ori_tracking_dinamico = np.array(err_ori_tracking_dinamico)
    err_ori_totale = np.array(err_ori_totale)

    # --- PLOT 3A: ERRORE DINAMICO POSIZIONE ---
    plt.figure(figsize=(10, 5))
    plt.plot(t_fase2, err_pos_tracking_dinamico, 'b', lw=2)
    plt.title('Errore di Tracciamento Dinamico (Posizione)')
    plt.ylabel('Errore [mm]')
    plt.xlabel('Tempo [s]')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --- PLOT 3B: CONFRONTO ERRORI POSIZIONE ---
    plt.figure(figsize=(10, 5))
    plt.plot(t_fase2, err_pos_totale, 'k', lw=2, label='Errore Totale (Realtà vs Teoria)')
    plt.plot(t_fase2, err_pos_geometria_dls, 'r--', lw=2, label='Deviazione DLS (Navigatore)')
    plt.title('Confronto Errori Posizione: L\'Errore Totale converge al DLS')
    plt.ylabel('Errore [mm]')
    plt.xlabel('Tempo [s]')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --- PLOT 3C: ERRORE DINAMICO ORIENTAZIONE ---
    plt.figure(figsize=(10, 5))
    plt.plot(t_fase2, err_ori_tracking_dinamico, 'b', lw=2)
    plt.title('Errore di Tracciamento Dinamico (Orientazione)')
    plt.ylabel('Errore [Gradi °]')
    plt.xlabel('Tempo [s]')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --- PLOT 3D: CONFRONTO ERRORI ORIENTAZIONE ---
    plt.figure(figsize=(10, 5))
    plt.plot(t_fase2, err_ori_totale, 'k', lw=2, label='Errore Totale (Realtà vs Teoria)')
    plt.plot(t_fase2, err_ori_geometria_dls, 'r--', lw=2, label='Deviazione DLS (Navigatore)')
    plt.title('Confronto Errori Orientazione')
    plt.ylabel('Errore [Gradi °]')
    plt.xlabel('Tempo [s]')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # 4. PLOT COPPIE (SOLO FASE 2)
    plt.figure(figsize=(10, 5))
    colors = ['r', 'g', 'b', 'c', 'm', 'y']
    for j in range(6):
        plt.plot(t_fase2, tau_hist[i1:i2, j], color=colors[j], label=f'Giunto {j+1}')
    plt.title('Coppie Motori (Solo Fase Adattiva)')
    plt.ylabel('Coppia [Nm]')
    plt.xlabel('Tempo [s]')
    plt.legend(loc='upper right', ncol=3)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # 5. PLOT 3D TRAIETTORIA
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(target_xyz_full[:,0], target_xyz_full[:,1], target_xyz_full[:,2], 'g--', label='Andata/Ritorno')
    ax.plot(traj_teorica_zoom[:,0], traj_teorica_zoom[:,1], traj_teorica_zoom[:,2], 'r-', lw=2, label='Teoria (Lissajous)')
    ax.plot(x_real[:,0], x_real[:,1], x_real[:,2], 'b-', label='Reale')
    ax.set_title('Confronto Traiettoria 3D')
    ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_zlabel('Z [m]')
    ax.legend()
    plt.show()

    # ==============================================================================
    # 8. ANIMAZIONE
    # ==============================================================================
    print("Generazione Animazione...")
    def anim_func(q_data, interval=20):
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        ax.set_xlim(0.0, 0.7); ax.set_ylim(-0.4, 0.4); ax.set_zlim(0.0, 0.7)
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.view_init(elev=20, azim=135)

        i1 = idx_start_liss
        i2 = idx_end_liss

        # Andata
        ax.plot(target_xyz_full[:i1,0], target_xyz_full[:i1,1], target_xyz_full[:i1,2], 'g--', lw=2, label='Andata')

        # Fase Adattiva
        ax.plot(traj_teorica_zoom[:,0], traj_teorica_zoom[:,1], traj_teorica_zoom[:,2], 'r-', lw=2, label='Fase Adattiva')

        # Ritorno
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
            xs = [t.t[0] for t in T_all]; ys = [t.t[1] for t in T_all]; zs = [t.t[2] for t in T_all]
            line.set_data(xs, ys); line.set_3d_properties(zs)

            ee = T_all[-1].t
            path_x.append(ee[0]); path_y.append(ee[1]); path_z.append(ee[2])
            trail.set_data(path_x, path_y); trail.set_3d_properties(path_z)
            return line, trail

        return FuncAnimation(fig, update, frames=len(q_data), interval=interval, blit=False)

    ani = anim_func(q_real[::100], interval=50)
    from IPython.display import HTML, display
    display(HTML(ani.to_jshtml()))

    ani.save('robot_simulation.mp4', writer='ffmpeg', fps=25, extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p'])