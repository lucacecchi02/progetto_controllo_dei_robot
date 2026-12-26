import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import roboticstoolbox as rtb
from spatialmath import SE3
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FFMpegWriter
from IPython.display import HTML, display
import imageio_ffmpeg

# Lasciamo che sia il pacchetto a fornire il percorso esatto a Matplotlib
plt.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()

# Il tuo limite per l'animazione
plt.rcParams['animation.embed_limit'] = 100.0

# ==============================================================================
# 0. FUNZIONI CINEMATICHE NATIVE
# ==============================================================================
ABB_LINKS = [
    {'d': 0.290, 'a': 0.0,   'alpha': -np.pi/2},
    {'d': 0.0,   'a': 0.270, 'alpha': 0.0},
    {'d': 0.0,   'a': 0.070, 'alpha': -np.pi/2},
    {'d': 0.302, 'a': 0.0,   'alpha': np.pi/2},
    {'d': 0.0,   'a': 0.0,   'alpha': -np.pi/2},
    {'d': 0.072, 'a': 0.0,   'alpha': 0.0}
]

# --- DEFINIZIONE DEL CARICO---
massa_vera = 2.5          # kg
sbalzo_x_vero = 0.02      # m
sbalzo_y_vero = -0.03     # m
sbalzo_z_vero = 0.05      # m
Ixx_vero, Iyy_vero, Izz_vero = 0.05, 0.06, 0.05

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

# ==============================================================================
# 1. SETUP ROBOT (Per la Dinamica nel Controllo CT)
# ==============================================================================
L1 = rtb.RevoluteDH(d=0.290, a=0, alpha=-np.pi/2, m=3.067, r=[9.77e-05, -0.00012, 0.238], I=[0.0142, 0.0144, 0.0104])
L2 = rtb.RevoluteDH(d=0, a=0.270, alpha=0, m=3.909, r=[0.00078, -0.0021, 0.101], I=[0.0603, 0.0415, 0.0259])
L3 = rtb.RevoluteDH(d=0, a=0.070, alpha=-np.pi/2, m=2.944, r=[0.0228, 0.00106, 0.0579], I=[0.0083, 0.0167, 0.0126])
L4 = rtb.RevoluteDH(d=0.302, a=0, alpha=np.pi/2, m=1.328, r=[0.2247, 0.0001, 0.0004], I=[0.0028, 0.0058, 0.0057])
L5 = rtb.RevoluteDH(d=0, a=0, alpha=-np.pi/2, m=0.546, r=[-0.00109, 3.7e-05, 0.062], I=[0.0004, 0.0004, 0.0003])
L6 = rtb.RevoluteDH(d=0.072, a=0, alpha=0, m=0.137, r=[-0.00706, -0.00017, -1.32e-06], I=[0.001, 0.001, 0.001])

robot = rtb.DHRobot([L1, L2, L3, L4, L5, L6], name="ABB IRB 120")
I6_originale = robot.links[5].I.copy()

# ==============================================================================
# 2. CONFIGURAZIONE CONTROLLO
# ==============================================================================
dt = 0.001

POSTURE_CONTROL = 'PD_GRAV'
TRAJ_CONTROL    = 'COMP_TORQUE'

print(f"Postura: {POSTURE_CONTROL} | Traiettoria: {TRAJ_CONTROL}")

# ==============================================================================
# 3. GENERAZIONE TRAIETTORIE (Pick con Offset + Multi-Ostacolo Universale)
# ==============================================================================

T_liss = 25.0 
steps_liss = int(T_liss / dt)
t_liss = np.linspace(0, T_liss, steps_liss)

s_traj = rtb.jtraj(np.array([0.0]), np.array([1.0]), t_liss)
s_vec = s_traj.q.flatten()
s_dot_vec = s_traj.qd.flatten()
s_ddot_vec = s_traj.qdd.flatten()

# --- PARAMETRI LISSAJOUS ---
cx, cy, cz = 0.38, 0.0, 0.35
Ax, Ay, Az = 0.08, 0.15, 0.10
wx_base, wy_base, wz_base = 1*2*np.pi, 2*2*np.pi, 3*2*np.pi

# --- DIZIONARIO DEGLI OSTACOLI ---
ostacoli = [
    {
        # 1. Ostacolo originario (Esattamente nel Nodo Sinistro)
        'pos': np.array([cx - 0.5 * Ax, cy + 0.5 * Ay, 0.32 ]), 
        'R_infl': 0.07,
        'eta': 0.2
    },
    {
        # 2. Nuovo ostacolo
        'pos': np.array([cx + Ax, cy - Ay, cz]),             
        'R_infl': 0.05,                                      
        'eta': 0.15                                          
    }
]

# --- DEFINIZIONE PUNTO DI PICK ---
p_start_liss = np.array([cx + Ax * np.sin(0), cy + Ay * np.cos(0), cz + Az * np.cos(0)])
offset_pos = np.array([-0.04, 0.0, 0.04])
p_pick_coord = p_start_liss + offset_pos

q_home = np.array([0, -0.5, 0.5, 0, 0.5, 0])
angolo_errore = np.deg2rad(5.0)
T_pick = SE3(p_pick_coord) * SE3.Ry(angolo_errore) * SE3.Ry(np.pi/2)
sol_pick = robot.ikine_LM(T_pick, q0=q_home)
q_pick = np.unwrap(np.vstack([q_home, sol_pick.q]), axis=0)[1]

# --- INIZIALIZZAZIONE CLIK ---
q_curr = q_pick.copy()
dq_curr = np.zeros(6)

q_liss = np.zeros((steps_liss, 6))
dq_liss_kin = np.zeros((steps_liss, 6))
ddq_liss_kin = np.zeros((steps_liss, 6))

Kp_kin = np.eye(6) * 400.0
Kd_kin = np.eye(6) * 40.0
Rd_fisso = SE3.Ry(np.pi/2).R
J_prev = differential_kinematics(q_curr)

print("Calcolo IK: Multi-Ostacolo in corso...")

for i in range(steps_liss):
    s = s_vec[i]
    s_dot = s_dot_vec[i]
    s_ddot = s_ddot_vec[i]

    p_des = np.array([cx + Ax * np.sin(wx_base * s), cy + Ay * np.cos(wy_base * s), cz + Az * np.cos(wz_base * s)])
    v_linear = np.array([Ax * wx_base * np.cos(wx_base * s) * s_dot, -Ay * wy_base * np.sin(wy_base * s) * s_dot, -Az * wz_base * np.sin(wz_base * s) * s_dot])
    a_linear = np.array([
        -Ax * wx_base**2 * np.sin(wx_base * s) * s_dot**2 + Ax * wx_base * np.cos(wx_base * s) * s_ddot,
        -Ay * wy_base**2 * np.cos(wy_base * s) * s_dot**2 - Ay * wy_base * np.sin(wy_base * s) * s_ddot,
        -Az * wz_base**2 * np.cos(wz_base * s) * s_dot**2 - Az * wz_base * np.sin(wz_base * s) * s_ddot
    ])

    ampiezza_tilt = np.deg2rad(22.0)
    angolo_y = ampiezza_tilt * np.sin(wx_base * s)
    vel_ang_y = ampiezza_tilt * wx_base * np.cos(wx_base * s) * s_dot
    accel_ang_y = -ampiezza_tilt * wx_base**2 * np.sin(wx_base * s) * s_dot**2 + ampiezza_tilt * wx_base * np.cos(wx_base * s) * s_ddot

    Rd_target = SE3.Ry(angolo_y).R @ Rd_fisso
    v_angular = np.array([0.0, vel_ang_y, 0.0])
    a_angular = np.array([0.0, accel_ang_y, 0.0])

    _, _, T_curr_mat = forward_kinematics_chain(q_curr)
    p_curr = T_curr_mat[:3, 3]
    Rc = T_curr_mat[:3, :3]
    
    # --- CICLO DI ATTRAVERSAMENTO OSTACOLI ---
    a_avoid_tot = np.zeros(3)
    for obs in ostacoli:
        dist_vec = p_curr - obs['pos']
        dist = np.linalg.norm(dist_vec)

        if dist < obs['R_infl']:
            mag_rep = obs['eta'] * (1.0/dist - 1.0/obs['R_infl']) * (1.0/dist**2)
            f_rep = mag_rep * (dist_vec / dist)
            dir_to_obs = obs['pos'] - p_curr
            
            if np.dot(v_linear, dir_to_obs) > 0:
                f_vortex = np.cross(f_rep, np.array([0.0, 0.0, 1.0]))
                a_avoid_tot += f_rep + 0.15 * f_vortex
            else:
                a_avoid_tot += f_rep

    # Aggiungiamo le accelerazioni repulsive complessive a quelle nominali
    ddx_d = np.concatenate([a_linear + a_avoid_tot, a_angular])
    dx_d = np.concatenate([v_linear, v_angular])

    # --- CLIK ---
    J_curr = differential_kinematics(q_curr)
    if i == 0: J_dot = np.zeros((6,6))
    else: J_dot = (J_curr - J_prev) / dt
    J_prev = J_curr.copy()

    e_pos = p_des - p_curr
    e_ori = 0.5 * (np.cross(Rc[:,0], Rd_target[:,0]) + np.cross(Rc[:,1], Rd_target[:,1]) + np.cross(Rc[:,2], Rd_target[:,2]))
    e = np.concatenate([e_pos, e_ori])

    x_dot_curr = J_curr @ dq_curr
    e_dot = dx_d - x_dot_curr

    a_des_tot = ddx_d + Kd_kin @ e_dot + Kp_kin @ e
    ddq_curr = damped_pinv(J_curr) @ (a_des_tot - J_dot @ dq_curr)

    q_liss[i], dq_liss_kin[i], ddq_liss_kin[i] = q_curr, dq_curr, ddq_curr
    dq_curr += ddq_curr * dt
    q_curr += dq_curr * dt

T_app = 3.0
steps_app = int(T_app/dt)
q_app = np.tile(q_pick, (steps_app, 1))
Q_ref = np.vstack([q_app, q_liss])
Qd_ref = np.vstack([np.zeros((steps_app, 6)), dq_liss_kin])
Qdd_ref = np.vstack([np.zeros((steps_app, 6)), ddq_liss_kin])
idx_start_liss, idx_end_liss = steps_app, steps_app + steps_liss
total_steps = len(Q_ref)
# ==============================================================================
# 4. CONTROLLORE IBRIDO E DINAMICA
# ==============================================================================
def hybrid_controller(q, dq, qd, dqd, ddqd, step_idx):
    t_curr = step_idx * dt

    if idx_start_liss <= step_idx < idx_end_liss:
        fase = "TRAIETTORIA"
        control_mode = TRAJ_CONTROL
        Kp = np.eye(6) * 400.0
        Kd = np.eye(6) * 40.0
    else:
        fase = "POSTURA"
        control_mode = POSTURE_CONTROL
        Kp = np.diag([280.0, 280.0, 280.0, 12.0, 12.0, 12.0])
        Kd = np.diag([55.0, 60.0, 55.0, 1.5, 1.5, 1.5])

    if control_mode == 'COMP_TORQUE':
        ramp_factor = np.clip((t_curr - T_app) / 1.5, 0.0, 1.0)
        m_eff = massa_vera * ramp_factor
        robot.payload(m_eff, [sbalzo_x_vero, sbalzo_y_vero, sbalzo_z_vero])

        nuova_I = I6_originale.copy()
        nuova_I[0,0] += Ixx_vero * ramp_factor
        nuova_I[1,1] += Iyy_vero * ramp_factor
        nuova_I[2,2] += Izz_vero * ramp_factor
        robot.links[5].I = nuova_I

        M = robot.inertia(q)
        C = robot.coriolis(q, dq)
        G = robot.gravload(q)
        v = ddqd + Kp @ (qd - q) + Kd @ (dqd - dq)
        tau = M @ v + C @ dq + G
    else:
        robot.payload(0.0, [0, 0, 0])
        robot.links[5].I = I6_originale
        G = robot.gravload(q)
        tau = G + Kp @ (qd - q) + Kd @ (dqd - dq)

    return np.clip(tau, -200.0, 200.0)

# ==============================================================================
# 5. FORWARD DYNAMICS
# ==============================================================================
def forward_dynamics(q, dq, tau, step_idx):
    t_curr = step_idx * dt

    if t_curr >= T_app and t_curr < (T_app + T_liss):
        ramp_factor = np.clip((t_curr - T_app) / 1.5, 0.0, 1.0)
        m_eff = massa_vera * ramp_factor
        robot.payload(m_eff, [sbalzo_x_vero, sbalzo_y_vero, sbalzo_z_vero])

        nuova_I = I6_originale.copy()
        nuova_I[0,0] += Ixx_vero * ramp_factor
        nuova_I[1,1] += Iyy_vero * ramp_factor
        nuova_I[2,2] += Izz_vero * ramp_factor
        robot.links[5].I = nuova_I
    else:
        robot.payload(0.0, [0, 0, 0])
        robot.links[5].I = I6_originale

    return robot.accel(q, dq, tau)

# ==============================================================================
# 6. MAIN LOOP
# ==============================================================================
if __name__ == "__main__":

    q = q_home.copy()
    dq = np.zeros(6)

    q_real, x_real, tau_hist = [], [], []

    print(f"Simulazione in corso... Durata: {total_steps*dt:.1f}s")

    for i in range(total_steps):

        tau = hybrid_controller(q, dq, Q_ref[i], Qd_ref[i], Qdd_ref[i], i)
        ddq = forward_dynamics(q, dq, tau, i)

        dq = dq + ddq * dt
        q = q + dq * dt

        q_real.append(q)

        _, _, T_curr = forward_kinematics_chain(q)
        x_real.append(T_curr[:3, 3])
        tau_hist.append(tau)

    q_real = np.array(q_real)
    x_real = np.array(x_real)
    tau_hist = np.array(tau_hist)
    time = np.linspace(0, total_steps*dt, total_steps)

    target_xyz_full = np.array([forward_kinematics_chain(qr)[2][:3, 3] for qr in Q_ref])
    err = np.linalg.norm(target_xyz_full - x_real, axis=1) * 1000

# ==============================================================================
# 7. CALCOLO DEGLI ERRORI E DATI PER I PLOT
# ==============================================================================

    manipolabilita = []
    condizionamento = []

    for q_val in q_real:
        J = differential_kinematics(q_val)
        w = np.sqrt(np.abs(np.linalg.det(J @ J.T)))
        manipolabilita.append(w)
        cond = np.linalg.cond(J)
        condizionamento.append(cond)

    manipolabilita = np.array(manipolabilita)
    condizionamento = np.array(condizionamento)

    i1 = idx_start_liss
    i2 = idx_end_liss
    t_zoom = time[i1:i2]
    x_real_zoom = x_real[i1:i2]

    target_xyz_dls_zoom = np.array([forward_kinematics_chain(q_val)[2][:3, 3] for q_val in q_liss])


# Ricalcoliamo la traiettoria teorica per il grafico
    traj_teorica_zoom = np.array([
        [cx + Ax * np.sin(wx_base * s),
         cy + Ay * np.cos(wy_base * s),
         cz + Az * np.cos(wz_base * s)] for s in s_vec
    ])
    err_geometria_dls_zoom = np.linalg.norm(target_xyz_dls_zoom - traj_teorica_zoom, axis=1) * 1000
    err_tracking_dinamico_zoom = np.linalg.norm(x_real_zoom - target_xyz_dls_zoom, axis=1) * 1000
    err_totale_zoom = np.linalg.norm(x_real_zoom - traj_teorica_zoom, axis=1) * 1000

    target_xyz_full = np.array([forward_kinematics_chain(qr)[2][:3, 3] for qr in Q_ref])
    err_tracking_dinamico_globale = np.linalg.norm(x_real - target_xyz_full, axis=1) * 1000


    q_real_zoom = q_real[i1:i2]
   
    manip_zoom = []
    cond_zoom = []
    for q_val in q_real_zoom:
        J = differential_kinematics(q_val)
        manip_zoom.append(np.sqrt(np.abs(np.linalg.det(J @ J.T))))
        cond_zoom.append(np.linalg.cond(J))

    v_ee = np.diff(x_real, axis=0) / dt
    v_norm = np.linalg.norm(v_ee, axis=1)
    v_norm_zoom = v_norm[i1 : i2-1]
    t_v_zoom = time[i1 : i2-1]

# ==============================================================================
# 8. PLOTTING COMPLETO
# ==============================================================================

    plt.figure(figsize=(10, 5))
    plt.plot(time, err_tracking_dinamico_globale, 'k', lw=1.5)
    plt.axvspan(time[i1], time[i2-1], color='red', alpha=0.1, label='Fase Lissajous (Focus Successivi)')
    plt.title('Errore di Inseguimento Cartesiano Globale (Tracciamento CT)')
    plt.ylabel('Errore [mm]')
    plt.xlabel('Tempo [s]')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(t_zoom, err_geometria_dls_zoom, 'r', lw=2)
    plt.title('Azione di Sicurezza DLS (Deviazione dal Target Teorico)')
    plt.xlabel('Tempo [s]')
    plt.ylabel('Deviazione [mm]')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(t_zoom, err_tracking_dinamico_zoom, 'k', lw=1.5)
    plt.title(f'Dettaglio Errore di Tracciamento Dinamico ({TRAJ_CONTROL})')
    plt.xlabel('Tempo [s]')
    plt.ylabel('Errore [mm]')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(t_zoom, err_totale_zoom, 'b', lw=2, label='Errore Totale (Realtà vs Teoria)')
    plt.plot(t_zoom, err_geometria_dls_zoom, 'r--', lw=2, label='Deviazione DLS')
    plt.title('Confronto Errori (L\'Errore Totale vs cinematico)')
    plt.xlabel('Tempo [s]')
    plt.ylabel('Errore [mm]')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    print("Calcolo Scomposizione Errori di Orientazione...")

    err_ori_geometria_dls_zoom = []
    err_ori_tracking_dinamico_zoom = []
    err_ori_totale_zoom = []

    q_real_zoom = q_real[i1:i2]
    
    # Parametri del tilt (devono coincidere con quelli della traiettoria)
    ampiezza_tilt = np.deg2rad(22.0)
    Rd_fisso = SE3.Ry(np.pi/2).R

    for i in range(steps_liss):
        s = s_vec[i]
        
        # --- RICALCOLO R_TEORICA CON IL TILT DINAMICO ---
        angolo_y_teorico = ampiezza_tilt * np.sin(wx_base * s)
        R_teorica = SE3.Ry(angolo_y_teorico).R @ Rd_fisso

        # Estraiamo le rotazioni
        _, _, T_dls = forward_kinematics_chain(q_liss[i])
        R_dls = T_dls[:3, :3]
        _, _, T_real = forward_kinematics_chain(q_real_zoom[i])
        R_real = T_real[:3, :3]

        # 1. Errore Geometrico (DLS vs Teoria)
        e_ori_dls = 0.5 * (np.cross(R_dls[:,0], R_teorica[:,0]) +
                           np.cross(R_dls[:,1], R_teorica[:,1]) +
                           np.cross(R_dls[:,2], R_teorica[:,2]))
        err_ori_geometria_dls_zoom.append(np.linalg.norm(e_ori_dls) * (180.0 / np.pi))

        # 2. Errore di Tracking (Reale vs DLS)
        e_ori_trk = 0.5 * (np.cross(R_real[:,0], R_dls[:,0]) +
                           np.cross(R_real[:,1], R_dls[:,1]) +
                           np.cross(R_real[:,2], R_dls[:,2]))
        err_ori_tracking_dinamico_zoom.append(np.linalg.norm(e_ori_trk) * (180.0 / np.pi))

        # 3. Errore Totale (Reale vs Teoria)
        e_ori_tot = 0.5 * (np.cross(R_real[:,0], R_teorica[:,0]) +
                           np.cross(R_real[:,1], R_teorica[:,1]) +
                           np.cross(R_real[:,2], R_teorica[:,2]))
        err_ori_totale_zoom.append(np.linalg.norm(e_ori_tot) * (180.0 / np.pi))

    err_ori_geometria_dls_zoom = np.array(err_ori_geometria_dls_zoom)
    err_ori_tracking_dinamico_zoom = np.array(err_ori_tracking_dinamico_zoom)
    err_ori_totale_zoom = np.array(err_ori_totale_zoom)

    plt.figure(figsize=(10, 5))
    plt.plot(t_zoom, err_ori_totale_zoom, 'b', lw=2, label='Errore Totale Orientazione')
    plt.plot(t_zoom, err_ori_geometria_dls_zoom, 'r--', lw=1.5, label='Deviazione Cinematica (DLS)')
    plt.title('Analisi Errori di Orientazione (Focus Traiettoria)')
    plt.xlabel('Tempo [s]')
    plt.ylabel('Errore [deg]')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ==============================================================================
    # ANALISI ERRORE DI TRACKING DINAMICO (CLIK vs REALTÀ)
    # ==============================================================================
    print("Calcolo dell'Errore di Tracking (Computed Torque)...")

    err_pos_tracking = np.zeros(total_steps)
    err_ori_tracking = np.zeros(total_steps)

    # Calcoliamo l'errore punto per punto usando la cinematica diretta
    for i in range(total_steps):
        # 1. Riferimento comandato dal CLIK (include la schivata ostacoli)
        _, _, T_clik = forward_kinematics_chain(Q_ref[i])
        p_clik = T_clik[:3, 3]
        R_clik = T_clik[:3, :3]
        
        # 2. Posizione reale raggiunta dal robot (Dinamica CTC)
        _, _, T_real = forward_kinematics_chain(q_real[i])
        p_real = T_real[:3, 3]
        R_real = T_real[:3, :3]
        
        # 3. Errore di Posizione (in metri)
        err_pos_tracking[i] = np.linalg.norm(p_clik - p_real)
        
        # 4. Errore di Orientazione (convertito in gradi)
        e_o = 0.5 * (np.cross(R_real[:,0], R_clik[:,0]) + 
                    np.cross(R_real[:,1], R_clik[:,1]) + 
                    np.cross(R_real[:,2], R_clik[:,2]))
        err_ori_tracking[i] = np.linalg.norm(e_o) * (180.0 / np.pi)

    # --- PLOT DEGLI ERRORI DI TRACKING ---
    t_tot = np.linspace(0, (total_steps-1)*dt, total_steps)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

    # Grafico 1: Errore di Posizione
    ax1.plot(t_tot, err_pos_tracking * 1000, 'b-', lw=2, label='Errore Inseguimento CTC')
    ax1.set_title("Errore di Tracking di Posizione (Realtà vs Riferimento CLIK)")
    ax1.set_xlabel("Tempo [s]")
    ax1.set_ylabel("Errore [mm]")
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend()

    # Evidenziamo i momenti degli ostacoli (circa a 12s e 18s, a seconda delle tue velocità)
    ax1.axvspan(11, 14, color='red', alpha=0.1, label='Zona Ostacolo 1')
    ax1.axvspan(17, 20, color='orange', alpha=0.1, label='Zona Ostacolo 2')
    ax1.legend()

    # Grafico 2: Errore di Orientazione
    ax2.plot(t_tot, err_ori_tracking, 'g-', lw=2, label='Errore Orientamento CTC')
    ax2.set_title("Errore di Tracking di Orientazione (Realtà vs Riferimento CLIK)")
    ax2.set_xlabel("Tempo [s]")
    ax2.set_ylabel("Errore [Gradi]")
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend()

    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    colors = ['r', 'g', 'b', 'c', 'm', 'y']
    tau_zoom = tau_hist[i1:i2, :]
    for j in range(6):
        plt.plot(t_zoom, tau_zoom[:,j], color=colors[j], label=f'Giunto {j+1}')
    plt.title('Dettaglio Coppie Motori (Torque)')
    plt.ylabel('Coppia [Nm]')
    plt.xlabel('Tempo [s]')
    plt.legend(loc='upper right', ncol=3)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 8))
    plt.subplot(2, 1, 1)
    plt.plot(t_zoom, manip_zoom, color='purple')
    plt.title('Indice di Manipolabilità di Yoshikawa (Fase Traiettoria)')
    plt.ylabel('w')
    plt.grid(True)
    plt.subplot(2, 1, 2)
    plt.plot(t_zoom, cond_zoom, color='orange')
    plt.yscale('log')
    plt.title('Numero di Condizionamento (Scala Log)')
    plt.ylabel('cond(J)')
    plt.xlabel('Tempo [s]')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # ==============================================================================
    # DISEGNO DELLE SFERE OSTACOLO (Struttura Multi-Ostacolo)
    # ==============================================================================
    u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]

    for idx, obs in enumerate(ostacoli):
        p_c = obs['pos']
        r_i = obs['R_infl']
        
        # Generiamo la geometria della sfera corrente
        x_sph = p_c[0] + r_i * np.cos(u) * np.sin(v)
        y_sph = p_c[1] + r_i * np.sin(u) * np.sin(v)
        z_sph = p_c[2] + r_i * np.cos(v)
        
        # Mettiamo la label della legenda solo al primo per non duplicarla
        lbl = 'Area Ostacoli' if idx == 0 else ""
        ax.plot_wireframe(x_sph, y_sph, z_sph, color="r", alpha=0.1, label=lbl)
    # ------------------------------------

    
    ax.plot(target_xyz_dls_zoom[:,0], target_xyz_dls_zoom[:,1], target_xyz_dls_zoom[:,2], 'g-', lw=2, label='Traiettoria DLS', alpha=0.8)
    ax.plot(x_real_zoom[:,0], x_real_zoom[:,1], x_real_zoom[:,2], 'b', alpha=0.6, label='Robot Reale')
    
    ax.set_title('Confronto 3D: Traiettoria Rettilinea con Scavalcamento Ostacolo')
    ax.legend()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(t_v_zoom, v_norm_zoom, 'b')
    plt.title('Velocità Punta Robot (Fase Traiettoria)')
    plt.ylabel('Velocità [m/s]')
    plt.xlabel('Tempo [s]')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# ==============================================================================
# 9. ANIMAZIONE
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

        p_home = forward_kinematics_chain(q_home)[2][:3, 3]
        p_pick = forward_kinematics_chain(q_pick)[2][:3, 3]
        ax.plot([p_home[0]], [p_home[1]], [p_home[2]], 'go', markersize=8, label='Punto Home/Ritorno')
        ax.plot([p_pick[0]], [p_pick[1]], [p_pick[2]], 'g*', markersize=12, label='Punto di Pick')

        ax.plot(target_xyz_full[i1:i2,0], target_xyz_full[i1:i2,1], target_xyz_full[i1:i2,2], 'r-', lw=2, label='Lissajous Teorica')

        # --- AGGIUNGI GLI OSTACOLI AL VIDEO (Multi-Ostacolo) ---
        u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
        for idx, obs in enumerate(ostacoli):
            p_c = obs['pos']
            r_i = obs['R_infl']
            x_sph = p_c[0] + r_i * np.cos(u) * np.sin(v)
            y_sph = p_c[1] + r_i * np.sin(u) * np.sin(v)
            z_sph = p_c[2] + r_i * np.cos(v)
            
            # La label la mettiamo solo sulla prima sfera, così la legenda resta pulita
            lbl = 'Area Ostacoli' if idx == 0 else ""
            ax.plot_wireframe(x_sph, y_sph, z_sph, color="r", alpha=0.1, label=lbl)

        line, = ax.plot([], [], [], 'k-o', lw=4, label='Robot')
        trail, = ax.plot([], [], [], 'b-', lw=2, alpha=0.8, label='Scia Reale')

        ax.legend()

        ee_path = np.array([forward_kinematics_chain(q_val)[2][:3, 3] for q_val in q_data])

        def update(frame):
            pts, _, _ = forward_kinematics_chain(q_data[frame])
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]; zs = [p[2] for p in pts]
            line.set_data(xs, ys); line.set_3d_properties(zs)

            trail.set_data(ee_path[:frame+1, 0], ee_path[:frame+1, 1])
            trail.set_3d_properties(ee_path[:frame+1, 2])

            return line, trail

        return FuncAnimation(fig, update, frames=len(q_data), interval=interval, blit=False)

    ani = anim_func(q_real[::50], interval=40)

    from IPython.display import HTML, display
    display(HTML(ani.to_jshtml()))

    # Istanziamo esplicitamente il writer video
    video_writer = FFMpegWriter(
        fps=25, 
        extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p']
    )
    
    # Salviamo l'animazione passando l'oggetto writer
    ani.save('robot_simulation.mp4', writer=video_writer)