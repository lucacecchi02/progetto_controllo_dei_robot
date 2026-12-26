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
# 3. GENERAZIONE TRAIETTORIE E MISSIONE (Pick & Place con Ostacolo)
# ==============================================================================

# Generiamo le tempistiche (jtraj)
T_liss = 10.0 
steps_liss = int(T_liss / dt)
t_liss = np.linspace(0, T_liss, steps_liss)

s_traj = rtb.jtraj(np.array([0.0]), np.array([1.0]), t_liss)
s_vec = s_traj.q.flatten()
s_dot_vec = s_traj.qd.flatten()
s_ddot_vec = s_traj.qdd.flatten()

# --- 1. DEFINIZIONE HOME E PICK ---
q_home = np.array([0, -0.5, 0.5, 0, 0.5, 0])

# Facciamo partire il robot sulla destra (Y = -0.15) e un po' più in alto
p_pick_xyz = [0.35, -0.15, 0.25] 
# AGGIUNTA DELL'ANGOLO DI ERRORE
angolo_errore = np.deg2rad(5.0)

# Calcolo T_pick sommando l'errore alla rotazione nominale
T_pick = SE3(*p_pick_xyz) * SE3.Ry(angolo_errore) * SE3.Ry(np.pi/2) 

# Troviamo gli angoli dei giunti per il Pick tramite Cinematica Inversa
sol_pick = robot.ikine_LM(T_pick, q0=q_home)
q_pick = np.unwrap(np.vstack([q_home, sol_pick.q]), axis=0)[1]

# --- 2. DEFINIZIONE MISSIONE (P_start -> P_end con Ostacolo) ---
p_start = np.array(p_pick_xyz) 

# Movimento puramente LATERALE (Orizzontale): incrementiamo solo la Y di 30 cm
p_end = p_start + np.array([0.0, 0.30, 0.0]) 

# --- 2. DEFINIZIONE MISSIONE (Traiettoria Circolare) ---
c_x, c_y, c_z = 0.35, 0.0, 0.25  # Centro del cerchio
R_circ = 0.15                    # Raggio di 15 cm

# Il robot parte da Y = -0.15 (cioè a -90 gradi sul cerchio trigonometrico)
# Piazziamo l'ostacolo esattamente a Y = +0.15 (a +90 gradi, cioè a metà del percorso)
ostacoli = [
    {
        'pos': np.array([c_x, c_y + R_circ, c_z]), 
        'R_infl': 0.05,       # Mettiamo un muro abbastanza compatto
        'eta': 0.15           # Spinta decisa
    }
]

# --- 3. PIANIFICAZIONE ORIENTAZIONE ---
tilt_start = np.pi/2           # Parte puntando in basso
tilt_end   = np.pi/2 - np.pi/4 # Arriva inclinato di 45 gradi

# --- 4. INIZIALIZZAZIONE PER IL CICLO FOR ---
# Il robot inizia la traiettoria trovandosi in q_pick
q_curr = q_pick.copy()
dq_curr = np.zeros(6)

q_liss = np.zeros((steps_liss, 6))
dq_liss_kin = np.zeros((steps_liss, 6))
ddq_liss_kin = np.zeros((steps_liss, 6))

Kp_kin = np.eye(6) * 400.0
Kd_kin = np.eye(6) * 40.0
J_prev = differential_kinematics(q_curr)

print("Calcolo IK Traiettoria (CLIK 2° ORDINE con Evitamento Ostacoli)...")

for i in range(steps_liss):
    s = s_vec[i]
    s_dot = s_dot_vec[i]
    s_ddot = s_ddot_vec[i]

# --- 1. RIFERIMENTI TRAIETTORIA CIRCOLARE ---
    # L'angolo theta va da -pi/2 (per partire dal punto di Pick) a +3pi/2 (un giro completo)
    theta = -np.pi/2 + (2 * np.pi * s)
    dtheta_ds = 2 * np.pi
    
    # Posizione Desiderata (Cerchio sul piano XY)
    p_des = np.array([
        c_x + R_circ * np.cos(theta),
        c_y + R_circ * np.sin(theta),
        c_z
    ])

    # Velocità
    v_linear = np.array([
        -R_circ * np.sin(theta) * dtheta_ds * s_dot,
        R_circ * np.cos(theta) * dtheta_ds * s_dot,
        0.0
    ])

    # Accelerazione (Derivata del prodotto e regola della catena)
    a_linear = np.array([
        -R_circ * np.cos(theta) * (dtheta_ds * s_dot)**2 - R_circ * np.sin(theta) * dtheta_ds * s_ddot,
        -R_circ * np.sin(theta) * (dtheta_ds * s_dot)**2 + R_circ * np.cos(theta) * dtheta_ds * s_ddot,
        0.0
    ])
    _, _, T_curr_mat = forward_kinematics_chain(q_curr)
    p_curr = T_curr_mat[:3, 3]
    Rc = T_curr_mat[:3, :3]

    # --- 2. CAMPI POTENZIALI (EVITAMENTO MULTI-OSTACOLO CON SCAVALCAMENTO) ---
    a_avoid_tot = np.zeros(3) # Inizializziamo il vettore repulsivo totale a zero

    # Cicliamo su tutti gli ostacoli
    for obs in ostacoli:
        p_obs_curr = obs['pos']
        R_infl_curr = obs['R_infl']
        eta_rep_curr = obs['eta']
        
        dist_vec = p_curr - p_obs_curr
        dist = np.linalg.norm(dist_vec)
        
        if dist < R_infl_curr:
            # Calcolo intensità repulsiva standard
            mag_rep = eta_rep_curr * (1.0/dist - 1.0/R_infl_curr) * (1.0/dist**2)
            f_rep = mag_rep * (dist_vec / dist)
            
            # VORTICE UNIVERSALE BASATO SULLA VELOCITÀ
            dir_to_obs = p_obs_curr - p_curr 
            
            # Se il prodotto scalare è positivo, stiamo andando contro questo specifico ostacolo
            if np.dot(v_linear, dir_to_obs) > 0:
                f_vortex = np.cross(f_rep, np.array([0.0, 0.0, 1.0]))
                a_avoid_tot += f_rep + 0.15 * f_vortex
            else:
                a_avoid_tot += f_rep

    # Sommiamo TUTTE le deviazioni all'accelerazione nominale
    a_linear_tot = a_linear + a_avoid_tot

    # --- 3. RIFERIMENTI ORIENTAZIONE (Interpolazione Fluida) ---
    # L'angolo attuale è una transizione lineare governata dalla legge di moto s
    tilt_curr = tilt_start + (tilt_end - tilt_start) * s
    
    # Derivata prima: velocità angolare
    vel_ang_y = (tilt_end - tilt_start) * s_dot
    
    # Derivata seconda: accelerazione angolare
    accel_ang_y = (tilt_end - tilt_start) * s_ddot

    # Matrice di rotazione desiderata all'istante i
    Rd_target = SE3.Ry(tilt_curr).R

    # Assembliamo i vettori 3D
    v_angular = np.array([0.0, vel_ang_y, 0.0])
    a_angular = np.array([0.0, accel_ang_y, 0.0])

    # Uniamo posizione e orientazione per il CLIK
    dx_d = np.concatenate([v_linear, v_angular])
    ddx_d = np.concatenate([a_linear_tot, a_angular])

   


    Rc = T_curr_mat[:3, :3]

    J_curr = differential_kinematics(q_curr)
    if i == 0:
        J_dot = np.zeros((6,6))
    else:
        J_dot = (J_curr - J_prev) / dt
    J_prev = J_curr.copy()

    e_pos = p_des - p_curr
    e_ori = 0.5 * (np.cross(Rc[:,0], Rd_target[:,0]) +
                   np.cross(Rc[:,1], Rd_target[:,1]) +
                   np.cross(Rc[:,2], Rd_target[:,2]))
    e = np.concatenate([e_pos, e_ori])

    x_dot_curr = J_curr @ dq_curr
    e_dot = dx_d - x_dot_curr


    # --- LEGGE DI CONTROLLO 2° ORDINE ---
    a_des_tot = ddx_d + Kd_kin @ e_dot + Kp_kin @ e
    J_dls = damped_pinv(J_curr)
    ddq_curr = J_dls @ (a_des_tot - J_dot @ dq_curr)

    q_liss[i] = q_curr.copy()
    dq_liss_kin[i] = dq_curr.copy()
    ddq_liss_kin[i] = ddq_curr.copy()

    dq_curr = dq_curr + ddq_curr * dt
    q_curr = q_curr + dq_curr * dt

dq_liss = dq_liss_kin.copy()
dq_liss[0] = np.zeros(6)
dq_liss[-1] = np.zeros(6)

ddq_liss = ddq_liss_kin.copy()
ddq_liss[0] = np.zeros(6)
ddq_liss[-1] = np.zeros(6)

# ------------------------------------------------------------------------------
# FASI DI POSTURA
# ------------------------------------------------------------------------------

T_app = 3.0
steps_app = int(T_app/dt)
t_app_vec = np.linspace(0, T_app, steps_app)

q_app   = np.tile(q_pick, (steps_app, 1))
qd_app  = np.zeros((steps_app, 6))
qdd_app = np.zeros((steps_app, 6))

Q_ref   = np.vstack([q_app,   q_liss])
Qd_ref  = np.vstack([qd_app,  dq_liss])
Qdd_ref = np.vstack([qdd_app, ddq_liss])

idx_start_liss = steps_app
idx_end_liss   = steps_app + steps_liss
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
# 7. CALCOLO DEGLI ERRORI E DATI PER I PLOT (IL TUO BLOCCO ORIGINALE)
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

    # --- NUOVA TRAIETTORIA TEORICA PER I GRAFICI (Cerchio) ---
    traj_teorica_zoom = []
    for s in s_vec:
        theta_teo = -np.pi/2 + (2 * np.pi * s)
        p_teo = np.array([
            c_x + R_circ * np.cos(theta_teo),
            c_y + R_circ * np.sin(theta_teo),
            c_z
        ])
        traj_teorica_zoom.append(p_teo)
    traj_teorica_zoom = np.array(traj_teorica_zoom)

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
    
    # Riprendiamo gli angoli definiti per la missione
    tilt_start = np.pi/2
    tilt_end   = np.pi/2 - np.pi/4

    for i in range(steps_liss):
        s = s_vec[i]
        
        # --- NUOVA R_TEORICA (Interpolazione lineare dell'angolo) ---
        tilt_curr = tilt_start + (tilt_end - tilt_start) * s
        R_teorica = SE3.Ry(tilt_curr).R

        # Estraiamo la rotazione calcolata dal CLIK
        _, _, T_dls = forward_kinematics_chain(q_liss[i])
        R_dls = T_dls[:3, :3]

        # Estraiamo la rotazione reale del robot dal Computed Torque
        _, _, T_real = forward_kinematics_chain(q_real_zoom[i])
        R_real = T_real[:3, :3]

        # 1. Errore DLS vs Teoria
        e_ori_dls = 0.5 * (np.cross(R_dls[:,0], R_teorica[:,0]) +
                           np.cross(R_dls[:,1], R_teorica[:,1]) +
                           np.cross(R_dls[:,2], R_teorica[:,2]))
        err_ori_geometria_dls_zoom.append(np.linalg.norm(e_ori_dls) * (180.0 / np.pi))

        # 2. Errore Realtà vs DLS
        e_ori_trk = 0.5 * (np.cross(R_real[:,0], R_dls[:,0]) +
                           np.cross(R_real[:,1], R_dls[:,1]) +
                           np.cross(R_real[:,2], R_dls[:,2]))
        err_ori_tracking_dinamico_zoom.append(np.linalg.norm(e_ori_trk) * (180.0 / np.pi))

        # 3. Errore Totale (Realtà vs Teoria)
        e_ori_tot = 0.5 * (np.cross(R_real[:,0], R_teorica[:,0]) +
                           np.cross(R_real[:,1], R_teorica[:,1]) +
                           np.cross(R_real[:,2], R_teorica[:,2]))
        err_ori_totale_zoom.append(np.linalg.norm(e_ori_tot) * (180.0 / np.pi))

    err_ori_geometria_dls_zoom = np.array(err_ori_geometria_dls_zoom)
    err_ori_tracking_dinamico_zoom = np.array(err_ori_tracking_dinamico_zoom)
    err_ori_totale_zoom = np.array(err_ori_totale_zoom)

    plt.figure(figsize=(10, 5))
    plt.plot(t_zoom, err_ori_totale_zoom, 'b', lw=2, label='Errore Orientazione Totale')
    plt.plot(t_zoom, err_ori_geometria_dls_zoom, 'r--', lw=2, label='Deviazione DLS Orientazione')
    plt.title('Errore di Tracciamento Angolare (Tilt)')
    plt.xlabel('Tempo [s]')
    plt.ylabel('Errore Angolare [Gradi]')
    plt.legend()
    plt.grid(True)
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
    
# --- AGGIUNTA DELLE SFERE OSTACOLO (Multi-Ostacolo) ---
    u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
    
    for idx, obs in enumerate(ostacoli):
        p_obs_curr = obs['pos']
        R_infl_curr = obs['R_infl']
        
        x_sph = p_obs_curr[0] + R_infl_curr * np.cos(u) * np.sin(v)
        y_sph = p_obs_curr[1] + R_infl_curr * np.sin(u) * np.sin(v)
        z_sph = p_obs_curr[2] + R_infl_curr * np.cos(v)
        
        # Mettiamo la label nella legenda solo per la prima sfera per evitare duplicati
        label_str = 'Area Ostacolo' if idx == 0 else ""
        ax.plot_wireframe(x_sph, y_sph, z_sph, color="r", alpha=0.1, label=label_str)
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

        # --- AGGIUNGI L'OSTACOLO ANCHE AL VIDEO ---
        ax.plot_wireframe(x_sph, y_sph, z_sph, color="r", alpha=0.1)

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