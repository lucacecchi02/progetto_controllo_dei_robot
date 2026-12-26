import numpy as np
import matplotlib.pyplot as plt
import roboticstoolbox as rtb
from spatialmath import SE3
from matplotlib.animation import FuncAnimation
from scipy.signal import savgol_filter
import imageio_ffmpeg

# Lasciamo che sia il pacchetto a fornire il percorso esatto a Matplotlib
plt.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
# Aumentiamo limite memoria per video lunghi
plt.rcParams['animation.embed_limit'] = 100.0

CONTROL='LI_SLOTINE'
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

# Inerzie vere (INTRINSECHE) per il Caso 3
Ixx_vero = 0.05
Iyy_vero = 0.06
Izz_vero = 0.05

# CALCOLO DELLE INERZIE TOTALI (Rispetto al polso del robot)
Ixx_target = Ixx_vero + massa_vera * (sbalzo_y_vero**2 + sbalzo_z_vero**2)
Iyy_target = Iyy_vero + massa_vera * (sbalzo_x_vero**2 + sbalzo_z_vero**2)
Izz_target = Izz_vero + massa_vera * (sbalzo_x_vero**2 + sbalzo_y_vero**2)

I6_originale = robot_real.links[5].I.copy()
robot_real.payload(0.0, [0, 0, 0])
robot_ctrl.payload(0.0, [0, 0, 0])

# ==============================================================================
# 3. GENERAZIONE TRAIETTORIA PE SINCRONIZZATA CON FADE-IN
# ==============================================================================
dt = 0.0005
T_pe = 40.0
steps_pe = int(T_pe / dt)
t_pe_vec = np.linspace(0, T_pe, steps_pe)
wf = 2 * np.pi / 20

# Centro di lavoro PE
q0_center = np.array([0, -0.2, 0.2, 0, 0.5, 0])

# --- LA FRIZIONE (Envelope di 2 secondi Fade-IN e Fade-OUT) ---
T_fade = 2.0
envelope = np.ones(steps_pe)
for i in range(steps_pe):
    t = t_pe_vec[i]
    
    # Fade-IN: Accelerazione dolce nei primi 2 secondi
    if t < T_fade:
        envelope[i] = 0.5 * (1 - np.cos(np.pi * (t / T_fade)))
        
    # Fade-OUT: Decelerazione dolce negli ultimi 2 secondi
    elif t > (T_pe - T_fade):
        envelope[i] = 0.5 * (1 - np.cos(np.pi * ((T_pe - t) / T_fade)))

# ==============================================================================
# Generazione serie di Fourier "RICCA" con Derivate ANALITICHE ESATTE (Regola del Prodotto)
# ==============================================================================
q_pe_ref = np.zeros((steps_pe, 6))
dq_pe = np.zeros((steps_pe, 6))
ddq_pe = np.zeros((steps_pe, 6))

for i in range(steps_pe):
    t = t_pe_vec[i]
    
    # 1. Calcolo Inviluppo (Fade-IN, Regime, Fade-OUT) e le sue DERIVATE ANALITICHE
    if t < T_fade:
        # FASE 1: Fade-IN
        env    = 0.5 * (1 - np.cos(np.pi * t / T_fade))
        env_d  = 0.5 * (np.pi / T_fade) * np.sin(np.pi * t / T_fade)
        env_dd = 0.5 * (np.pi / T_fade)**2 * np.cos(np.pi * t / T_fade)
        
    elif t > (T_pe - T_fade):
        # FASE 3: Fade-OUT
        tau = (T_pe - t) / T_fade
        env    = 0.5 * (1 - np.cos(np.pi * tau))
        env_d  = -0.5 * (np.pi / T_fade) * np.sin(np.pi * tau)
        env_dd = 0.5 * (np.pi / T_fade)**2 * np.cos(np.pi * tau)
        
    else:
        # FASE 2: Regime
        env    = 1.0
        env_d  = 0.0
        env_dd = 0.0

    # 2. Calcolo componente base di Fourier (Senza Inviluppo)
    f    = np.zeros(6)
    f_d  = np.zeros(6)
    f_dd = np.zeros(6)

# --- GIUNTO 0 (Frequenze: 2, 5 | Ampiezze: 0.5, 0.2) ---
    f[0]    = 0.5 * np.sin(2 * wf * t) + 0.2 * (np.cos(5 * wf * t) - 1.0)
    f_d[0]  = 0.5 * (2 * wf) * np.cos(2 * wf * t) - 0.2 * (5 * wf) * np.sin(5 * wf * t)
    f_dd[0] = -0.5 * (2 * wf)**2 * np.sin(2 * wf * t) - 0.2 * (5 * wf)**2 * np.cos(5 * wf * t)

    # --- GIUNTO 1 (Frequenze: 3, 7 | Ampiezze originali: 0.4, 0.2) ---
    f[1]    = 0.4 * np.sin(3 * wf * t) - 0.2 * (np.cos(7 * wf * t) - 1.0)
    f_d[1]  = 0.4 * (3 * wf) * np.cos(3 * wf * t) + 0.2 * (7 * wf) * np.sin(7 * wf * t)
    f_dd[1] = -0.4 * (3 * wf)**2 * np.sin(3 * wf * t) + 0.2 * (7 * wf)**2 * np.cos(7 * wf * t)

    # --- GIUNTO 2 (Frequenze: 5, 11 | Ampiezze originali: 0.4, 0.2) ---
    f[2]    = 0.4 * np.sin(5 * wf * t) + 0.2 * (np.cos(11 * wf * t) - 1.0)
    f_d[2]  = 0.4 * (5 * wf) * np.cos(5 * wf * t) - 0.2 * (11 * wf) * np.sin(11 * wf * t)
    f_dd[2] = -0.4 * (5 * wf)**2 * np.sin(5 * wf * t) - 0.2 * (11 * wf)**2 * np.cos(11 * wf * t)

    # --- GIUNTO 3 ---
    f[3]    = 0.8 * np.sin(5 * wf * t) + 0.6 * (np.cos(11 * wf * t) - 1.0) + 0.4 * np.sin(19 * wf * t)
    f_d[3]  = 0.8 * 5*wf * np.cos(5 * wf * t) - 0.6 * 11*wf * np.sin(11 * wf * t) + 0.4 * 19*wf * np.cos(19 * wf * t)
    f_dd[3] = -0.8 * (5*wf)**2 * np.sin(5 * wf * t) - 0.6 * (11*wf)**2 * np.cos(11 * wf * t) - 0.4 * (19*wf)**2 * np.sin(19 * wf * t)

    # --- GIUNTO 4 ---
    f[4]    = 0.7 * np.sin(7 * wf * t) + 0.5 * (np.cos(13 * wf * t) - 1.0) + 0.3 * np.sin(21 * wf * t)
    f_d[4]  = 0.7 * 7*wf * np.cos(7 * wf * t) - 0.5 * 13*wf * np.sin(13 * wf * t) + 0.3 * 21*wf * np.cos(21 * wf * t)
    f_dd[4] = -0.7 * (7*wf)**2 * np.sin(7 * wf * t) - 0.5 * (13*wf)**2 * np.cos(13 * wf * t) - 0.3 * (21*wf)**2 * np.sin(21 * wf * t)

    # --- GIUNTO 5 ---
    f[5]    = 1.0 * np.sin(9 * wf * t) + 0.8 * (np.cos(17 * wf * t) - 1.0) + 0.4 * np.sin(23 * wf * t)
    f_d[5]  = 1.0 * 9*wf * np.cos(9 * wf * t) - 0.8 * 17*wf * np.sin(17 * wf * t) + 0.4 * 23*wf * np.cos(23 * wf * t)
    f_dd[5] = -1.0 * (9*wf)**2 * np.sin(9 * wf * t) - 0.8 * (17*wf)**2 * np.cos(17 * wf * t) - 0.4 * (23*wf)**2 * np.sin(23 * wf * t)

    # 3. APPLICAZIONE REGOLA DEL PRODOTTO PER TUTTI I GIUNTI
    for j in range(6):
        q_pe_ref[i, j] = q0_center[j] + (f[j] * env)
        dq_pe[i, j]    = (f_d[j] * env) + (f[j] * env_d)
        ddq_pe[i, j]   = (f_dd[j] * env) + (2 * f_d[j] * env_d) + (f[j] * env_dd)

# ==============================================================================
# --- CALCOLO DEL PUNTO DI PICK CON OFFSET (VIA JACOBIANO) ---
# ==============================================================================
print("Calcolo q_pick con offset spaziale tramite Jacobiano (Anti-Ribaltamento)...")

# L'offset che vuoi applicare al tool
dx = np.array([-0.04, 0.0, 0.04])           # 5.6 cm totali
angolo_errore = np.deg2rad(5.0)             # 5 gradi su Y
domega = np.array([0.0, angolo_errore, 0.0])

# Uniamo velocità lineari e angolari in un singolo "twist" spaziale (6x1)
twist = np.hstack((dx, domega))

# Usiamo la pseudo-inversa dello Jacobiano per mappare il salto cartesiano sui giunti
# Questo GARANTISCE che non ci siano salti di configurazione (es. polso ribaltato)
J_ee = robot_ctrl.jacobe(q_pe_ref[0])
dq_offset = np.linalg.pinv(J_ee) @ twist

# Il nostro q_pick finale, vicinissimo a q_pe_ref[0] ma esattamente sfasato
q_pick = q_pe_ref[0] + dq_offset
print(f"Vettore q_pick per la slide: {np.round(q_pick, 4).tolist()}")
print(f"Vettore q_0 per la slide: {np.round(q_pe_ref[0], 4).tolist()}")

# Per sicurezza mentale, stampa la differenza sui giunti
print(f"Delta Giunti (q_pick - q_pe_start): {np.round(dq_offset, 3)} rad")

# ==============================================================================
# FASI ANDATA E RITORNO (SETPOINT A GRADINO)
# ==============================================================================
q_home = np.array([0, -0.5, 0.5, 0, 0.5, 0])

# FASE ANDATA (3 secondi in cui il riferimento è fisso su q_pick)
# Il robot fisico partirà da q_home e il PD lo "tirerà" verso q_pick
T_app = 3.0
steps_app = int(T_app/dt)
q_app = np.tile(q_pick, (steps_app, 1))
qd_app = np.zeros((steps_app, 6))
qdd_app = np.zeros((steps_app, 6))

# FASE RITORNO (3 secondi in cui il riferimento è fisso su q_home)
T_ret = 3.0
steps_ret = int(T_ret/dt)
q_ret = np.tile(q_home, (steps_ret, 1))
qd_ret = np.zeros((steps_ret, 6))
qdd_ret = np.zeros((steps_ret, 6))

# ==============================================================================
# UNIONE TOTALE E SINCRONIZZAZIONE SICURA
# ==============================================================================
# vstack ora unirà matrici perfettamente compatibili
Q_ref   = np.vstack([q_app,   q_pe_ref,   q_ret])
Qd_ref  = np.vstack([qd_app,  dq_pe,      qd_ret])
Qdd_ref = np.vstack([qdd_app, ddq_pe,     qdd_ret])

# Riaffermiamo i total steps in base alla matrice DEFINITIVA creata
total_steps  = len(Q_ref)
idx_start_pe = steps_app            # Esattamente a 3.0s
idx_end_pe   = steps_app + steps_pe # Esattamente a 43.0s

# Stampa di debug 
print(f"Dimensioni Verificate -> Q_ref: {Q_ref.shape}, Qd_ref: {Qd_ref.shape}")
assert len(Q_ref) == len(Qd_ref), "Errore critico nelle dimensioni!"
print(f"\n--- DEBUG MEMORIA ---")
print(f"Righe Q_ref:       {len(Q_ref)}")
print(f"Righe Qd_ref:      {len(Qd_ref)}")
print(f"---------------------\n")
# ==============================================================================
# 4. SETUP CONTROLLORE SLOTINE-LI (TEST PE TOTALE)
# ==============================================================================
pi_hat = np.zeros(10)

# Matrice Gamma
if CONTROL == 'BACKSTEPPING':

    Gamma = np.diag([
        2,                 # [0] Massa (La lasciamo veloce)
        0.018, 0.017, 0.0352,    # [1-3] Baricentri
        0.01, 0.02, 0.002,    # [4-6] Inerzie
        0.0, 0.0, 0.0        # [7-9] Prodotti spenti
    ])

elif CONTROL == 'LI_SLOTINE':


    Gamma = np.diag([
        1.7,                 # [0] Massa 
        0.03, 0.0135, 0.045,   # [1-3] Baricentri
        0.031, 0.02, 0.008, # [4-6] Inerzie
        0.0, 0.0, 0.0        # [7-9] Prodotti spenti
    ])

# --- GUADAGNI: TUNING ---
# J1[0], J2[1], J3[2], J4[3], J5[4], J6[5]

# Lambda: J1, J4, J6 alti (35/20/20) - J2, J3, J5 abbassati per non saturare
Lambda = np.diag([35.0, 20.0, 18.0, 20.0, 13.0, 20.0])

# Kd: J1, J4, J6 alti (40/30/30) - J2, J3, J5 abbassati per lo smorzamento
Kd     = np.diag([40.0, 25.0, 22.0, 30.0, 18.0, 30.0])

if CONTROL == 'BACKSTEPPING':
    K1_bs = np.diag([115.0, 115.0, 115.0, 15.0, 15.0, 15.0])
# --- SOLO BACKSTEPPING ---
# Diamo un proporzionale puro leggermente più alto per accompagnare il 30
K1_bs = np.diag([115.0, 115.0, 115.0, 11.0, 11.0, 11.0])

# Guadagni per il PD_GRAV
Kp_pd = np.diag([280.0, 280.0, 280.0, 12.0, 12.0, 12.0])
Kd_pd = np.diag([55.0, 60.0, 55.0, 2.5, 2.5, 2.5])

# ==============================================================================
# 5. FORWARD DYNAMICS (Fisica: Presa e Rilascio esatti)
# ==============================================================================
def forward_dynamics(q, dq, tau, step_idx):
    if step_idx == idx_start_pe:
        # Il robot PRENDE il pezzo
        robot_real.payload(massa_vera, [sbalzo_x_vero, sbalzo_y_vero, sbalzo_z_vero])
        nuova_inerzia = I6_originale.copy()
        nuova_inerzia[0, 0] += Ixx_vero
        nuova_inerzia[1, 1] += Iyy_vero
        nuova_inerzia[2, 2] += Izz_vero
        robot_real.links[5].I = nuova_inerzia

    if step_idx == idx_end_pe:
        # Il robot RILASCIA il pezzo
        robot_real.payload(0.0, [0, 0, 0])
        robot_real.links[5].I = I6_originale

    return robot_real.accel(q, dq, tau)

# ==============================================================================
# 6. MAIN LOOP (Sincronizzazione Controllore con la realtà)
# ==============================================================================
if __name__ == "__main__":
    # --- PARTENZA DA HOME ---
    q = q_home.copy()
    dq = np.zeros(6)

    q_real, x_real, tau_hist, pi_hat_hist = [], [], [], []

    pi_hat = np.zeros(10)
    pi_hat_dot = np.zeros(10)

    print(f"Simulazione Adattiva in corso... Durata: {total_steps*dt:.1f}s")

    for i in range(total_steps):
        e = Q_ref[i] - q
        de = Qd_ref[i] - dq
        s = de + Lambda @ e

        dq_r = Qd_ref[i] + Lambda @ e
        ddq_r = Qdd_ref[i] + Lambda @ de

        Y_payload = get_payload_regressor(robot_ctrl, q, dq, dq_r, ddq_r)

        # --- ARCHITETTURA IBRIDA ---
        if i < idx_start_pe:
            # 1. ANDATA: PD_GRAV
            G = robot_ctrl.gravload(q)
            tau = G + Kp_pd @ e + Kd_pd @ de

            pi_hat = np.zeros(10)
            pi_hat_dot = np.zeros(10)

        elif i >= idx_start_pe and i < idx_end_pe:
            # 2. ECCITAZIONE ADATTIVA
            if i == idx_start_pe:
                pi_hat[0] = 0.4
                pi_hat[4:7] = 0.001

            istante_pe = i - idx_start_pe
            if istante_pe < 500:  
                pi_hat_dot = np.zeros(10)
            else:
                tolleranza = 0.007

                # 2. Calcola la grandezza totale dell'errore 's'
                norma_s = np.linalg.norm(s)

                if norma_s > tolleranza:
                    pi_hat_dot = Gamma @ Y_payload.T @ s
                else:
                    pi_hat_dot = np.zeros(10)

            # Aggiornamento per integrazione di Eulero
            pi_hat = pi_hat + pi_hat_dot * dt

            m_est = max(pi_hat[0], 0.01)
            cx_est = pi_hat[1] / m_est
            cy_est = pi_hat[2] / m_est
            cz_est = pi_hat[3] / m_est

            min_Ixx = m_est * (cy_est**2 + cz_est**2)
            min_Iyy = m_est * (cx_est**2 + cz_est**2)
            min_Izz = m_est * (cx_est**2 + cy_est**2)

            pi_hat[0] = np.clip(pi_hat[0], 0.01, 5.0)
            pi_hat[1:4] = np.clip(pi_hat[1:4], -0.2, 0.2)

            I_max = 0.15
            pi_hat[4] = np.clip(pi_hat[4], min_Ixx, I_max)
            pi_hat[5] = np.clip(pi_hat[5], min_Iyy, I_max)
            pi_hat[6] = np.clip(pi_hat[6], min_Izz, I_max)
            pi_hat[7:10] = 0.0



            tau_rob = robot_ctrl.rne(q, dq_r, ddq_r)
            tau_adattivo = Y_payload @ pi_hat

            if CONTROL == 'LI_SLOTINE':

                tau = tau_rob + tau_adattivo + Kd @ s

            elif CONTROL == 'BACKSTEPPING':

                tau = tau_rob + tau_adattivo + Kd @ s + K1_bs @ e

        else:
            # 3. RITORNO: PD_GRAV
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

    target_xyz_full = np.array([robot_real.fkine(q).t for q in Q_ref])
    err = np.linalg.norm(target_xyz_full - x_real, axis=1) * 1000

    # ==============================================================================
    # 7. PLOTTING (SOLO FASE PE)
    # ==============================================================================

    i1 = idx_start_pe
    i2 = idx_end_pe
    t_crop = time[i1:i2]

    # --- MASSA ---
    plt.figure(figsize=(10, 5))
    plt.plot(t_crop, pi_hat_hist[i1:i2, 0], 'b-', lw=2, label='Massa Stimata ($\hat{m}$)')
    plt.axhline(y=massa_vera, color='r', linestyle='--', lw=2, label=f'Massa Reale ({massa_vera} kg)')
    plt.title(f'Apprendimento Adattivo della Massa ({CONTROL})')
    plt.ylabel('Massa [kg]'); plt.xlabel('Tempo [s]')
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

    # --- BARICENTRO ---
    plt.figure(figsize=(10, 5))
    
    # 1. Estrazione sicura della massa stimata nel range temporale di interesse
    m_hat = pi_hat_hist[i1:i2, 0]
    m_hat_safe = np.maximum(m_hat, 1e-6) # Evita divisioni per zero
    
    # 2. Calcolo dei baricentri puri (dividendo i momenti statici per la massa)
    cx_hat = pi_hat_hist[i1:i2, 1] / m_hat_safe
    cy_hat = pi_hat_hist[i1:i2, 2] / m_hat_safe
    cz_hat = pi_hat_hist[i1:i2, 3] / m_hat_safe
    
    # 3. Plot delle coordinate del baricentro
    plt.plot(t_crop, cx_hat, 'c-', lw=2, label='Asse X ($\hat{x}_c$)')
    plt.plot(t_crop, cy_hat, 'y-', lw=2, label='Asse Y ($\hat{y}_c$)')
    plt.plot(t_crop, cz_hat, 'm-', lw=2, label='Asse Z ($\hat{z}_c$)')
    
    # I target sono direttamente gli "sbalzi", senza moltiplicarli per la massa
    valore_vero_x = sbalzo_x_vero
    valore_vero_y = sbalzo_y_vero
    valore_vero_z = sbalzo_z_vero
    
    plt.axhline(y=valore_vero_x, color='c', linestyle=':', lw=2, label=f'Reale X ({valore_vero_x:.3f} m)')
    plt.axhline(y=valore_vero_y, color='y', linestyle=':', lw=2, label=f'Reale Y ({valore_vero_y:.3f} m)')
    plt.axhline(y=valore_vero_z, color='r', linestyle='--', lw=2, label=f'Reale Z ({valore_vero_z:.3f} m)')
    
    plt.title(f'Apprendimento Adattivo della Posizione del Baricentro ({CONTROL})')
    plt.ylabel('Posizione Baricentro [m]')
    plt.xlabel('Tempo [s]')
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ==============================================================================
    # GRAFICO INERZIE 1
    # ==============================================================================
    plt.figure(figsize=(10, 5))
    plt.plot(t_crop, pi_hat_hist[i1:i2, 4], 'r-', lw=1.5, label='Stima Grezza $I_{xx}$')
    plt.plot(t_crop, pi_hat_hist[i1:i2, 5], 'b-', lw=1.5, label='Stima Grezza $I_{yy}$')
    plt.plot(t_crop, pi_hat_hist[i1:i2, 6], 'g-', lw=1.5, label='Stima Grezza $I_{zz}$')

    plt.axhline(y=Ixx_target, color='r', linestyle='--', lw=2, label=f'Target $I_{{xx}}$ ({Ixx_target:.4f})')
    plt.axhline(y=Iyy_target, color='b', linestyle='--', lw=2, label=f'Target $I_{{yy}}$ ({Iyy_target:.4f})')
    plt.axhline(y=Izz_target, color='g', linestyle='--', lw=2, label=f'Target $I_{{zz}}$ ({Izz_target:.4f})')

    plt.ylim(-0.01, I_max + 0.02)
    plt.title(f'Convergenza Parametri Inerziali - DATI GREZZI ({CONTROL})')
    plt.ylabel('Inerzia [kg$\cdot$m$^2$]'); plt.xlabel('Tempo [s]')
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5)); plt.grid(True); plt.tight_layout(); plt.show()


    # ==============================================================================
    # ERRORE CARTESIANO (Componenti X, Y, Z)
    # ==============================================================================
    # Invece della norma, calcoliamo il vettore errore (Target - Reale) in mm
    err_vec = (target_xyz_full[i1:i2] - x_real[i1:i2]) * 1000.0

    soglia_mm = 0.8  # [mm] Soglia sotto la quale l'errore viene forzato a zero 
    
    err_vec_dz = np.zeros_like(err_vec)
    for j in range(3):
        # Mantiene il segno, ma sottrae la soglia. Se il risultato è negativo, va a zero.
        err_vec_dz[:, j] = np.sign(err_vec[:, j]) * np.maximum(0.0, np.abs(err_vec[:, j]) - soglia_mm)

    plt.figure(figsize=(10, 5))
    plt.plot(t_crop, err_vec_dz[:, 0], 'r', lw=1.5, label='Errore asse X')
    plt.plot(t_crop, err_vec_dz[:, 1], 'g', lw=1.5, label='Errore asse Y')
    plt.plot(t_crop, err_vec_dz[:, 2], 'b', lw=1.5, label='Errore asse Z')

    plt.axhline(0, color='k', linewidth=1)
    plt.axvline(x=T_app, color='k', linestyle=':')
    plt.axvline(x=T_app+T_pe, color='k', linestyle=':')
    
    plt.title(f'Errore di Inseguimento Cartesiano - {CONTROL}')
    plt.ylabel('Errore [mm]')
    plt.xlabel('Tempo [s]')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ==============================================================================
    # 7.5 PLOT ERRORE DI ORIENTAZIONE 
    # ==============================================================================
    print("Calcolo Errore di Orientazione (Componenti) per il plot...")
    err_ori_vec_hist = []

    for i in range(total_steps):
        _, _, T_des = forward_kinematics_chain(Q_ref[i])
        _, _, T_real = forward_kinematics_chain(q_real[i])

        R_des = T_des[:3, :3]
        R_real = T_real[:3, :3]

        e_ori = 0.5 * (np.cross(R_real[:,0], R_des[:,0]) +
                       np.cross(R_real[:,1], R_des[:,1]) +
                       np.cross(R_real[:,2], R_des[:,2]))

        err_ori_gradi = e_ori * (180.0 / np.pi)
        err_ori_vec_hist.append(err_ori_gradi)

    err_ori_vec_hist = np.array(err_ori_vec_hist)
    err_ori_plot = err_ori_vec_hist[i1:i2].copy()

    plt.figure(figsize=(10, 5))
    plt.plot(t_crop, err_ori_plot[:, 0], 'r', lw=1.2, alpha=0.9, label='Roll Error (X)')
    plt.plot(t_crop, err_ori_plot[:, 1], 'g', lw=1.2, alpha=0.9, label='Pitch Error (Y)')
    plt.plot(t_crop, err_ori_plot[:, 2], 'b', lw=1.2, alpha=0.9, label='Yaw Error (Z)')

    plt.axhline(0, color='k', linewidth=1)
    plt.axvline(x=T_app, color='k', linestyle=':')
    plt.axvline(x=T_app+T_pe, color='k', linestyle=':')
    
    plt.ylim(-2, 10.0)
    
    plt.title(f'Errore di Orientazione del Polso - {CONTROL}')
    plt.ylabel('Errore [Gradi °]')
    plt.xlabel('Tempo [s]')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    # --- COPPIE MOTORI ---
    plt.figure(figsize=(10, 5))
    colors = ['r', 'g', 'b', 'c', 'm', 'y']
    for j in range(6): plt.plot(t_crop, tau_hist[i1:i2,j], color=colors[j], label=f'Giunto {j+1}')
    plt.title(f'Coppie Motori ({CONTROL}) (Solo Fase PE)')
    plt.ylabel('Coppia [Nm]'); plt.xlabel('Tempo [s]')
    plt.legend(loc='upper right', ncol=3); plt.grid(True); plt.tight_layout(); plt.show()

    # ==============================================================================
    # 8. GRAFICO 3D E ANIMAZIONE
    # ==============================================================================
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(target_xyz_full[:,0], target_xyz_full[:,1], target_xyz_full[:,2], 'r--', label='Riferimento')
    ax.plot(x_real[:,0], x_real[:,1], x_real[:,2], 'b-', label='Reale')
    ax.set_title(f'Confronto Traiettoria 3D ({CONTROL})')
    ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_zlabel('Z [m]')
    ax.legend()
    plt.show()

    print("Generazione Animazione...")
    def anim_func(q_data, interval=20):
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        ax.set_xlim(0.0, 0.7); ax.set_ylim(-0.4, 0.4); ax.set_zlim(0.0, 0.7)
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.view_init(elev=20, azim=135)

        i1 = idx_start_pe
        i2 = idx_end_pe

        ax.plot(target_xyz_full[:i1,0], target_xyz_full[:i1,1], target_xyz_full[:i1,2], 'g--', lw=2, label='Andata')
        ax.plot(target_xyz_full[i1:i2,0], target_xyz_full[i1:i2,1], target_xyz_full[i1:i2,2], 'r-', lw=2, label='Lissajous/PE')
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

    ani = anim_func(q_real[::200], interval=50)
    from IPython.display import HTML, display
    display(HTML(ani.to_jshtml()))


    import matplotlib.animation as animation

    print("Generazione video in corso con FFmpeg...")

    writer = animation.FFMpegWriter(
        fps=25,
        codec='libx264',
        extra_args=['-pix_fmt', 'yuv420p']
    )

    # salvataggio sicuro
    try:
        # Passiamo l'oggetto writer direttamente
        ani.save('robot_simulation.mp4', writer=writer)
        print("Salvataggio completato con successo: robot_simulation.mp4")

    except Exception as e:
        print(f"\nFFmpeg ha riscontrato un problema: {e}")
        print("Ripiego sul salvataggio in formato GIF (Pillow)...")

        # Salvataggio GIF senza argomenti extra che farebbero crashare Pillow
        ani.save('robot_simulation.gif', writer='pillow', fps=20)
        print("Salvataggio GIF completato: robot_simulation.gif")