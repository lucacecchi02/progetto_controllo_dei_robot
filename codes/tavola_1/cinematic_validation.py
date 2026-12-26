############################################
#             Import Libraries             #
############################################
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
import roboticstoolbox as rtb
from spatialmath import SE3  # Aggiunto per gestire le matrici per l'IK
import imageio_ffmpeg
plt.rcParams['animation.embed_limit'] = 150.0  # Aumenta il limite a 150 MB
# Lasciamo che sia il pacchetto a fornire il percorso esatto a Matplotlib
plt.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
############################################
#          Parameters definition           #
############################################

# *** CHOOSE THE CONTROL TYPE *** #
CONTROL_TYPE = 'KIN_NEWTON'
TRAJ_TYPE = 'LISSAJOUS_WITH_SINGULARITY'

# ========================================================
# 1. DEFINIZIONE DEI TEMPI E DEGLI INDICI
# ========================================================
T_app  = 0      # Secondi di riferimento fisso (Postura 1)
T_liss = 20.0     # Secondi per completare la Lissajous
T_ret  = 0      # Secondi di riferimento fisso (Postura 2)

dt = 0.0005


steps_app  = int(T_app / dt)
steps_liss = int(T_liss / dt)
steps_ret  = int(T_ret / dt)

dt = 0.0005

ABB_LINKS = [
    {'d': 0.290, 'a': 0,      'alpha': -np.pi/2},
    {'d': 0,     'a': 0.270,  'alpha': 0},
    {'d': 0,     'a': 0.070,  'alpha': -np.pi/2},
    {'d': 0.302, 'a': 0,      'alpha': np.pi/2},
    {'d': 0,     'a': 0,      'alpha': -np.pi/2},
    {'d': 0.072, 'a': 0,      'alpha': 0}
]

# Robot "ombra" per l'Hessiano e l'IK
L_rtb = [rtb.RevoluteDH(d=L['d'], a=L['a'], alpha=L['alpha']) for L in ABB_LINKS]
robot_ctrl = rtb.DHRobot(L_rtb, name="ABB IRB 120")

# Guadagni CLIK (Usati SOLO per la Traiettoria)
Kp = np.eye(6) * 400.0
Kd = np.eye(6) * 40

q_home = np.array([0, -0.5, 0.5, 0, 0.5, 0], dtype=float)

############################################
#          Functions definition            #
############################################

def dh_matrix(theta, d, a, alpha):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st*ca, st*sa,  a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [0,   sa,     ca,    d],
        [0,   0,      0,     1]
    ])

def forward_kinematics_chain(q):
    T = np.eye(4)
    points = [np.zeros(3)]
    z_axes = [np.array([0,0,1])]

    for i in range(len(ABB_LINKS)):
        L = ABB_LINKS[i]
        Ti = dh_matrix(q[i], L['d'], L['a'], L['alpha'])
        T = T @ Ti
        points.append(T[:3, 3])
        z_axes.append(T[:3, 2])

    return points, z_axes, T

def forward_kinematics_ee(q):
    _, _, T = forward_kinematics_chain(q)
    return T[:3, 3]

def differential_kinematics(q):
    points, z_axes, _ = forward_kinematics_chain(q)
    pe = points[-1]
    J = np.zeros((6, 6))

    for i in range(6):
        z = z_axes[i]
        p = points[i]
        J[0:3, i] = np.cross(z, pe - p)
        J[3:6, i] = z
    return J

def desired_trajectory(s, center, s_dot=0.0, s_ddot=0.0):
    x_d = np.zeros(3)
    dx_d = np.zeros(6)
    ddx_d = np.zeros(6)
    Rd_target = np.eye(3)

    if TRAJ_TYPE == 'CIRCLE':
        center_c = np.array([0.4, 0.0, 0.4])
        radius = 0.15

        # Moltiplichiamo per T_liss affinché faccia gli stessi giri previsti nei 20 secondi
        omega = 1.0 * T_liss

        # Posizione (Tutto in funzione di s)
        x_d[0] = center_c[0]
        x_d[1] = center_c[1] + radius * np.cos(omega * s)
        x_d[2] = center_c[2] + radius * np.sin(omega * s)

        # Velocità
        dx_d[0] = 0.0
        dx_d[1] = -radius * omega * np.sin(omega * s) * s_dot
        dx_d[2] = radius * omega * np.cos(omega * s) * s_dot

        # Accelerazione (Regola derivazione del prodotto con s_dot e s_ddot)
        ddx_d[0] = 0.0
        ddx_d[1] = -radius * (omega**2) * np.cos(omega * s) * (s_dot**2) - radius * omega * np.sin(omega * s) * s_ddot
        ddx_d[2] = -radius * (omega**2) * np.sin(omega * s) * (s_dot**2) + radius * omega * np.cos(omega * s) * s_ddot

        # Beccheggio
        ampiezza_tilt = np.deg2rad(20.0)
        angolo_y = ampiezza_tilt * np.sin(omega * s)
        vel_angolare_y = ampiezza_tilt * omega * np.cos(omega * s) * s_dot
        accel_angolare_y = -ampiezza_tilt * (omega**2) * np.sin(omega * s) * (s_dot**2) + ampiezza_tilt * omega * np.cos(omega * s) * s_ddot

        dx_d[3] = 0.0
        dx_d[4] = vel_angolare_y
        dx_d[5] = 0.0

        ddx_d[3] = 0.0
        ddx_d[4] = accel_angolare_y
        ddx_d[5] = 0.0

        R_tilt_y = np.array([
            [ np.cos(angolo_y), 0.0, np.sin(angolo_y)],
            [ 0.0,              1.0, 0.0             ],
            [-np.sin(angolo_y), 0.0, np.cos(angolo_y)]
        ])
        Rd_target = R_tilt_y @ R_BASE_GLOBALE

    elif TRAJ_TYPE == 'CIRCLE_WITH_SINGULARITY':
        # 1. LA POSIZIONE DELLA SINGOLARITA' (Per centrare il cerchio)
        q_sing = np.array([0.0, -0.2, 0.4, 0.0, 0.0, 0.0])
        _, _, T_sing = forward_kinematics_chain(q_sing)
        x_sing = T_sing[:3, 3]

      
        # Usiamo un vettore giunti fittizio SOLO per estrarre una rotazione morbida.
        # A s=0 parte piegato (0.5). A s=0.5 si raddrizza (0.0). A s=1 torna a 0.5.
        q_dummy = np.zeros(6)
        q_dummy[0] = 0.0
        q_dummy[1] = -0.2
        q_dummy[2] = 0.4
        q_dummy[3] = 0.0
        q_dummy[4] = 0.25 + 0.25 * np.cos(2 * np.pi * s) 
        q_dummy[5] = 0.0
        
        _, _, T_dummy = forward_kinematics_chain(q_dummy)
        Rd_target = T_dummy[:3, :3] # Orientazione ora varia dolcemente!

        # Calcoliamo velocità e accelerazioni angolari coerenti
        dq_dummy = np.zeros(6)
        dq_dummy[4] = -0.25 * 2 * np.pi * np.sin(2 * np.pi * s) * s_dot
        ddq_dummy = np.zeros(6)
        ddq_dummy[4] = -0.25 * (2 * np.pi)**2 * np.cos(2 * np.pi * s) * (s_dot**2) - 0.25 * 2 * np.pi * np.sin(2 * np.pi * s) * s_ddot

        J_dummy = differential_kinematics(q_dummy)
        dx_d_orient = J_dummy @ dq_dummy
        ddx_d_orient = J_dummy @ ddq_dummy

        R_quad = 0.12  
        x_d = np.array([
            x_sing[0] - R_quad - R_quad * np.cos(2 * np.pi * s),
            x_sing[1] + R_quad * np.sin(2 * np.pi * s),
            x_sing[2]
        ])
        
        dx_d = np.zeros(6)
        dx_d[0] =  R_quad * 2 * np.pi * np.sin(2 * np.pi * s) * s_dot
        dx_d[1] =  R_quad * 2 * np.pi * np.cos(2 * np.pi * s) * s_dot
        dx_d[2] =  0.0
        dx_d[3:6] = dx_d_orient[3:6] # Uniamo le velocità angolari fluide
        
        ddx_d = np.zeros(6)
        ddx_d[0] = R_quad * (2 * np.pi)**2 * np.cos(2 * np.pi * s) * (s_dot**2) + R_quad * 2 * np.pi * np.sin(2 * np.pi * s) * s_ddot
        ddx_d[1] = -R_quad * (2 * np.pi)**2 * np.sin(2 * np.pi * s) * (s_dot**2) + R_quad * 2 * np.pi * np.cos(2 * np.pi * s) * s_ddot
        ddx_d[2] = 0.0
        ddx_d[3:6] = ddx_d_orient[3:6]
        
        # Le velocità e accelerazioni angolari nominali restano a 0


        # A s=0.5 il CLIK sarà posizionato esattamente su x_sing e R_sing (quindi q5=0).
        # È in questo istante che iniettiamo l'impossibilità cinematica sul Rollio.
        impossibility_gain = 0.4  
        
        # Finestra di attivazione: attiva SOLO tra s=0.48 e s=0.52 (da 9.6s a 10.4s)
        window = 0.03 
        
        if abs(s - 0.5) < window:
            # Variabile normalizzata tra -1 e 1 all'interno della finestra
            u = (s - 0.5) / window
            # Funzione polinomiale liscia ma che va rigorosamente a zero ai bordi
            veleno = (1.0 - u**2)**4
            derivata_veleno = 4.0 * ((1.0 - u**2)**3) * (-2.0 * u / window)
        else:
            veleno = 0.0
            derivata_veleno = 0.0
        
        dx_d[3] += impossibility_gain * veleno * s_dot
        ddx_d[3] += impossibility_gain * (derivata_veleno * (s_dot**2) + veleno * s_ddot)
        
        return x_d, dx_d, ddx_d, Rd_target
    elif TRAJ_TYPE == 'LISSAJOUS_WITH_SINGULARITY':
        # 1. LA SINGOLARITÀ PURA COME ANCORA FISSA
        # Troviamo la posa esatta in cui il polso è singolare (q5 = 0)
        q_sing = np.array([0.0, -0.2, 0.4, 0.0, 0.0, 0.0])
        _, _, T_sing = forward_kinematics_chain(q_sing)
        x_sing = T_sing[:3, 3]
        R_sing = T_sing[:3, :3] # ORIENTAMENTO COSTANTE

        # 2. LISSAJOUS DI SOLA TRASLAZIONE CARTESIANA
        # Riduciamo le ampiezze per evitare limiti di giunto su spalla/gomito
        Ax, Ay, Az = 0.12, 0.15, 0.08
        
        # Equazioni matematicamente sfasate affinché a s=0.5 (t=10s) 
        # la posizione sia ESATTAMENTE x_sing
        x_d = np.array([
            x_sing[0] + Ax * np.sin(4 * np.pi * s),               
            x_sing[1] + Ay * (np.cos(2 * np.pi * s) + 1.0),       
            x_sing[2] + Az * np.sin(2 * np.pi * s)                
        ])

        dx_d = np.zeros(6)
        dx_d[0] =  Ax * 4 * np.pi * np.cos(4 * np.pi * s) * s_dot
        dx_d[1] = -Ay * 2 * np.pi * np.sin(2 * np.pi * s) * s_dot
        dx_d[2] =  Az * 2 * np.pi * np.cos(2 * np.pi * s) * s_dot

        ddx_d = np.zeros(6)
        ddx_d[0] = -Ax * (4 * np.pi)**2 * np.sin(4 * np.pi * s) * (s_dot**2) + Ax * 4 * np.pi * np.cos(4 * np.pi * s) * s_ddot
        ddx_d[1] = -Ay * (2 * np.pi)**2 * np.cos(2 * np.pi * s) * (s_dot**2) - Ay * 2 * np.pi * np.sin(2 * np.pi * s) * s_ddot
        ddx_d[2] = -Az * (2 * np.pi)**2 * np.sin(2 * np.pi * s) * (s_dot**2) + Az * 2 * np.pi * np.cos(2 * np.pi * s) * s_ddot

        # L'orientamento nominale desiderato è COSTANTE
        Rd_target = R_sing
        
        # Le velocità e accelerazioni angolari nominali restano a 0

        # A s=0.5 il CLIK sarà posizionato esattamente su x_sing e R_sing (quindi q5=0).
        # È in questo istante che iniettiamo l'impossibilità cinematica sul Rollio.
        impossibility_gain = 0.4  
        
        # Finestra di attivazione: attiva SOLO tra s=0.48 e s=0.52 (da 9.6s a 10.4s)
        window = 0.03 
        
        if abs(s - 0.5) < window:
            # Variabile normalizzata tra -1 e 1 all'interno della finestra
            u = (s - 0.5) / window
            # Funzione polinomiale liscia ma che va a zero ai bord
            veleno = (1.0 - u**2)**4
            derivata_veleno = 4.0 * ((1.0 - u**2)**3) * (-2.0 * u / window)
        else:
            veleno = 0.0
            derivata_veleno = 0.0
        
        dx_d[3] += impossibility_gain * veleno * s_dot
        ddx_d[3] += impossibility_gain * (derivata_veleno * (s_dot**2) + veleno * s_ddot)
        
        return x_d, dx_d, ddx_d, Rd_target
    elif TRAJ_TYPE == 'LISSAJOUS':
        cx = center[0] + 0.05
        cy = center[1]
        cz = center[2] + 0.05

        Ax, Ay, Az = 0.06, 0.12, 0.08

        wx = 1 * 2 * np.pi * T_liss
        wy = 2 * 2 * np.pi * T_liss
        wz = 3 * 2 * np.pi * T_liss

        x_d[0] = cx + Ax * np.sin(wx * s)
        x_d[1] = cy + Ay * np.sin(wy * s + np.pi/2)
        x_d[2] = cz + Az * np.cos(wz * s)

        dx_d[0] = Ax * wx * np.cos(wx * s) * s_dot
        dx_d[1] = Ay * wy * np.cos(wy * s + np.pi/2) * s_dot
        dx_d[2] = -Az * wz * np.sin(wz * s) * s_dot

        ddx_d[0] = -Ax * (wx**2) * np.sin(wx * s) * (s_dot**2) + Ax * wx * np.cos(wx * s) * s_ddot
        ddx_d[1] = -Ay * (wy**2) * np.sin(wy * s + np.pi/2) * (s_dot**2) + Ay * wy * np.cos(wy * s + np.pi/2) * s_ddot
        ddx_d[2] = -Az * (wz**2) * np.cos(wz * s) * (s_dot**2) - Az * wz * np.sin(wz * s) * s_ddot

        ampiezza_tilt = np.deg2rad(5.0)
        angolo_y = ampiezza_tilt * np.sin(wx * s)
        vel_angolare_y = ampiezza_tilt * wx * np.cos(wx * s) * s_dot

        dx_d[3] = 0.0
        dx_d[4] = vel_angolare_y
        dx_d[5] = 0.0

        ddx_d[3] = 0.0
        ddx_d[4] = -ampiezza_tilt * (wx**2) * np.sin(wx * s) * (s_dot**2) + ampiezza_tilt * wx * np.cos(wx * s) * s_ddot
        ddx_d[5] = 0.0

        R_tilt_y = np.array([
            [ np.cos(angolo_y), 0.0, np.sin(angolo_y)],
            [ 0.0,              1.0, 0.0             ],
            [-np.sin(angolo_y), 0.0, np.cos(angolo_y)]
        ])
        Rd_target = R_tilt_y @ R_BASE_GLOBALE

    return x_d, dx_d, ddx_d, Rd_target

def damped_pinv(J):
    rows, cols = J.shape
    det_val = np.linalg.det(J @ J.T)
    w = np.sqrt(np.abs(det_val))

    epsilon = 0.001
    mu_max  = 0.01

    if w >= epsilon:
        mu = 0
    else:
        mu = mu_max * (1 - (w / epsilon))**2

    I = np.eye(rows)
    try:
        inv_term = np.linalg.inv(J @ J.T + mu * I)
    except np.linalg.LinAlgError:
        inv_term = np.linalg.inv(J @ J.T + (mu + 1e-6) * I)

    return J.T @ inv_term

def control_law(q, dq, x_d, dx_d, ddx_d, Rd_target, control_type, J_prev):
    points, z_axes, T_curr = forward_kinematics_chain(q)
    x_curr = T_curr[:3, 3]
    Rc = T_curr[:3, :3]
    J = differential_kinematics(q)

    v_curr = J @ dq
    de = dx_d - v_curr

    e_pos = x_d - x_curr
    e_ori = 0.5 * (np.cross(Rc[:,0], Rd_target[:,0]) +
                   np.cross(Rc[:,1], Rd_target[:,1]) +
                   np.cross(Rc[:,2], Rd_target[:,2]))
    e = np.concatenate([e_pos, e_ori])

    a_cmd = ddx_d + Kd @ de + Kp @ e


    J_dot = (J - J_prev) / dt

    if control_type == 'KIN_NEWTON':
        Js = damped_pinv(J)
    elif control_type == 'KIN_GRADIENT':
        Js = J.T

    ddq = Js @ (a_cmd - J_dot @ dq)

    return ddq, e, J

def animation(joint_history, x_des_hist, interval=50):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlim(0.0, 0.7)
    ax.set_ylim(-0.4, 0.4)
    ax.set_zlim(0.0, 0.7)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title(f"ABB IRB 120 Simulation - {CONTROL_TYPE} - {TRAJ_TYPE}")

    line_robot, = ax.plot([], [], [], 'k-o', lw=2, label='Robot')
    line_target, = ax.plot([], [], [], 'r--', lw=1, label='Target')
    line_path, = ax.plot([], [], [], 'b-', lw=1, alpha=0.5, label='Path')

    ax.legend()

    if x_des_hist.ndim == 2:
        line_target.set_data(x_des_hist[:,0], x_des_hist[:,1])
        line_target.set_3d_properties(x_des_hist[:,2])

    path_x, path_y, path_z = [], [], []

    def init():
        line_robot.set_data([], [])
        line_robot.set_3d_properties([])
        line_path.set_data([], [])
        line_path.set_3d_properties([])
        return line_robot, line_path

    def update(frame):
        if frame == 0:
            path_x.clear(); path_y.clear(); path_z.clear()

        q_now = joint_history[frame]
        points, _, _ = forward_kinematics_chain(q_now)
        xs = [p[0] for p in points]; ys = [p[1] for p in points]; zs = [p[2] for p in points]

        line_robot.set_data(xs, ys)
        line_robot.set_3d_properties(zs)

        path_x.append(xs[-1]); path_y.append(ys[-1]); path_z.append(zs[-1])
        line_path.set_data(path_x, path_y)
        line_path.set_3d_properties(path_z)

        return line_robot, line_path

    ani = FuncAnimation(fig, update, frames=len(joint_history), init_func=init, interval=interval, blit=False)
    plt.show()
    return ani

############################################
#               Main Logic                 #
############################################

if __name__ == "__main__":

    _, _, T_init = forward_kinematics_chain(q_home)
    R_BASE_GLOBALE = T_init[:3, :3]
    x_home = T_init[:3, 3]

    # ========================================================
    # GENESI DELLA SINGOLARITÀ PURA DI POLSO (q5 = 0)
    # ========================================================
    q_sing_assoluta = np.array([0.0, -0.3, 0.5, 0.0, 0.0, 0.0], dtype=float)
    _, _, T_sing_assoluta = forward_kinematics_chain(q_sing_assoluta)


    print(f"Starting KINEMATIC VALIDATION: Pure Reference Generation")

    if TRAJ_TYPE == 'CIRCLE_WITH_SINGULARITY':
        centro_operativo = np.array([0, 0.0, 0.55])
    elif TRAJ_TYPE == 'LISSAJOUS_WITH_SINGULARITY':
        centro_operativo = np.array([0.40, 0.0, 0.35])
    else:
        centro_operativo = np.array([0.30, 0.0, 0.35])

    # Target Inizio Lissajous (Teorico)
    x_inizio_liss, _, _, R_inizio_liss = desired_trajectory(0.0, centro_operativo, 0.0, 0.0)

    T_start_liss = SE3.Rt(R_inizio_liss, x_inizio_liss)
    sol_start = robot_ctrl.ikine_LM(T_start_liss, q0=q_home)
    q_start_liss = sol_start.q.flatten()

    # Target Pick (con offset e errore angolare)
    offset_posizione = np.array([-0.04, 0.0, 0.04])
    x_target_postura = x_inizio_liss + offset_posizione

    angolo_errore = np.deg2rad(5.0)
    R_errore = np.array([
        [ np.cos(angolo_errore), 0.0, np.sin(angolo_errore)],
        [ 0.0,                   1.0, 0.0                  ],
        [-np.sin(angolo_errore), 0.0, np.cos(angolo_errore)]
    ])
    Rd_operativo = R_errore @ R_inizio_liss

    T_pick = SE3.Rt(Rd_operativo, x_target_postura)
    sol_pick = robot_ctrl.ikine_LM(T_pick, q0=q_start_liss)
    q_pick = sol_pick.q.flatten()

    print(f"Vettore q_pick per la slide: {np.round(q_pick, 4).tolist()}")

    # ========================================================
    # PHASE 1: POSTURE APPROACH
    # ========================================================


    q_app   = np.tile(q_pick, (steps_app, 1))
    dq_app  = np.zeros((steps_app, 6))
    ddq_app = np.zeros((steps_app, 6))
    e_app   = np.zeros((steps_app, 6))
    x_des_app = np.tile(x_target_postura, (steps_app, 1))

    # ========================================================
    # PHASE 2: TRAJECTORY TRACKING (CLIK)
    # ========================================================

    t_liss_vec = np.linspace(0, T_liss, steps_liss)
    s_traj = rtb.jtraj(np.array([0.0]), np.array([1.0]), t_liss_vec)
    s_vec = s_traj.q.flatten()
    s_dot_vec = s_traj.qd.flatten()
    s_ddot_vec = s_traj.qdd.flatten()

    q_liss   = np.zeros((steps_liss, 6))
    dq_liss  = np.zeros((steps_liss, 6))
    ddq_liss = np.zeros((steps_liss, 6))
    e_liss   = np.zeros((steps_liss, 6))
    x_des_liss = np.zeros((steps_liss, 3))

    # Inizializziamo il CLIK esattamente da q_pick
    q_curr = q_pick.copy()
    dq_curr = np.zeros(6)

    J_prev = differential_kinematics(q_curr)

    print("Generating CLIK Reference Trajectory...")
    for i in range(steps_liss):
        s_corr = s_vec[i]
        s_dot_corr = s_dot_vec[i]
        s_ddot_corr = s_ddot_vec[i]

        x_d, dx_d, ddx_d, Rd_target = desired_trajectory(s_corr, centro_operativo, s_dot_corr, s_ddot_corr)
        x_des_liss[i] = x_d

        ddq, e_curr, J_curr = control_law(q_curr, dq_curr, x_d, dx_d, ddx_d, Rd_target, CONTROL_TYPE, J_prev)
        J_prev = J_curr
# ==================================================================
        #  DIAGNOSTICA DINAMICA DI VERA SINGOLARITÀ
        # ==================================================================
        _, S_val, _ = np.linalg.svd(J_curr)
        w_check = np.sqrt(np.abs(np.linalg.det(J_curr @ J_curr.T)))
        
        # Stampiamo solo se la manipolabilità crolla (soglia critica)
        # Inseriamo un flag per stampare una sola volta ed evitare di intasare il terminale
        if w_check < 0.01 and i % 500 == 0:  
            rango_j = np.linalg.matrix_rank(J_curr, tol=1e-4)
            print("\n" + "="*50)
            print(f" INTERCETTAZIONE SINGOLARITÀ AL PASSO i = {i} (s = {s_corr:.3f}) ")
            print("="*50)
            print(f"Rango dello Jacobiano: {rango_j}")
            print(f"Manipolabilità di Yoshikawa: {w_check:.6f}")
            print(f"Guadagno minimo (sigma_6): {S_val[-1]:.2e}")
            print(f"Assetto Giunto 5: {np.rad2deg(q_curr[4]):.2f}°")
            print("="*50 + "\n")
        # ==================================================================
        ddq = np.clip(ddq, -100.0, 100.0)

        # Integration
        dq_curr = dq_curr + ddq * dt
        dq_curr = np.clip(dq_curr, -15.0, 15.0)
        q_curr = q_curr + dq_curr * dt

        q_liss[i]   = q_curr.copy()
        dq_liss[i]  = dq_curr.copy()
        ddq_liss[i] = ddq.copy()
        e_liss[i]   = e_curr.copy()

    # Assicuriamo che la velocità alla fine del disegno sia zero per preparare il ritorno
    dq_liss[-1] = np.zeros(6)
    ddq_liss[-1] = np.zeros(6)

    # ========================================================
    # PHASE 3: POSTURE RETURN
    # ========================================================


    # per evitare discontinuità puramente matematiche, allineiamo il q_home
    # al dominio dei radianti in cui ha finito il CLIK.
    q_home_adjusted = np.unwrap(np.vstack([q_liss[-1], q_home]), axis=0)[1]

    q_ret   = np.tile(q_home_adjusted, (steps_ret, 1))
    dq_ret  = np.zeros((steps_ret, 6))
    ddq_ret = np.zeros((steps_ret, 6))
    e_ret   = np.zeros((steps_ret, 6))
    x_des_ret = np.tile(x_home, (steps_ret, 1))

    # ========================================================
    # CONCATENATION & ANALYSIS
    # ========================================================
    print("Concatenating Mission Phases...")
    joint_history = np.vstack((q_app, q_liss, q_ret))
    dq_history    = np.vstack((dq_app, dq_liss, dq_ret))
    ddq_history   = np.vstack((ddq_app, ddq_liss, ddq_ret))
    error_array   = np.vstack((e_app, e_liss, e_ret))
    x_des_array   = np.vstack((x_des_app, x_des_liss, x_des_ret))

    num_steps_tot = len(joint_history)
    time_array = np.linspace(0, num_steps_tot * dt, num_steps_tot)

    idx_start_liss = steps_app
    idx_end_liss   = steps_app + steps_liss

    manipolabilita = []
    condizionamento = []

    for q_val in joint_history:
        J = differential_kinematics(q_val)
        w = np.sqrt(np.abs(np.linalg.det(J @ J.T)))
        manipolabilita.append(w)
        cond = np.linalg.cond(J)
        condizionamento.append(cond)

    # ==========================================================
    # PLOTTING CORE GRAPHS
    # ==========================================================

    plt.figure(figsize=(10, 8))
    plt.subplot(2, 1, 1)
    plt.plot(time_array, manipolabilita, color='purple', label='Manipolabilità')
    plt.title('Indice di Manipolabilità di Yoshikawa')
    plt.legend()
    plt.grid(True)
    plt.subplot(2, 1, 2)
    plt.plot(time_array, condizionamento, color='orange', label='Condizionamento')
    plt.yscale('log')
    plt.title('Numero di Condizionamento (Log)')
    plt.grid(True)


    # ==========================================================
    # GRAFICI DEGLI ERRORI (Intera Missione)
    # ==========================================================

    # 1. Errore di Posizione (Ex, Ey, Ez)
    plt.figure(figsize=(10, 5))
    labels_pos = ['Ex (X)', 'Ey (Y)', 'Ez (Z)']
    for j in range(3):
        plt.plot(time_array, error_array[:, j], label=labels_pos[j])
    plt.xlabel('Tempo [s]')
    plt.ylabel('Errore [m]')
    plt.title(f'Errore Matematico di Posizione ({CONTROL_TYPE})')
    plt.legend()
    plt.grid(True)

    # 1. Errore di Posizione (Norma Cartesiana in mm come nella Dinamica)
    plt.figure(figsize=(10, 5))
    # Calcoliamo la norma (distanza euclidea) delle prime 3 colonne (x, y, z)
    err_pos_norm = np.linalg.norm(error_array[:, 0:3], axis=1) * 1000.0

    plt.plot(time_array, err_pos_norm, color='black', lw=1.5, label='Errore di Inseguimento Algoritmico')
    plt.xlabel('Tempo [s]')
    plt.ylabel('Errore [mm]')
    plt.title(f'Errore Matematico di Posizione Globale (Norma) - {CONTROL_TYPE}')
    plt.legend()
    plt.grid(True)


    # 2. Errore di Orientazione (Norma in Gradi)
    plt.figure(figsize=(10, 5))
    err_ori_norm = np.linalg.norm(error_array[:, 3:6], axis=1)
    err_ori_gradi = err_ori_norm * (180.0 / np.pi)
    plt.plot(time_array, err_ori_gradi, color='black', lw=1.5)
    plt.xlabel('Tempo [s]')
    plt.ylabel('Errore [°]')
    plt.title('Errore Matematico di Orientazione (Norma in Gradi)')
    plt.grid(True)

    # ==========================================================
    # Errore di Orientazione (Componenti) sull'intera missione
    # ==========================================================
    plt.figure(figsize=(10, 5))
    labels_ori = ['Ex_ori (Roll)', 'Ey_ori (Pitch)', 'Ez_ori (Yaw)']
    
    for j in range(3):
        # Prendiamo le colonne 3, 4, 5 da error_array (tutta la missione) e convertiamo in gradi
        plt.plot(time_array, error_array[:, j+3] * (180.0 / np.pi), label=labels_ori[j])
    
    plt.xlabel('Tempo [s]')
    plt.ylabel('Errore di Orientazione [°]')
    plt.title(f'Errore Matematico Orientazione CLIK - Intera Missione ({CONTROL_TYPE})')
    
    # Spostiamo la legenda in un punto che non copra il transitorio iniziale
    plt.legend(loc='upper right')
    plt.grid(True)

    fig, axs = plt.subplots(2, 1, figsize=(12, 10))
    for j in range(6):
        axs[0].plot(time_array, dq_history[:, j], label=f'Giunto {j+1}')
    axs[0].set_title('Velocità dei Giunti (dq) - Intera Missione')
    axs[0].set_ylabel('Velocità [rad/s]')
    axs[0].grid(True)

    for j in range(6):
        axs[1].plot(time_array, ddq_history[:, j], label=f'Giunto {j+1}')
    axs[1].set_title('Accelerazioni dei Giunti (ddq) - Intera Missione')
    axs[1].set_ylabel('Accelerazione [rad/s²]')
    axs[1].set_xlabel('Tempo [s]')
    axs[1].grid(True)
    plt.tight_layout()
    plt.show()

    # ==============================================================================
    # PLOT AGGIUNTIVO: INSEGUIMENTO TRAIETTORIA 3D (X, Y, Z)
    # ==============================================================================
    # Ricaviamo la posizione reale sottraendo l'errore alla posizione desiderata
    x_real_array = x_des_array[:, 0:3] - error_array[:, 0:3]

    fig_tracking = plt.figure(figsize=(12, 6))
    plt.title('Inseguimento Traiettoria 3D', fontsize=14)

    # Coordinata X
    plt.plot(time_array, x_real_array[:, 0], color='red', linestyle='-', label='Reale x', linewidth=1.5)
    plt.plot(time_array, x_des_array[:, 0], color='red', linestyle='--', label='Des x', alpha=0.4, linewidth=1.0)

    # Coordinata Y
    plt.plot(time_array, x_real_array[:, 1], color='green', linestyle='-', label='Reale y', linewidth=1.5)
    plt.plot(time_array, x_des_array[:, 1], color='green', linestyle='--', label='Des y', alpha=0.4, linewidth=1.0)

    # Coordinata Z
    plt.plot(time_array, x_real_array[:, 2], color='blue', linestyle='-', label='Reale z', linewidth=1.5)
    plt.plot(time_array, x_des_array[:, 2], color='blue', linestyle='--', label='Des z', alpha=0.4, linewidth=1.0)

    # Dettagli del grafico
    plt.xlabel('Tempo [s]', fontsize=11)
    plt.ylabel('Coordinate [m]', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)

    # Legenda su più colonne per non coprire i dati
    plt.legend(ncol=3, loc='upper right', fontsize='small', framealpha=0.8)

    plt.tight_layout()
    plt.show()


    # ==========================================================
    # ANIMATION
    # ==========================================================
    sampling = 100
    target_rosso_pulito = x_des_array[idx_start_liss : idx_end_liss : sampling]
    q_liss_anim = joint_history[idx_start_liss : idx_end_liss : sampling]

    print("Generating Animation...")
    my_anim = animation(q_liss_anim, target_rosso_pulito, interval=50)
    from IPython.display import HTML, display
    display(HTML(my_anim.to_jshtml()))

    my_anim.save('robot_simulation_kinematic.mp4', writer='ffmpeg', fps=20)