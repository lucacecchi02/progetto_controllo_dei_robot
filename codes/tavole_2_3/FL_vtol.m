% =========================================================================
% TEOREMA DELLA FEEDBACK LINEARIZATION: LOGICA ITERATIVA
% =========================================================================
clear all; close all; clc;

syms X Y theta vx vy omega real
syms m J g real
syms u1 u2 real

disp('********************************************************');
disp('STEP 0: SISTEMA STATICO ORIGINALE (Derivata 2)');
disp('********************************************************');
x = [X; Y; theta; vx; vy; omega];
x_dot = [vx; vy; omega; -(1/m)*sin(theta)*u1; (1/m)*cos(theta)*u1 - g; (1/J)*u2];

% Calcolo fino alla derivata seconda
y_1 = jacobian([X; Y], x) * x_dot;   
y_2 = jacobian(y_1, x) * x_dot; 
% --- NUOVE STAMPE AGGIUNTE ---
disp('Derivata prima (y_punto):');
disp(simplify(y_1));
disp(' ');
disp('Derivata seconda (y_due_punti):');
disp(simplify(y_2));
disp(' ');
% -----------------------------
E_statica = jacobian(y_2, [u1, u2]);
disp('Matrice di Disaccoppiamento Statica E(x):');
disp(E_statica);
disp('Problema: La colonna di u2 e'' tutta ZERI! Determinante = 0.');


disp(' ');
disp('********************************************************');
disp('STEP 1: PRIMA ESTENSIONE DINAMICA (1 Integratore, Derivata 3)');
disp('********************************************************');
syms xi1 v_step1 real % xi1 = u1, v_step1 = derivata di u1
x_ext1 = [X; Y; theta; vx; vy; omega; xi1];
x_dot_ext1 = [vx; vy; omega; -(1/m)*sin(theta)*xi1; (1/m)*cos(theta)*xi1 - g; (1/J)*u2; v_step1];

% Calcolo fino alla derivata terza usando lo stato esteso 1
y1_ext1 = jacobian([X; Y], x_ext1) * x_dot_ext1;
y2_ext1 = jacobian(y1_ext1, x_ext1) * x_dot_ext1;
y3_ext1 = jacobian(y2_ext1, x_ext1) * x_dot_ext1; % Jerk


% --- NUOVE STAMPE AGGIUNTE ---
disp('Derivata prima (y_punto):');
disp(simplify(y1_ext1));
disp(' ');
disp('Derivata seconda (y_due_punti):');
disp(simplify(y2_ext1));
disp(' ');
disp('Derivata terza (y_tre_punti):');
disp(simplify(y3_ext1));
disp(' ');


E_ext1 = jacobian(y3_ext1, [v_step1, u2]);
disp('Matrice di Disaccoppiamento Estesa 1 E(x_p):');
disp(simplify(E_ext1));
disp('Problema: u2 non compare ancora! La colonna di u2 e'' ancora ZERI.');


disp(' ');
disp('********************************************************');
disp('STEP 2: SECONDA ESTENSIONE DINAMICA (2 Integratori, Derivata 4)');
disp('********************************************************');
syms xi2 v1 real % xi2 = derivata di u1, v1 = accelerazione di u1
x_ext2 = [X; Y; theta; vx; vy; omega; xi1; xi2];
x_dot_ext2 = [vx; vy; omega; -(1/m)*sin(theta)*xi1; (1/m)*cos(theta)*xi1 - g; (1/J)*u2; xi2; v1];

% Calcolo fino alla derivata quarta (Snap) come fatto nello Step 1!
y1_ext2 = jacobian([X; Y], x_ext2) * x_dot_ext2;
y2_ext2 = jacobian(y1_ext2, x_ext2) * x_dot_ext2;
y3_ext2 = jacobian(y2_ext2, x_ext2) * x_dot_ext2;
y4_ext2 = jacobian(y3_ext2, x_ext2) * x_dot_ext2; % Snap!

disp('Derivata quarta (y_4):');
disp(simplify(y4_ext2));
disp(' ');

% Estraiamo la matrice E col metodo veloce
E_ext2_veloce = jacobian(y4_ext2, [v1, u2]);
disp('Matrice di Disaccoppiamento Estesa 2 E(x_pp):');
disp(simplify(E_ext2_veloce));
disp('BINGO! La colonna di u2 si e'' riempita. Il sistema e'' linearizzabile!');


disp(' ');
disp('********************************************************');
disp('STEP 2.5: ESTRAZIONE DI GAMMA (Forma Affine)');
disp('********************************************************');
disp('Ora che sappiamo che l''ingresso c''e'', isoliamo la deriva pura (f) dalle forze (g)');

f_ext = [vx; vy; omega; -(1/m)*sin(theta)*xi1; (1/m)*cos(theta)*xi1 - g; 0; xi2; 0];
g_v1 = [0; 0; 0; 0; 0; 0; 0; 1];   
g_u2 = [0; 0; 0; 0; 0; 1/J; 0; 0]; 

L1_h = jacobian([X;Y], x_ext2) * f_ext; 
L2_h = jacobian(L1_h, x_ext2) * f_ext; 
L3_h = jacobian(L2_h, x_ext2) * f_ext; 
L4_h = jacobian(L3_h, x_ext2) * f_ext; % Deriva Naturale (senza ingressi)

Gamma = simplify(L4_h);
Delta = simplify(E_ext2_veloce); % La E_ext2_veloce calcolata prima è già perfetta!

disp('Vettore Gamma(x) estratto:');
disp(Gamma);
disp('Determinante della Matrice (Condizione di Invertibilita''):');
disp(simplify(det(Delta)));


disp(' ');
disp('********************************************************');
disp('STEP 3: LA LEGGE DI CONTROLLO LINEARIZZANTE (U_pp)');
disp('********************************************************');
syms vX_des vY_des real
v_virtuale = [vX_des; vY_des];

u_nuovi = inv(Delta) * (v_virtuale - Gamma);
disp('Legge di controllo U_pp da applicare:');
disp(simplify(u_nuovi));

disp('********************************************************');
disp('STEP 4: ALLOCAZIONE DEI POLI (Stabilizzazione Lineare)');
disp('********************************************************');

% Costruzione della Matrice A (8x8)
% Due catene di integratori separate: indici 1-4 per X, indici 5-8 per Y
A = zeros(8, 8);
A(1,2) = 1; A(2,3) = 1; A(3,4) = 1; % Derivate di X: X -> dX -> ddX -> dddX
A(5,6) = 1; A(6,7) = 1; A(7,8) = 1; % Derivate di Y: Y -> dY -> ddY -> dddY

% Costruzione della Matrice B (8x2)
% Gli ingressi virtuali colpiscono solo la derivata quarta (righe 4 e 8)
B = zeros(8, 2);
B(4,1) = 1; % vX_des comanda X^(4)
B(8,2) = 1; % vY_des comanda Y^(4)

disp('Matrice A del sistema linearizzato:');
disp(A);
disp('Matrice B del sistema linearizzato:');
disp(B);

% LQR
disp('Calcolo della matrice K tramite LQR...');

% ========================================================
% TUNING LQR 
% ========================================================


% 1. Pesi di Posizione e Velocità a metà strada
% 5000 mantiene una molla molto rigida, 1050 frena il giusto
pesi_X = [5000, 1050, 80, 5]; 
pesi_Y = [5000, 1050, 80, 5];
Q = diag([pesi_X, pesi_Y]); 

% 2. Costo di controllo bilanciato
% 0.7 è il "Golden Ratio" tra il conservativo 1.0 e l'estremo 0.4
R = eye(2) * 0.7;
K = lqr(A, B, Q, R);
disp('Matrice dei guadagni K (Calcolata con lqr):');
disp(K);

% --- AGGIUNTA PER LQI (Sistema Aumentato) ---
% Matrice C per estrarre le posizioni (X è il 1° stato, Y è il 5° stato)
C_lqi = zeros(2, 8);
C_lqi(1, 1) = 1; 
C_lqi(2, 5) = 1; 

% Costruzione del sistema aumentato (10x10)
A_aug = [A, zeros(8, 2); C_lqi, zeros(2, 2)];
B_aug = [B; zeros(2, 2)];

% ========================================================
% TUNING LQI: SMORZAMENTO CRITICO (Zero Overshoot Assoluto)
% ========================================================
% Posizione (5000) costante.
% Velocità (12000): Freno aerodinamico massiccio.
% Accelerazione (1000): Impedisce al drone di inclinarsi troppo (era 80).
% Jerk (50): Addolcisce drasticamente la coppia u2 dei motori (era 5).
pesi_X = [5000, 12000, 1000, 50];  
pesi_Y = [5000, 12000, 1000, 50];  
Q = diag([pesi_X, pesi_Y]); 

% Alziamo leggermente R a 1.0 per favorire una manovra "rotonda" e fluida
R_lqi = eye(2) * 1.0; 

% Integrale forte per il vento a t=15 (Manteniamo 10000)
Q_integral = diag([10000, 10000]); 

Q_aug = blkdiag(Q, Q_integral);
K_lqi = lqr(A_aug, B_aug, Q_aug, R_lqi);
K_x = K_lqi(:, 1:8);
K_i = K_lqi(:, 9:10);

disp(' ');
disp('********************************************************');
disp('STEP 5: LEGGE DI INSEGUIMENTO (TRACKING ERROR)')
disp('********************************************************');

% 1. Definiamo le variabili della traiettoria desiderata (Reference)
% Xd = X desiderata, dXd = velocità X desiderata, e così via...
syms Xd dXd ddXd dddXd Xd_4 real
syms Yd dYd ddYd dddYd Yd_4 real

% 2. Assembliamo lo stato lineare desiderato (xi_d)
xi_d = [Xd; dXd; ddXd; dddXd; Yd; dYd; ddYd; dddYd];

% 3. Assembliamo lo stato lineare attuale (xi)
% Andiamo a "pescare" i termini dell'asse X (indice 1) e dell'asse Y (indice 2)
% dai vettori L1_h, L2_h, L3_h calcolati nello Step 2.5
xi = [X;        % Posizione X
      L1_h(1);  % Velocita' X
      L2_h(1);  % Accelerazione X
      L3_h(1);  % Jerk X
      Y;        % Posizione Y
      L1_h(2);  % Velocita' Y
      L2_h(2);  % Accelerazione Y
      L3_h(2)]; % Jerk Y

% 4. Il feedforward (Derivata quarta desiderata)
y_d_4 = [Xd_4; Yd_4];

% 5. ECCO LA TUA FORMULA!
% Calcolo dell'ingresso virtuale 'v' per azzerare l'errore
v_tracking = y_d_4 - K * (xi - xi_d);

disp('Vettore degli ingressi virtuali v (vX_des e vY_des):');
disp('v = y_d_4 - K * (xi - xi_d)');
% Non stampiamo simplify(v_tracking) perché verrebbe un'equazione lunghissima,
% ma MATLAB ora ce l'ha in memoria pronta da usare!

disp(' ');
disp('********************************************************');
disp('STEP 6: DAL SIMBOLICO AL NUMERICO (matlabFunction)');
disp('********************************************************');
% Trasformiamo le enormi equazioni simboliche in funzioni numeriche MATLAB
% Creiamo un array con tutte le variabili fisiche e di stato
vars_input = [x_ext2; m; J; g]; 

% matlabFunction genera codice C/MATLAB ottimizzato dietro le quinte
Gamma_num = matlabFunction(Gamma, 'Vars', {vars_input});
Delta_num = matlabFunction(Delta, 'Vars', {vars_input});
xi_num    = matlabFunction(xi,    'Vars', {vars_input});

disp('Funzioni numeriche generate con successo');

disp(' ');
disp('********************************************************');
disp('STEP 7: SIMULAZIONE DEL VOLO (Curva di Lissajous)');
disp('********************************************************');

% ==========================================
% SELETTORE DEL CONTROLLORE
% Imposta 'LQR', 'SMC' o 'LQI'
% ==========================================
TIPO_CONTROLLO = 'LQR';

% --- 1. PARAMETRI FISICI E DI SIMULAZIONE ---
m_val = 1.0;     % Massa del drone (kg)
J_val = 0.05;    % Inerzia (kg*m^2)
g_val = 9.81;    % Gravità (m/s^2)


dt = 0.0005;  % Passo di integrazione a 1000 Hz
t_end = 35;      % Durata del volo (secondi)
time = 0:dt:t_end;
N = length(time);

% ========================================================
% --- CONDIZIONI INIZIALI DELLO STATO (Stress Test) ---
% ========================================================
% Mettiamo il drone visibilmente fuori rotta all'istante t=0!
x0_X     = 0;       % Parte 2 metri a sinistra rispetto all'origine
x0_Y     = 0;       % Parte 1 metri sotto all'origine
x0_theta = 0;        % Inizialmente dritto (puoi mettere pi/4 per farlo partire storto!)
x0_vx    = 0;        % Fermo in X
x0_vy    = 0;        % Fermo in Y
x0_omega = 0;        % Nessuna rotazione iniziale

% Stati dell'estensione dinamica
x0_xi1   = m_val * g_val; 
x0_xi2   = 0;

% Inizializzazione del vettore di stato da dare in pasto al simulatore
x_sim = [x0_X; x0_Y; x0_theta; x0_vx; x0_vy; x0_omega; x0_xi1; x0_xi2];

% Matrici per salvare i dati per i grafici
history_x = zeros(8, N);
history_Xd = zeros(2, N); % Per salvare la traiettoria ideale
% Inizializziamo l'array per salvare lo sforzo di controllo [U1; U2]
history_U = zeros(2, N);
% --- 3. CICLO DI SIMULAZIONE (IL CUORE DEL PROGRAMMA) ---
% Parametri Superficie (Leggero sprint alla reattività)
% Inizializzazione integrali dell'errore per ISMC
int_e_X = 0;
int_e_Y = 0;
for i = 1:N
    t = time(i);
    
% A. GENERAZIONE TRAIETTORIA LISSAJOUS (Doppio Nodo 3:2 - Stile AUV)
    A = 5; w_x = 0.4;   % Ampiezza 5, frequenza base
    B = 3; w_y = 0.6;   % Ampiezza 3, frequenza 1.5 volte maggiore
    
    % Asse X (Seno) e le sue 4 derivate
    Xd = A * sin(w_x * t);
    dXd     =  A * w_x * cos(w_x * t);
    ddXd    = -A * w_x^2 * sin(w_x * t);
    dddXd   = -A * w_x^3 * cos(w_x * t);
    Xd_4    =  A * w_x^4 * sin(w_x * t); % Feedforward X
    
    % Asse Y (Seno) e le sue 4 derivate
    Yd = B * sin(w_y * t);
    dYd     =  B * w_y * cos(w_y * t);
    ddYd    = -B * w_y^2 * sin(w_y * t);
    dddYd   = -B * w_y^3 * cos(w_y * t);
    Yd_4    =  B * w_y^4 * sin(w_y * t); % Feedforward Y
    
    % B. COSTRUZIONE STATO DESIDERATO E FEEDFORWARD
    xi_d_t = [Xd; dXd; ddXd; dddXd; Yd; dYd; ddYd; dddYd];
    y_d_4_t = [Xd_4; Yd_4];
    
    history_Xd(1, i) = Xd;
    history_Xd(2, i) = Yd;
    
    % C. TRADUZIONE DELLO STATO ATTUALE
    % Impacchettiamo le variabili per le funzioni generate prima
    input_sim = [x_sim; m_val; J_val; g_val];
    
    % Calcoliamo lo stato linearizzato attuale xi(t) passando TUTTO il vettore!
    xi_t = xi_num(input_sim);
              
% =======================================================
    % D. SCELTA DELLA LEGGE DI CONTROLLO (LQR vs SMC vs LQI)
    % =======================================================
    e_t = xi_t - xi_d_t; % Errore di stato complessivo
    
    if strcmp(TIPO_CONTROLLO, 'LQR')
        % --- OPZIONE 1: LINEAR QUADRATIC REGULATOR ---
        v_t = [Xd_4; Yd_4] - K * e_t;
        
    elseif strcmp(TIPO_CONTROLLO, 'SMC')
        % --- OPZIONE 2: SLIDING MODE CONTROL ---
        e_X = e_t(1);  de_X = e_t(2);  dde_X = e_t(3);  ddde_X = e_t(4);
        e_Y = e_t(5);  de_Y = e_t(6);  dde_Y = e_t(7);  ddde_Y = e_t(8);
        
        if t > 5
            int_e_X = int_e_X + e_X * dt;
            int_e_Y = int_e_Y + e_Y * dt;
        end
        lam = 8;
        c3 = 4 * lam; c2 = 6 * lam^2; c1 = 4 * lam^3; c0 = lam^4;
        
        s_X = ddde_X + c3 * dde_X + c2 * de_X + c1 * e_X + c0 * int_e_X;
        s_Y = ddde_Y + c3 * dde_Y + c2 * de_Y + c1 * e_Y + c0 * int_e_Y;
                
        K_smc = 160;     
        epsilon = 0.04;  
        
        v_X = Xd_4 - (c3 * ddde_X + c2 * dde_X + c1 * de_X + c0 * e_X) - K_smc * tanh(s_X / epsilon);
        v_Y = Yd_4 - (c3 * ddde_Y + c2 * dde_Y + c1 * de_Y + c0 * e_Y) - K_smc * tanh(s_Y / epsilon);
                
        v_t = [v_X; v_Y];

    elseif strcmp(TIPO_CONTROLLO, 'LQI')
        % --- OPZIONE 3: LINEAR QUADRATIC INTEGRAL (LQI) ---
        % Prendiamo gli errori di posizione (X e Y) per l'azione integrale
        err_pos_X = e_t(1);
        err_pos_Y = e_t(5);
        
        % Anti-windup sull'integrale dell'errore
        if t > 5
            int_e_X = int_e_X + err_pos_X * dt;
            int_e_Y = int_e_Y + err_pos_Y * dt;
       
        else
            int_e_X = 0;
            int_e_Y = 0;
        end
        
        int_vec = [int_e_X; int_e_Y];
        
        % Legge di controllo LQI lineare con azione integrale
        v_t = y_d_4_t - (K_x * e_t + K_i * int_vec);
    end
    % =======================================================
    
    % E. FEEDBACK LINEARIZATION (Inversione Non Lineare)
    % Calcoliamo Gamma e Delta passando il vettore intero
    Gamma_t = Gamma_num(input_sim);
    Delta_t = Delta_num(input_sim);

                        
    % Calcoliamo il comando esteso U_pp = [v1; u2]
    U_pp = Delta_t \ (v_t - Gamma_t); % In MATLAB "\" è come fare inv(Delta)*
    % Saturazione fisica della coppia (Rollio)
    U2_max = 2.5; 
    U_pp(2) = max(-U2_max, min(U2_max, U_pp(2)));

    % =======================================================
    % Salva i comandi fisici inviati ai motori
    history_U(:, i) = U_pp;

    % --- MODELLO DEL VENTO (Disturbo a Gradino) ---
    % Fino a 15 secondi non c'è vento, poi folata improvvisa e costante
    if t > 15
        forza_vento = 0.4; % Newton
    else
        forza_vento = 0;
    end

    
    % F. APPLICAZIONE ALLA FISICA DEL DRONE (Eulero)
    % Equazioni fisiche del VTOL (x_dot_ext2)
    X_dot     = x_sim(4);
    Y_dot     = x_sim(5);
    theta_dot = x_sim(6);
    vx_dot = -(1/m_val) * sin(x_sim(3)) * x_sim(7) + (1/m_val) * forza_vento;
    vy_dot    =  (1/m_val) * cos(x_sim(3)) * x_sim(7) - g_val;
    omega_dot = (1/J_val) * U_pp(2); % U_pp(2) è u2
    xi1_dot   = x_sim(8);
    xi2_dot   = U_pp(1);             % U_pp(1) è v1
    
    x_dot_sim = [X_dot; Y_dot; theta_dot; vx_dot; vy_dot; omega_dot; xi1_dot; xi2_dot];
    
    % Aggiorniamo lo stato integrando (x = x + dx * dt)
    x_sim = x_sim + x_dot_sim * dt;

    % =======================================================
    % SATURAZIONE DELLA VERA FORZA FISICA (NEWTON REALI)
    % =======================================================
    % Limitiamo la VERA spinta (x_sim(7)) tra 0.5 N (non spegnere i motori) e 100 N (massimo)
    x_sim(7) = max(0.5, min(50, x_sim(7)));
    % limitare la velocità reale (Stati 4 e 5)
    x_sim(4) = max(-20, min(20, x_sim(4))); % Velocità X
    x_sim(5) = max(-20, min(20, x_sim(5))); % Velocità Y
        
    % Salviamo lo stato per i grafici
    history_x(:, i) = x_sim;
end

disp('Simulazione completata!');

% --- 4. GRAFICI ---
figure('Name', 'Traiettoria di Volo VTOL', 'Color', 'w');
plot(history_Xd(1,:), history_Xd(2,:), 'r--', 'LineWidth', 2); hold on;
plot(history_x(1,:), history_x(2,:), 'b-', 'LineWidth', 2);
xlabel('Posizione X [m]');
ylabel('Posizione Y [m]');
legend('Traiettoria Desiderata (Lissajous)', 'Traiettoria Reale VTOL');
title('Controllo di Traiettoria tramite Feedback Linearization');
grid on; axis equal;

% --- 5. GRAFICO DELL'ERRORE DI INSEGUIMENTO ---

% Calcoliamo l'errore punto per punto
% history_x(1,:) è la X reale, history_Xd(1,:) è la X desiderata
error_X = history_x(1,:) - history_Xd(1,:); 

% history_x(2,:) è la Y reale, history_Xd(2,:) è la Y desiderata
error_Y = history_x(2,:) - history_Xd(2,:); 

figure('Name', 'Errore di Inseguimento VTOL', 'Color', 'w');

% Plottiamo l'errore di X e Y rispetto al vettore 'time'
plot(time, error_X, 'b-', 'LineWidth', 2); hold on;
plot(time, error_Y, 'r-', 'LineWidth', 2);


% Grafica e layout
xlabel('Tempo [s]');
ylabel('Errore di Posizione [m]');
legend('Errore Asse X (e_x)', 'Errore Asse Y (e_y)');
title('Andamento dell''Errore di Inseguimento (Tracking Error)');
grid on;

% Aggiungiamo una linea nera tratteggiata sullo zero per far vedere bene l'obiettivo
yline(0, 'k--', 'LineWidth', 1.5, 'HandleVisibility', 'off');

% ========================================================
% --- GRAFICO DELLO SFORZO DI CONTROLLO (MOTORI) ---
% ========================================================
figure('Name', 'Vera Spinta Fisica');
plot(time, history_x(7,:), 'b', 'LineWidth', 2); % Questa è xi_1 (La spinta vera)
hold on;
yline(m_val * g_val, 'r--', 'Spinta di Hovering');
title('Spinta Totale U_1 Reale [N]');
xlabel('Tempo [s]');
ylabel('Forza [N]');
grid on;

% =======================================================
% GRAFICO 1: LA COPPIA U2 (Sforzo di Rotazione)
% =======================================================
figure('Name', 'Coppia di Controllo U2');
% U2 esce diretta dalla FL e si trova nella seconda riga di history_U
plot(time, history_U(2,:), 'r', 'LineWidth', 2); 
grid on;
title('Coppia Torcente U_2 (Rollio/Pitch)');
xlabel('Tempo [s]');
ylabel('Coppia [Nm]');
% Linee tratteggiate per mostrare i limiti di saturazione che hai imposto (+-2.5 Nm)
yline(2.5, 'k--', 'Limite Max'); 
yline(-2.5, 'k--', 'Limite Min');
legend('U_2 (Comando Differenziale)');

% =======================================================
% GRAFICO 2: VELOCITA' LUNGO X E Y
% =======================================================
figure('Name', 'Velocita del VTOL');
% vx e vy sono rispettivamente il 4° e 5° stato del tuo x_sim
plot(time, history_x(4,:), 'b', 'LineWidth', 2); 
hold on;
plot(time, history_x(5,:), 'g', 'LineWidth', 2);
grid on;
title('Dinamica delle Velocità v_x e v_y');
xlabel('Tempo [s]');
ylabel('Velocità [m/s]');
legend('Velocità asse X (v_x)', 'Velocità asse Y (v_y)');

% ========================================================
% --- 6. ANIMAZIONE DEL VOLO VTOL ---
% ========================================================
disp('Preparazione animazione in corso...');

% 1. CREA LA FIGURA E BLOCCA LE DIMENSIONI
f = figure(1);
clf(f); % Pulisce la figura nel caso ci fosse un grafico precedente
set(f, 'Name', 'Animazione Volo VTOL', 'Color', 'w', 'Position', [100, 100, 800, 600]);

% 2. DISEGNA LO SFONDO E LA TRAIETTORIA
plot(history_Xd(1,:), history_Xd(2,:), 'r--', 'LineWidth', 1.5);
hold on; grid on; axis equal;
xlabel('Posizione X [m]'); 
ylabel('Posizione Y [m]');
title('Simulazione Dinamica VTOL - Feedback Linearization');

% 3. FISSA I LIMITI (Una volta sola!)
xlim([-5, 5]);
ylim([-5, 5]);
axis manual; % Impedisce i tremolii della finestra durante il video

% 4. INIZIALIZZA GLI OGGETTI GRAFICI DEL DRONE
L = 0.5; % Lunghezza grafica del drone
drone_body = plot(history_x(1,1), history_x(2,1), 'ko', 'MarkerSize', 8, 'MarkerFaceColor', 'b');
drone_arms = plot([0 0], [0 0], 'k-', 'LineWidth', 4);
trail = plot(history_x(1,1), history_x(2,1), 'b-', 'LineWidth', 1.5);

% 5. PREPARAZIONE SALVATAGGIO VIDEO
fps_target = 60;
frame_step = max(1, round(1 / (dt * fps_target))); 

nome_video = 'Animazione_Inseguimento.mp4';
v = VideoWriter(nome_video, 'MPEG-4'); 
v.FrameRate = 30; 
v.Quality = 100;  
open(v); 

disp('Avvio animazione e registrazione...');

% 6. CICLO DI ANIMAZIONE
for i = 1 : frame_step : N
    
    % Estrazione coordinate e assetto
    X_curr     = history_x(1,i);
    Y_curr     = history_x(2,i);
    theta_curr = history_x(3,i); 
    
    % Calcolo posizioni dei rotori
    XL = X_curr - (L/2) * cos(theta_curr);
    YL = Y_curr - (L/2) * sin(theta_curr);
    XR = X_curr + (L/2) * cos(theta_curr);
    YR = Y_curr + (L/2) * sin(theta_curr);
    
    % Aggiornamento grafica
    set(drone_body, 'XData', X_curr, 'YData', Y_curr);
    set(drone_arms, 'XData', [XL, XR], 'YData', [YL, YR]);
    
    % Aggiornamento scia
    idx_start = max(1, i - round(1.5/dt)); 
    set(trail, 'XData', history_x(1, idx_start:i), 'YData', history_x(2, idx_start:i));
    
    % Cattura del fotogramma
    drawnow; 
    frame = getframe(f); 
    writeVideo(v, frame);
end

% 7. CHIUSURA E SALVATAGGIO
close(v); 
disp('Animazione completata con successo!');
disp(['Il video è stato salvato in: ', fullfile(pwd, nome_video)]);