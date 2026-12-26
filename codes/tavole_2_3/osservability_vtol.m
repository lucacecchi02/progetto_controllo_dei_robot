% =========================================================================
% Analisi di Osservabilità NON LINEARE - Metodo Ibrido (Minori + Rango)
% =========================================================================
clear all; close all; clc;
disp('--- ANALISI DI OSSERVABILITA'' (Ricerca Singolarità) ---');

syms X Y theta vx vy omega real
syms m J g u1 u2 real

x = [X; Y; theta; vx; vy; omega];
x_dot = [vx; vy; omega; -(1/m)*sin(theta)*u1; (1/m)*cos(theta)*u1 - g; (1/J)*u2];

% Derivate
L0_h = [X; Y];
L1_h = jacobian(L0_h, x) * x_dot;   
L2_h = jacobian(L1_h, x) * x_dot;   
L3_h = jacobian(L2_h, x) * x_dot;   

% Costruzione dell'unica grande matrice dO (8 righe x 6 colonne)
% R1=X, R2=Y, R3=vx, R4=vy, R5=accX, R6=accY, R7=jerkX, R8=jerkY
dO = [jacobian(L0_h, x); jacobian(L1_h, x); jacobian(L2_h, x); jacobian(L3_h, x)];

% =========================================================================
% --- STAMPA CO-DISTRIBUZIONE DI OSSERVABILITA' ---
% =========================================================================
disp(' ');
disp('--- CALCOLO E STAMPA DEI CO-VETTORI (Righe della matrice dO) ---');

% Ordine 0: Gradiente della posizione
dL0_h = jacobian(L0_h, x);
disp('1) Ordine 0 -> d(h):');
disp(dL0_h);

% Ordine 1: Gradiente della velocità
dL1_h = jacobian(L1_h, x);
disp('2) Ordine 1 -> d(L_F h):');
disp(dL1_h);

% Ordine 2: Gradiente dell'accelerazione (Qui compare theta!)
dL2_h = jacobian(L2_h, x);
disp('3) Ordine 2 -> d(L_F^2 h):');
disp(dL2_h);

% Ordine 3: Gradiente del jerk (Qui compare omega!)
dL3_h = jacobian(L3_h, x);
disp('4) Ordine 3 -> d(L_F^3 h):');
disp(dL3_h);

% Costruzione della Matrice di Osservabilita' Completa (8x6)
dO = [dL0_h; dL1_h; dL2_h; dL3_h];
disp('--- MATRICE DI OSSERVABILITA'' COMPLETA dO (8x6) ---');
disp(dO);

disp('1) Ricerca analitica delle singolarita'' tramite i Minori 6x6:');

% Minore 1: Uso solo le derivate dell'asse X (Righe 1,2,3,4, 5, 7)
Minore_X = dO([1, 2, 3, 4, 5, 7], :);
det_X = simplify(det(Minore_X));
disp('   Determinante del Minore basato sull''asse X:');
disp(det_X);

% Minore 2: Uso solo le derivate dell'asse Y (Righe 1,2,3,4, 6, 8)
Minore_Y = dO([1, 2, 3, 4, 6, 8], :);
det_Y = simplify(det(Minore_Y));
disp('   Determinante del Minore basato sull''asse Y:');
disp(det_Y);

disp(' ');
disp('CONCLUSIONE SUI MINORI:');
disp('Il Minore X si annulla se u1=0 oppure cos(theta)=0 (90 gradi).');
disp('Il Minore Y si annulla se u1=0 oppure sin(theta)=0 (0 gradi).');
disp('L''UNICA radice comune che annulla entrambi i determinanti e'' u1 = 0.');

disp('-----------------------------------------------------------------');
disp('2) Verifica globale tramite Rango della matrice 8x6:');

disp('   Rango generico (almeno un minore non nullo):');
disp(rank(dO));

disp('   Rango nella singolarita'' globale (u1 = 0, caduta libera):');
disp(rank(subs(dO, u1, 0)));

disp('   Rango nella singolarita'' risolta (theta = 90):');
disp(rank(subs(dO, theta, 90)));

% =========================================================================
% 3) Analisi con sensore aggiuntivo (GPS + IMU)
% =========================================================================
disp(' ');
disp('-----------------------------------------------------------------');
disp('3) Analisi con sensore IMU aggiunto (Uscita y = [X; Y; theta]):');

% Nuova uscita vettoriale (3 sensori)
L0_h_imu = [X; Y; theta];

% Prima derivata di Lie (Velocità)
L1_h_imu = jacobian(L0_h_imu, x) * x_dot;   

% Costruisco la matrice (Mi fermo qui! Ho già 6 righe)
dO_imu = [jacobian(L0_h_imu, x); 
          jacobian(L1_h_imu, x)];

disp('   Matrice dO con IMU (Basta solo la prima derivata!):');
disp(dO_imu);

disp('   Rango generico con IMU:');
disp(rank(dO_imu));

disp('   Rango se u1 = 0 (Motori spenti, caduta libera):');
disp(rank(subs(dO_imu, u1, 0)));

disp(' ');
disp('CONCLUSIONE FINALE:');
disp('Aggiungendo la misura dell''assetto, la matrice dO diventa la matrice Identita''.');
disp('L''osservabilita'' si svincola dalla traiettoria: il rango e'' 6 SEMPRE.');

disp('-----------------------------------------------');
disp('4) Identificazione Parametrica (Massa m e Inerzia J)');

% Stato esteso a 8 variabili
xi = [X; Y; theta; vx; vy; omega; m; J];

% Dinamica estesa (la derivata di m e J è 0)
xi_dot = [vx; vy; omega; -(1/m)*sin(theta)*u1; (1/m)*cos(theta)*u1 - g; (1/J)*u2; 0; 0];

% RICALCOLO tutte le derivate di Lie usando la NUOVA dinamica (xi_dot)
L0_h_ext = [X; Y];
L1_h_ext = jacobian(L0_h_ext, xi) * xi_dot;   
L2_h_ext = jacobian(L1_h_ext, xi) * xi_dot;   
L3_h_ext = jacobian(L2_h_ext, xi) * xi_dot;   
L4_h_ext = jacobian(L3_h_ext, xi) * xi_dot; % Nuova derivata per "scovare" J

% Matrice dO_ext (10 righe x 8 colonne)
% ATTENZIONE: Ora uso 'xi' per ottenere 8 colonne!
dO_ext = [jacobian(L0_h_ext, xi); 
          jacobian(L1_h_ext, xi); 
          jacobian(L2_h_ext, xi); 
          jacobian(L3_h_ext, xi); 
          jacobian(L4_h_ext, xi)];

disp('   Rango generico con m e J incogniti (Dovrebbe essere 8!):');
disp(rank(dO_ext));

% Testiamo i Bad Inputs
disp('   Rango con u2 = 0 (Drone non ruota -> J nascosto):');
disp(rank(subs(dO_ext, u2, 0))); % Vedrai che scende a 7

disp('   Rango con u1 = 0 (Caduta libera -> m e J nascosti):');
disp(rank(subs(dO_ext, u1, 0))); % Vedrai che scende a 4

disp('   Rango con u2 = 0 (Drone non ruota -> J nascosto):');
disp(rank(subs(dO_ext, theta, 90)));

disp('   Rango con u1 = 0 e u2 = 0 (Blackout totale motori):');
disp(rank(subs(dO_ext, [u1, u2], [0, 0])));

disp('-----------------------------------------------');
disp('4) Identificazione Parametrica con GPS + IMU');

syms X Y theta vx vy omega m J real
syms g u1 u2 real

% Stato esteso a 8 variabili
xi = [X; Y; theta; vx; vy; omega; m; J];

% Dinamica estesa (la derivata di m e J è 0)
xi_dot = [vx; vy; omega; -(1/m)*sin(theta)*u1; (1/m)*cos(theta)*u1 - g; (1/J)*u2; 0; 0];

% Aggiungiamo l'IMU: l'uscita ora ha 3 componenti!
L0_h_ext = [X; Y; theta]; 
L1_h_ext = jacobian(L0_h_ext, xi) * xi_dot;   
L2_h_ext = jacobian(L1_h_ext, xi) * xi_dot;   
% (Nota: con l'IMU basterebbe arrivare a L2 per scovare tutto, 
% ma calcoliamo fino a L4 per mantenere la matrice compatibile con i tuoi test)
L3_h_ext = jacobian(L2_h_ext, xi) * xi_dot;   
L4_h_ext = jacobian(L3_h_ext, xi) * xi_dot; 

% Matrice dO_ext (Ora avrà 15 righe x 8 colonne)
dO_ext = [jacobian(L0_h_ext, xi); 
          jacobian(L1_h_ext, xi); 
          jacobian(L2_h_ext, xi); 
          jacobian(L3_h_ext, xi); 
          jacobian(L4_h_ext, xi)];

disp('   Rango generico (m e J incogniti, GPS+IMU):');
disp(rank(dO_ext)); % Sarà 8

disp('   Rango con u2 = 0 (No sterzo -> J nascosto):');
disp(rank(subs(dO_ext, u2, 0))); % Sarà 7

disp('   Rango con u1 = 0 (Motori giù, ma sterzo attivo -> m nascosta):');
disp(rank(subs(dO_ext, u1, 0))); % Sarà 7

disp('   Rango con theta = 90 (Drone a coltello):');
disp(rank(subs(dO_ext, theta, pi/2))); % Sarà 8

disp('   Rango con u1 = 0 e u2 = 0 (Blackout totale):');
disp(rank(subs(dO_ext, [u1, u2], [0, 0]))); % Sarà 6