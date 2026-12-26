% =========================================================================
% Analisi di Controllabilità Locale (Condizione iii) - Linearizzazione
% =========================================================================
clear all; close all; clc;
disp('--- INIZIO ANALISI S.T.L.C. (Linearizzazione Jacobiana) ---');

% 1. Variabili simboliche
syms X Y theta vx vy omega real
syms m J g u1 u2 real

% Vettori di stato e di ingresso
x = [X; Y; theta; vx; vy; omega];
u = [u1; u2];

% 2. Equazioni del sistema completo (F(x,u))
% Nessuna separazione tra deriva f(x) e ingressi g(x), 
% usiamo le equazioni fisiche dirette.
F = [vx; 
     vy; 
     omega; 
     -(1/m)*sin(theta)*u1; 
     (1/m)*cos(theta)*u1 - g; 
     (1/J)*u2];

% 3. Calcolo delle Matrici Jacobiane simboliche
disp('Calcolo le matrici Jacobiane A (df/dx) e B (df/du)...');
A_sym = jacobian(F, x);
B_sym = jacobian(F, u);

% 4. Valutazione nel punto di equilibrio (Hovering)
% theta = 0, spinta u1 = m*g per bilanciare la gravità.
%
% NOTA TEORICA: Valutare lo Jacobiano imponendo u1 = mg equivale 
% matematicamente a effettuare una traslazione affine dell'ingresso 
% (\delta u) tale per cui la nuova deriva si annulla nell'origine. 
% Questo ci permette di verificare la Condizione (iii) per l'S.T.L.C.
disp('Valuto A e B nel punto di equilibrio (theta=0, u1=mg)...');
A_eq = subs(A_sym, [theta, u1], [0, m*g]);
B_eq = subs(B_sym, [theta, u1], [0, m*g]);

disp('Matrice A linearizzata:');
disp(A_eq);
disp('Matrice B linearizzata:');
disp(B_eq);

% 5. Costruzione della Matrice di Controllabilità di Kalman
disp('Costruzione della Matrice di Kalman C = [B, AB, A^2B, A^3B, A^4B, A^5B]...');
C_Kalman = [B_eq, A_eq*B_eq, (A_eq^2)*B_eq, (A_eq^3)*B_eq, (A_eq^4)*B_eq, (A_eq^5)*B_eq];

% 6. Calcolo del Rango
rango_C = rank(C_Kalman);
disp('Il rango della Matrice di Controllabilità è:');
disp(rango_C);

if rango_C == 6
    disp(' ');
    disp('RISULTATO: La matrice di Kalman ha rango pieno (6).');
    disp('Il sistema linearizzato è controllabile.');
    disp('-> S.T.L.C. garantita tramite la Condizione (iii)!');
else
    disp('Il sistema non è completamente controllabile linearmente.');
end