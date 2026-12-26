% =========================================================================
% Analisi di Accessibilità - VTOL Planare (Teorema di Chow)
% =========================================================================
clear all; close all; clc;

disp('--- INIZIO ANALISI DI ACCESSIBILITA'' (Teorema di Chow) ---');

% 1. Definizione delle variabili simboliche di stato e dei parametri
syms X Y theta vx vy omega real
syms m J g real

% Vettore di stato: x = [Pos_X, Pos_Y, Angolo, Vel_X, Vel_Y, Vel_Angolare]^T
x = [X; Y; theta; vx; vy; omega];

% 2. Definizione dei campi vettoriali (Modello Affine: x_dot = f + g1*u1 + g2*u2)

% f(x): Campo vettoriale di deriva (Drift)
f = [vx; 
     vy; 
     omega; 
     0; 
     -g; 
     0];

% g1(x): Campo di ingresso della Spinta (Thrust)
g1 = [0; 
      0; 
      0; 
      -(1/m)*sin(theta); 
      (1/m)*cos(theta); 
      0];

% g2(x): Campo di ingresso della Coppia (Torque)
g2 = [0; 
      0; 
      0; 
      0; 
      0; 
      1/J];

% 3. Funzione per il calcolo delle Parentesi di Lie
% Definizione: [A, B] = (Jacobiano di B rispetto a x)*A - (Jacobiano di A rispetto a x)*B
lie_bracket = @(A, B) simplify(jacobian(B, x)*A - jacobian(A, x)*B);

% 4. Calcolo della Distribuzione di Accessibilità (Parentesi Iterate)
disp('Calcolo dei campi vettoriali e delle Parentesi di Lie...');

v1 = g1; % Genera accelerazione lungo l'asse del muso
v2 = g2; % Genera accelerazione angolare

% Ordine 1
v3 = lie_bracket(f, g1); % Velocità generata dalla spinta
v4 = lie_bracket(f, g2); % Velocità angolare generata dalla coppia

% Ordine 2: Questo è il passo CHIAVE. Cosa succede se applico la coppia (g2) 
% mentre ho la velocità di spinta (v3)? Ottengo l'accelerazione laterale!
v5 = lie_bracket(g2, v3); 

% Ordine 3: Come per le altre velocità, calcolo l'effetto della deriva 
% sull'accelerazione laterale per ottenere la velocità laterale
v6 = lie_bracket(f, v5);

% 5. Costruzione della Matrice di Accessibilità
% Se questi 6 vettori sono linearmente indipendenti, il sistema è accessibile
Delta = [v1, v2, v3, v4, v5, v6];

% 6. Verifica del Teorema di Chow
disp('Calcolo del determinante della matrice di accessibilità...');
% Per verificare il rango pieno (6), il determinante di questa matrice quadrata (6x6) 
% non deve essere nullo.
det_Delta = simplify(det(Delta));

disp('Il determinante della matrice Delta è:');
disp(det_Delta);

if det_Delta ~= 0
    disp(' ');
    disp('RISULTATO: Il determinante NON è nullo!');
    disp('Il rango della distribuzione è pari a 6 (dimensione dello spazio di stato).');
    disp('-> Il sistema E'' LOCALMENTE FORTEMENTE ACCESSIBILE secondo il Teorema di Chow.');
else
    disp('Il sistema perde rango.');
end

disp(' ');
disp('--- VETTORI DELLA DISTRIBUZIONE DI ACCESSIBILITA'' ---');

disp('v1 = g1 (Attuazione diretta della spinta):');
disp(v1);

disp('v2 = g2 (Attuazione diretta della coppia):');
disp(v2);

disp('v3 = [f, g1] (Velocità derivante dalla spinta):');
disp(v3);

disp('v5 = [g2, [f, g1]] (Accelerazione accoppiata):');
disp(v5);

disp('v6 = [f, [g_2, [f, g_1]]]  (Traslazione laterale):');
disp(v6);