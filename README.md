# Progetto di Robotica e Controllo Non Lineare

Questo repository contiene l'implementazione, l'analisi teorica e le simulazioni relative a due sistemi robotici distinti:
1. **Esercizio 1: Manipolatore Industriale ABB IRB 120** (Python) — Validazione cinematica, controllo in coppia calcolata (Computed Torque), controllo adattivo di Li-Slotine, pianificazione del moto con evitamento ostacoli (Campi Potenziali) e analisi in frequenza.
2. **Esercizio 2: VTOL Planare** (MATLAB) — Analisi di accessibilità (Teorema di Chow), controllabilità locale (STLC / Kalman), osservabilità non lineare e identificazione parametrica, Feedback Linearization con estensione dinamica e confronto tra controllori LQR, LQI e Sliding Mode Control (SMC).

---

## Struttura del Repository

```text
├── Presentazioni/
│   ├── Tavola_1_Cecchi.pptx
│   └── Tavole_2_3_Cecchi.pptx
│
├── Esercizio_1_ABB_IRB120/ (Python)
│   ├── cinematic_validation.py    # Validazione cinematica diretta/inversa e differenziale
│   ├── CT.py                      # Controllo Computed Torque (CT) nominale
│   ├── CT_robustezza.py           # Test di robustezza del controllo CT con incertezza di carico
│   ├── Li_slotine_liss_all.py     # Controllo adattivo di Li-Slotine (stima completa parametri)
│   ├── Li_Slotine_liss_m_bar.py   # Controllo adattivo di Li-Slotine (stima massa/baricentro)
│   ├── fourier_debole.py          # Analisi di Fourier con eccitazione debole
│   ├── fourier_forte.py           # Analisi di Fourier con eccitazione forte
│   ├── Motion_planning.py         # Pianificazione del moto base
│   ├── MP_cerchio.py              # Traiettoria circolare con CLIK 2° ordine e campi potenziali
│   └── MP_liss.py                 # Traiettoria di Lissajous 3D con multi-ostacolo e campi potenziali
│
└── Esercizio_2_VTOL_Planare/ (MATLAB)
    ├── accessibility_vtol.m       # Verifica accessibilità tramite Parentesi di Lie (Teorema di Chow)
    ├── controllability_vtol.m     # Verifica STLC tramite linearizzazione Jacobiana e Matrice di Kalman
    ├── osservability_vtol.m       # Analisi di osservabilità non lineare, singolarità e identificazione (m, J)
    └── FL_vtol.m                  # Dynamic Feedback Linearization + simulazione (LQR / LQI / SMC)
```

---

## Esercizio 1: Manipolatore ABB IRB 120 (Python)

### Funzionalità Principali
- **Cinematica Nativa e Differenziale:** Calcolo della cinematica diretta tramite parametri DH standard dell'ABB IRB 120, matrice Jacobiana geometrica e pseudoinversa smorzata (**Damped Least Squares - DLS**) per la gestione delle singolarità.
- **Motion Planning e Evitamento Ostacoli (`MP_cerchio.py`, `MP_liss.py`):**
  - Inversione cinematica del **2° ordine (CLIK)** per inseguire traiettorie circolari e curve di Lissajous 3D con orientazione variabile (tilt).
  - Algoritmo di evitamento ostacoli basato su **Campi Potenziali Artificiali** con componente repulsiva e termine a **vortice** per prevenire minimi locali.
  - Animazione 3D esportata automaticamente in video (`robot_simulation.mp4`).
- **Controllo Dinamico Ibrido:**
  - Fase di postura gestita tramite controllo `PD_GRAV` (PD + compensazione di gravità).
  - Fase di traiettoria gestita tramite `COMP_TORQUE` (Computed Torque) con rampa dinamica per l'applicazione graduale del carico utile (massa e tensore d'inerzia).
  - Controllo adattivo **Li-Slotine** per compensare variazioni/incertezze parametriche.

### Dipendenze Python
Per eseguire gli script Python è necessario installare le seguenti librerie:
```bash
pip install numpy matplotlib roboticstoolbox-python spatialmath-python imageio-ffmpeg ipython
```

### Esecuzione
Esegui uno qualsiasi degli script direttamente da terminale o da ambiente Jupyter/Colab:
```bash
python MP_liss.py
python MP_cerchio.py
```
Al termine dell'esecuzione verranno mostrati i grafici relativi a:
- Errore di inseguimento cartesiano (globale, deviazione DLS, errore dinamico CT).
- Errore di tracciamento angolare (tilt).
- Coppie ai motori ($\tau_1, \dots, \tau_6$).
- Indice di manipolabilità di Yoshikawa ($w$) e numero di condizionamento ($\text{cond}(J)$).
- Confronto 3D tra traiettoria desiderata, riferimento DLS e scia reale del robot.

---

## Esercizio 2: VTOL Planare (MATLAB)

### Analisi Teoriche
1. **`accessibility_vtol.m` — Accessibilità (Teorema di Chow):**
   - Definisce il modello affine nello spazio di stato $x = [X, Y, \theta, v_x, v_y, \omega]^T$.
   - Calcola le parentesi di Lie iterate fino al 3° ordine per costruire la distribuzione di accessibilità $\Delta$.
   - Verifica simbolicamente che $\det(\Delta) \neq 0$ (rango pieno 6), dimostrando che il sistema è localmente fortemente accessibile.

2. **`controllability_vtol.m` — Controllabilità Locale (STLC):**
   - Linearizza il sistema attorno alla condizione di hovering ($\theta = 0, u_1 = mg$).
   - Costruisce la matrice di controllabilità di Kalman $\mathcal{C}$ e ne verifica il rango pieno (6).

3. **`osservability_vtol.m` — Osservabilità Non Lineare e Identificazione:**
   - Calcola la co-distribuzione di osservabilità tramite derivate di Lie dell'uscita $h(x) = [X, Y]^T$.
   - Individua analiticamente le singolarità tramite i minori $6 \times 6$ (caduta libera $u_1 = 0$).
   - Dimostra come l'aggiunta di un sensore **IMU** ($y = [X, Y, \theta]^T$) svincoli l'osservabilità dalla traiettoria garantendo sempre rango 6.
   - Estende lo stato a 8 variabili per analizzare l'identificabilità parametrica di massa $m$ e inerzia $J$ sotto diversi *bad inputs* ($u_1 = 0$, $u_2 = 0$, $\theta = \pi/2$).

### Controllo e Simulazione (`FL_vtol.m`)
- **Dynamic Feedback Linearization:** Applica due estensioni dinamiche (due integratori sulla spinta $u_1$) per rendere invertibile la matrice di disaccoppiamento $E(x)$ alla derivata quarta (*snap*), trasformando il sistema in due catene di integratori disaccoppiate per $X$ e $Y$.
- **Controllori Implementati:** È possibile selezionare il controllore modificando la variabile `TIPO_CONTROLLO` nello script:
  - `'LQR'` — Regolatore lineare quadratico.
  - `'LQI'` — Regolatore lineare quadratico con azione integrale per reiezione di disturbi costanti (vento a gradino a $t = 15\text{ s}$).
  - `'SMC'` — Integral Sliding Mode Control con funzione continua $\tanh(s/\varepsilon)$ per ridurre il *chattering*.
- **Output:** Genera grafici di traiettoria (curva di Lissajous 3:2), errori di inseguimento, sforzo di controllo ($U_1, U_2$), velocità e salva l'animazione video in `Animazione_Inseguimento.mp4`.

### Requisiti MATLAB
- **Symbolic Math Toolbox** (per `syms`, `jacobian`, `simplify`, `matlabFunction`).
- **Control System Toolbox** (per `lqr`).

### Esecuzione
Aprire MATLAB nella cartella degli script ed eseguire i file in sequenza o singolarmente:
```matlab
accessibility_vtol
controllability_vtol
osservability_vtol
FL_vtol
```

---

## Autore
Progetto realizzato da Cecchi (presentazioni allegate: `Tavola_1_Cecchi.pptx`, `Tavole_2_3_Cecchi.pptx`).
