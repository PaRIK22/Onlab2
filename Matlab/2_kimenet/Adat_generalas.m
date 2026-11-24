clear; clc; close all;

%% 1. ALAPBEÁLLÍTÁSOK ÉS PARAMÉTEREK
N_train = 5000;             % Tanító minták száma
N_test  = 1000;             % Független teszt minták száma
t_burn_in = 30.0;          % Eldobandó tranziens idő [s]
T_ablak   = 10.0;          % Időablak hossza [s]

% Mintavételezés felbontása
K_sensors = 15;            % Ritka mérési pontok száma a bemeneten
N_fine    = 200;           % Finom felbontás a valós pályához és a fizikához
zaj_szint = 0.02;          % 2% additív Gauss-zaj a méréseken

% Időtengelyek
t_local_fine = linspace(0, T_ablak, N_fine);              % Finom időskála az ablakban
t_sensors    = linspace(0, T_ablak, K_sensors);           % A 15 szenzorpont helye
t_sim        = linspace(0, t_burn_in + T_ablak, 1000);    % Teljes szimulációs időtengely

%% 2. TANÍTÓ HALMAZ GENERÁLÁSA (TRAIN DATASET)
rng(42); % Reprodukálható tanító adatok
fprintf('Tanító adathalmaz generálása (%d minta)...\n', N_train);

% Helyfoglalás
X_train_sparse = zeros(N_train, K_sensors); % 15 ritka, zajos mérési pont (hálózat bemenete)
Y_train_fine   = zeros(N_train, N_fine);    % 200 pontos tiszta referencia pálya
Y_train_mu     = zeros(N_train, 1);         % Valós mu érték

for i = 1:N_train
    % mu sorsolása a [0.8, 2.2] tartományból
    mu_val = 0.8 + 1.4 * rand();
    
    % Kezdeti állapot (nem nulla)
    x0 = [ -1.5 + 3.0*rand(); -1.5 + 3.0*rand() ];
    if norm(x0) < 0.2, x0 = [1.0; 0.0]; end
    
    % Szimuláció ode45-tel
    ode_vdp = @(t, x) [x(2); mu_val * (1 - x(1)^2) * x(2) - x(1)];
    [~, x_full] = ode45(ode_vdp, t_sim, x0);
    
    % Állandósult határciklus levágása a burn-in szakasz után
    t_abs_fine = linspace(t_burn_in, t_burn_in + T_ablak, N_fine);
    x_fine = interp1(t_sim, x_full(:, 1), t_abs_fine);
    
    % 15 ritka mérési pont kiválasztása és zaj hozzáadása
    t_abs_sensors = linspace(t_burn_in, t_burn_in + T_ablak, K_sensors);
    x_sensors = interp1(t_sim, x_full(:, 1), t_abs_sensors);
    x_sensors_noisy = x_sensors + zaj_szint * randn(size(x_sensors));
    
    % Eltárolás
    X_train_sparse(i, :) = x_sensors_noisy;
    Y_train_fine(i, :)   = x_fine;
    Y_train_mu(i)       = mu_val;
end

save('vdp_train_data.mat', 'X_train_sparse', 'Y_train_fine', 'Y_train_mu', 't_local_fine', 't_sensors', 'K_sensors', 'N_fine');
fprintf('Tanító adathalmaz elmentve: vdp_train_data.mat\n');

%% 3. FÜGGETLEN TESZT HALMAZ GENERÁLÁSA (TEST DATASET)
rng(2026); % Eltérő seed
fprintf('Független teszt adathalmaz generálása (%d minta)...\n', N_test);

X_test_sparse = zeros(N_test, K_sensors);
Y_test_fine   = zeros(N_test, N_fine);
Y_test_mu     = zeros(N_test, 1);

for i = 1:N_test
    mu_val = 0.8 + 1.4 * rand();
    
    x0 = [ -1.5 + 3.0*rand(); -1.5 + 3.0*rand() ];
    if norm(x0) < 0.2, x0 = [1.0; 0.0]; end
    
    ode_vdp = @(t, x) [x(2); mu_val * (1 - x(1)^2) * x(2) - x(1)];
    [~, x_full] = ode45(ode_vdp, t_sim, x0);
    
    t_abs_fine = linspace(t_burn_in, t_burn_in + T_ablak, N_fine);
    x_fine = interp1(t_sim, x_full(:, 1), t_abs_fine);
    
    t_abs_sensors = linspace(t_burn_in, t_burn_in + T_ablak, K_sensors);
    x_sensors = interp1(t_sim, x_full(:, 1), t_abs_sensors);
    x_sensors_noisy = x_sensors + zaj_szint * randn(size(x_sensors));
    
    X_test_sparse(i, :) = x_sensors_noisy;
    Y_test_fine(i, :)   = x_fine;
    Y_test_mu(i)       = mu_val;
end

save('vdp_test_data.mat', 'X_test_sparse', 'Y_test_fine', 'Y_test_mu', 't_local_fine', 't_sensors', 'K_sensors', 'N_fine');
fprintf('Független teszt adathalmaz elmentve: vdp_test_data.mat\n');
