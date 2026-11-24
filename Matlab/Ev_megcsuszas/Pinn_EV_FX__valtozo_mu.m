clear; clc; close all;

%% 1. EV FIZIKAI PARAMÉTEREI (Negyed)
m = 450;            % Negyedjármű tömege (1800 kg-os EV / 4 kerék) [kg]
Jw = 1.2;           % Kerék + hajtáslánc redukált tehetetlenségi nyomatéka [kg*m^2]
r = 0.32;           % Kerék sugara [m]
g = 9.81;           % Nehézségi gyorsulás [m/s^2]
Fz = m * g;         % Függőleges kerékterhelés [N]
c_aero = 0.35;      % Légellenállási együttható (1 kerék) [N*s^2/m^2]
f_roll = 0.012;     % Gördülési ellenállási tényező [-]

% Burckhardt gumiabroncs-modell paraméterek (általános személyautó)
c1 = 1.28;          % Tapadási csúcsérték-tényező
c2 = 23.99;         % Csúszási merevség (alakparaméter) - kis csúszásra nagyobb vonóerő
c3 = 0.52;          % Nagy csúszásnál fellépő esés - optimális csúszási pont

%% 2. IDŐABLAK, MOTORNYOMATÉK ÉS ÚTTAPADÁS PROFIL
T_max = 30;                         % Szimulációs idő [s]
N_data = round(T_max * 20);       % Mintavételi pontok száma (20 Hz)
t_meres = linspace(0, T_max, N_data)';

% Motornyomaték profil [Nm]
T_motor_fun = @(t) 700 .* (1 <= t & t <= 4) - 500 .* (t >= 6 & t <= 9) ...
                 + 350 .* (12 <= t & t <= 18) - 250 .* (t >= 21 & t <= 28);

% Változó úttapadás profil: száraz (0.85) -> csúszós (0.30)
mu_fun = @(t) 0.85 .* (t < 9) + 0.30 .* (t >= 9);

%% 3. Adat generálás
% Állapotvektor: y(1) = omega, y(2) = v 
v0 = 5.0; %[m/s]
y0 = [v0 / r; v0];

ode_ev = @(t, y) evWheelDynamics(t, y, T_motor_fun, mu_fun, m, Jw, r, Fz, c_aero, f_roll, c1, c2, c3);
[~, y_tiszta] = ode45(ode_ev, t_meres, y0);

omega_tiszta = y_tiszta(:, 1);
v_tiszta = y_tiszta(:, 2);

% Referencia-mennyiségek kiszámítása az ellenőrzéshez (csúszás, vonóerő, gyorsulás)
T_vec = T_motor_fun(t_meres);
mu_vec = mu_fun(t_meres);
v_ker = r * omega_tiszta;
lambda_vec = (v_ker - v_tiszta) ./ max(max(v_ker, v_tiszta), 0.5);
Fx_vec = Fz .* mu_vec .* (c1 * (1 - exp(-c2 * abs(lambda_vec))) - c3 * abs(lambda_vec)) .* sign(lambda_vec);
F_res_tiszta = c_aero * v_tiszta.^2 + f_roll * Fz * tanh(10 * v_tiszta);
ax_tiszta = (Fx_vec - F_res_tiszta) / m;

% Szenzorzaj hozzáadása
%rng(42);
omega_zajos = omega_tiszta + 0.1 * randn(size(omega_tiszta));
v_zajos = v_tiszta + 0.05 * randn(size(v_tiszta));
ax_zajos = ax_tiszta + 0.1 * randn(size(ax_tiszta));

% Skálázási tényezők a neurális hálózat normalizálásához
scale_T     = max(max(abs(T_vec)), 100);
scale_v     = max(max(abs(v_zajos)), 5);
scale_omega = max(max(abs(omega_zajos)), 15);
scale_Fx    = max(max(abs(m * ax_zajos)), 500);

% Hálózat bemenete: [T_motor_norm, v_zajos_norm, mu]
X_in_dl = dlarray([T_vec / scale_T, v_zajos / scale_v, omega_zajos / scale_omega]', 'CB');

% Mért jelek dlarray formátumban a fizikai veszteségfüggvényhez
omega_dl = dlarray(omega_zajos', 'CB');
v_dl = dlarray(v_zajos', 'CB');
ax_dl = dlarray(ax_zajos', 'CB');
domega_dt = dlarray(gradient(omega_zajos, t_meres)', 'CB');
T_dl = dlarray(T_vec', 'CB');

%Lmabda szurese hogy mu tanulhato legyen es ne minimumba tartson
omega_sima  = smoothdata(omega_zajos, 'gaussian', 9);
v_sima      = smoothdata(v_zajos, 'gaussian', 9);
v_ker_sima  = r * omega_sima;
lambda_sima = (v_ker_sima - v_sima) ./ max(max(v_ker_sima, v_sima), 0.5);
lambda_dl   = dlarray(lambda_sima', 'CB');

%% 4. ARCHITEKTÚRA ÉS FIZIKAI PARAMÉTEREK CSOMAGOLÁSA
% Bemenet (3): [T_motor, v, omega] -> Kimenet (1): [Fx_hat]
neuron_szam = 32;
layers = [
    featureInputLayer(3, 'Normalization', 'none')
    fullyConnectedLayer(neuron_szam)
    tanhLayer
    fullyConnectedLayer(neuron_szam)
    tanhLayer
    fullyConnectedLayer(neuron_szam)
    tanhLayer
    fullyConnectedLayer(2)
];
net = dlnetwork(layers);

physConsts = struct('m', m, 'Jw', Jw, 'r', r, 'Fz', Fz, 'c_aero', c_aero, 'f_roll', f_roll, ...
                    'c1', c1, 'c2', c2, 'c3', c3, 'scale_Fx', scale_Fx, 'scale_v', scale_v, 'domega_dt', domega_dt, ...
                    'T_dl', T_dl, 'scale_T', scale_T, 'scale_omega', scale_omega, 'lambda_dl', lambda_dl);

%% 5. ELSŐ SZAKASZ: ADAM TANÍTÁS
adam_epochs = 7000;      % Kicsit több epoch kell a 2 kimenet miatt
lbfgs_iterations = 300;
global_learnRate = 0.002;

trailingAvg_net = [];
sqTrailingAvg_net = [];

total_iterations = adam_epochs + lbfgs_iterations;
loss_history = zeros(total_iterations, 1);

fprintf('=== 1. SZAKASZ: ADAM (Összesen %d epoch) ===\n', adam_epochs);
total_timer = tic;
adam_timer = tic;

for epoch = 1:adam_epochs
    [loss, grad_net] = dlfeval(@evalLossAndGradients, net, X_in_dl, omega_dl, v_dl, ax_dl, physConsts);

    [net, trailingAvg_net, sqTrailingAvg_net] = adamupdate(net, grad_net, trailingAvg_net, sqTrailingAvg_net, epoch, global_learnRate);

    loss_history(epoch) = extractdata(loss);

    if mod(epoch, 500) == 0
        fprintf('Adam Epoch %4d/%d | Össz loss: %.6f\n', epoch, adam_epochs, loss_history(epoch));
    end
end

adam_time = toc(adam_timer);
fprintf('Adam futási idő: %.2f másodperc\n', adam_time);

%% 6. MÁSODIK SZAKASZ: L-BFGS FINOMHANGOLÁS
fprintf('\n=== 2. SZAKASZ: L-BFGS FINOMHANGOLÁS ===\n');
lbfgs_timer = tic;
lbfgs_state = [];

lossFcn = @(net_in) dlfeval(@evalLossAndGradients, net_in, X_in_dl, omega_dl, v_dl, ax_dl, physConsts);

for iter = 1:lbfgs_iterations
    [net, lbfgs_state] = lbfgsupdate(net, lossFcn, lbfgs_state);
    [loss_lbfgs, ~] = lossFcn(net);

    idx = adam_epochs + iter;
    loss_history(idx) = extractdata(loss_lbfgs);

    if mod(iter, 100) == 0 || iter == lbfgs_iterations
        fprintf('L-BFGS Iter %4d/%d | Össz loss: %.6f\n', ...
            iter, lbfgs_iterations, loss_history(idx));
    end
end

lbfgs_time = toc(lbfgs_timer);
total_time = toc(total_timer);
fprintf('L-BFGS futási idő: %.2f másodperc | Teljes idő: %.2f másodperc\n', lbfgs_time, total_time);

%% 7. KIÉRTÉKELÉS ÉS ÁBRÁZOLÁS
pred_all   = extractdata(predict(net, X_in_dl));
Fx_nn_pred = pred_all(1, :)' * scale_Fx;
mu_nn_pred = 0.1 + 1.0 * (1 ./ (1 + exp(-pred_all(2, :)')));
% Sample & Hold: csak akkor frissítjük a mu-t, ha van mérhető motornyomaték (> 50 Nm)
mu_tartott = mu_nn_pred;
utolso_ervenyes_mu = 0.85; % Alapértelmezett induló érték (pl. száraz aszfalt), amíg nincs első gázadás

for k = 1:length(mu_tartott)
    if abs(T_vec(k)) > 50
        utolso_ervenyes_mu = mu_nn_pred(k);
    else
        mu_tartott(k) = utolso_ervenyes_mu;
    end
end
F_res_zajos = c_aero * v_zajos.^2 + f_roll * Fz * tanh(10 * v_zajos);
Fx_imu_nyers = m * ax_zajos + F_res_zajos;

rel_hiba = mean(abs(Fx_nn_pred - Fx_vec)) / max(abs(Fx_vec)) * 100;
fprintf('\n=== VÉGEREDMÉNY ===\n');
fprintf('Átlagos relatív becslési hiba (Fx): %.2f%%\n', rel_hiba);

% 1. Ábra: A nem mérhető vonó-/fékezőerő becslése
figure;
plot(t_meres, Fx_imu_nyers, 'k.', 'MarkerSize', 5); hold on;
plot(t_meres, Fx_vec, 'b-', 'LineWidth', 2);
plot(t_meres, Fx_nn_pred, 'r--', 'LineWidth', 2);
title(sprintf('1. Becsült vonóerő F_x'));
xlabel('Idő [s]');
ylabel('Vonóerő F_x [N]');
legend('Mérési adatokból számolt F_x', 'Zaj nélküli F_x', 'PINN predikció', 'Location', 'best');
grid on;

% 2. Ábra: Veszteségfüggvény komponensek alakulása
figure;
semilogy(1:total_iterations, loss_history, 'k-', 'LineWidth', 1.5); hold on;
title('2. Veszteségfüggvény alakulása');
xlabel('Tanítási lépés');
ylabel('Loss');
legend('Teljes loss','Location', 'best');
grid on;

% 3. Ábra: Változó úttapadás (mu) becslése
figure;
plot(t_meres, mu_vec, 'b-', 'LineWidth', 2); hold on;
plot(t_meres, mu_tartott, 'r--', 'LineWidth', 2);
title('3. Változó úttapadás (\mu) becslése');
xlabel('Idő [s]');
ylabel('\mu [-]');
legend('Valós \mu(t)', 'PINN becsült \mu(t)', 'Location', 'best');
ylim([0, 1.1]);
grid on;

%% Pinn
function [loss, grad] = evalLossAndGradients(...
    net_in, X_in_dl, omega_dl, v_dl, ax_dl, p)

    % Hálózat becslése: F_x_hat [N], mu
    out = forward(net_in, X_in_dl);
    Fx_pred = out(1, :) * p.scale_Fx;
    mu_hat = 0.1 + 1.0 * sigmoid(out(2, :));

    % Newton 2
    % v' * m = Fx - F_res
    % 0 = Fx_pred - F_res - m * a
    F_res = p.c_aero .* (v_dl.^2) + p.f_roll .* p.Fz .* tanh(10 .* v_dl);
    res_motion = (Fx_pred - F_res - p.m .* ax_dl) / p.scale_Fx;
    loss_motion = mean(res_motion.^2, 'all');

    % Burckhardt egyenlet
    % Fx = Fz*mu*(c1*(1-e^(-c2*|lambda|))-c3*|lambda|)
    %v_ker_mert = p.r .* omega_dl;
    %lambda_mert = (v_ker_mert - v_dl) ./ max(max(v_ker_mert, v_dl), 0.5);
    aktiv_maszk = abs(p.T_dl) > 50;
    Fx_burck = p.Fz .* mu_hat .* (p.c1 .* (1 - exp(-p.c2 .* abs(p.lambda_dl))) - p.c3 .* abs(p.lambda_dl)) .* tanh(100 .* p.lambda_dl);
    res_slip = (Fx_pred - Fx_burck) / p.scale_Fx;
    loss_slip = mean((res_slip .* aktiv_maszk).^2, 'all');

    % Kerék forgásegyenlet 
    % w' * Jw = T_m - r * Fx
    res_wheel = (p.T_dl - p.r .* Fx_pred - p.Jw .* p.domega_dt) / p.scale_T;
    loss_wheel = mean(res_wheel.^2, 'all');    

    % Simasági büntetés a mu_hat időbeli ugrálása ellen
    loss_mu_smooth = mean((mu_hat(2:end) - mu_hat(1:end-1)).^2, 'all');
    
    % Szumma loss
    loss = loss_motion + 0.5 * loss_slip + 0.5 * loss_wheel + 0.05 * loss_mu_smooth;
    grad = dlgradient(loss, net_in.Learnables);
end

%% Diff egyenlet
function dydt = evWheelDynamics(t, y, T_motor_fun, mu_fun, m, Jw, r, Fz, c_aero, f_roll, c1, c2, c3)
    omega = y(1);
    v = y(2);
    
    T_m = T_motor_fun(t);
    mu = mu_fun(t);
    
    % Kerékcsúszás
    v_wheel = r * omega;
    lambda = (v_wheel - v) / max([abs(v_wheel), abs(v), 0.5]);
    
    % Burckhardt gumiabroncs vonó-/fékezőerő:
    % Fx = Fz*mu*(c1*(1-e^(-c2*|lambda|))-c3*|lambda|)
    Fx = Fz * mu * (c1 * (1 - exp(-c2 * abs(lambda))) - c3 * abs(lambda)) * sign(lambda);
    
    % Menetellenállások (légellenállás + gördülési ellenállás)
    F_res = c_aero * v^2 + f_roll * Fz * tanh(10 * v);
    
    % Mozgásegyenletek
    % omega' * J = T_m - r * F_x
    domega_dt = (T_m - r * Fx) / Jw;
    % v' * m = Fx - F_res
    dv_dt = (Fx - F_res) / m;
    
    dydt = [domega_dt; dv_dt];
end