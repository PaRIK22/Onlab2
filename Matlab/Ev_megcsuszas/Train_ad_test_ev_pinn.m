clear; clc; close all;

%% 1. TANÍTÓ ADATBÁZIS BETÖLTÉSE
load('ev_train_dataset_1000.mat');
fprintf('Adatbázis betöltve: %d menet (%d tanítópont)\n', N_menetek, length(T_all));

% Hálózat bemenete (5 jellemző): [T_norm, v_norm, omega_norm, lambda_sima_norm, ax_sima_norm]
X_train_dl = dlarray([T_all / scales.T, ...
                      v_zajos_all / scales.v, ...
                      w_zajos_all / scales.omega, ...
                      lambda_s_all / scales.lambda, ...
                      ax_s_all / scales.ax]', 'CB');

% Fizikai veszteségfüggvényhez szükséges vektorok dlarray-ben
v_dl = dlarray(v_zajos_all', 'CB');
ax_dl = dlarray(ax_zajos_all', 'CB');
dw_dt_dl  = dlarray(dw_dt_all', 'CB');
T_dl = dlarray(T_all', 'CB');
lambda_dl = dlarray(lambda_s_all', 'CB');
p.scales = scales;

%% 2. MÉLYEBB ARCHITEKTÚRA AZ ÁLTALÁNOSÍTÁSHOZ
% 5 bemenet -> 3 rejtett réteg (64-64-64 neuron) -> 2 kimenet [Fx_norm, mu_raw]
neuron_szam = 32;
layers = [
    featureInputLayer(5, 'Normalization', 'none')
    fullyConnectedLayer(neuron_szam)
    tanhLayer
    fullyConnectedLayer(neuron_szam)
    tanhLayer
    fullyConnectedLayer(neuron_szam)
    tanhLayer
    %fullyConnectedLayer(neuron_szam)
    %tanhLayer
    fullyConnectedLayer(2)
];
net = dlnetwork(layers);

%% 3. MINI-BATCH ADAM TANÍTÁS (24 000 ponton)
num_epochs = 100;       % Megnövelt epochszám a pontosabb konvergenciához
miniBatchSize  = 1024;      % Egyszerre 1024 pontból számol gradienst
N_osszes = size(X_train_dl, 2);
num_iterations = floor(N_osszes / miniBatchSize);
learnRate  = 0.002;
total_iterations = num_epochs * num_iterations;

trailingAvg = [];
sqTrailingAvg = [];
loss_history = zeros(num_epochs, 1);

fprintf('\n=== TÖBBMENETES TANÍTÁS INDÍTÁSA (%d epoch, batch: %d) ===\n', num_epochs, miniBatchSize);
train_timer = tic;

for epoch = 1:num_epochs
    % Teljes véletlen keverés (mivel nincs időbeli szomszédságot büntető tag)
    perm_idx = randperm(N_osszes);
    epoch_loss = 0;
    
    for iter = 1:num_iterations
        idx_batch = perm_idx((iter - 1) * miniBatchSize + 1 : iter * miniBatchSize);
        
        X_b = X_train_dl(:, idx_batch);
        v_b = v_dl(:, idx_batch);
        ax_b = ax_dl(:, idx_batch);
        
        p_b = p;
        p_b.dw_dt = dw_dt_dl(:, idx_batch);
        p_b.T_dl = T_dl(:, idx_batch);
        p_b.lambda_dl = lambda_dl(:, idx_batch);
        
        global_iter = (epoch - 1) * num_iterations + iter;
        [loss, grad] = dlfeval(@evalMultiLoss, net, X_b, v_b, ax_b, p_b);
        [net, trailingAvg, sqTrailingAvg] = adamupdate(net, grad, trailingAvg, sqTrailingAvg, global_iter, learnRate);
        
        current_loss = extractdata(loss);
        loss_history(global_iter) = current_loss; % <-- EZT ADD HOZZÁ: mentés minden lépésnél
        epoch_loss = epoch_loss + extractdata(loss);
    end
    
    avg_epoch_loss = epoch_loss / num_iterations;
    
    % Tanulási ráta fokozatos csökkentése a finomhangoláshoz
    if epoch == round(num_epochs/2) || epoch == round(num_epochs/4)
        learnRate = learnRate * 0.5;
    end
    
    if mod(epoch, 25) == 0 || epoch == 1
        fprintf('Epoch %3d/%d | Átlagos Loss: %.6f | LR: %.5f\n', ...
            epoch, num_epochs, avg_epoch_loss, learnRate);
    end
end

fprintf('Tanítás kész! Teljes idő: %.2f másodperc\n', toc(train_timer));

%% 4. TESZTELÉS EGY TELJESEN ÚJ, SOSEM LÁTOTT MENETEN (NINCS ÚJRATANÍTÁS!)
fprintf('\n=== VALIDÁLÁS ISMERETLEN TESZTMENETEN ===\n');
T_test_max = 16;
N_test = T_test_max * 20;
t_test = linspace(0, T_test_max, N_test)';

% Teljesen új, összetett tesztprofil (száraz -> vizes -> jeges út + változó nyomaték)
T_test_fun  = @(t) 550 .* (1 <= t & t <= 3) - 420 .* (4 <= t & t <= 8.0) ...
                 + 480 .* (9.5 <= t & t <= 12.5) - 350 .* (13.5 <= t & t <= 15.5);
mu_test_fun = @(t) 0.85 .* (t < 5.0) + 0.50 .* (t >= 5.0 & t < 11.0) + 0.25 .* (t >= 11.0);

v0_test = 8.0;
[~, y_test] = ode45(@(t, y) evTestDynamics(t, y, T_test_fun, mu_test_fun, p), t_test, [v0_test/p.r; v0_test]);

w_test_tiszta = max(y_test(:, 1), 0); % csak elorehaladasra
v_test_tiszta = max(y_test(:, 2), 0.1);
T_test_vec = T_test_fun(t_test);
mu_test_vec = mu_test_fun(t_test);

vk_test = p.r * w_test_tiszta;
lam_test = max(min((vk_test - v_test_tiszta) ./ max(max(vk_test, v_test_tiszta), 0.5), 1.0), -1.0);
Fx_test_valos = p.Fz .* mu_test_vec .* (p.c1 * (1 - exp(-p.c2 * abs(lam_test))) - p.c3 * abs(lam_test)) .* sign(lam_test);
F_res_test = p.c_aero * v_test_tiszta.^2 + p.f_roll * p.Fz * tanh(10 * v_test_tiszta);
ax_test_tiszta = (Fx_test_valos - F_res_test) / p.m;

% Szenzorzaj hozzáadása a tesztmenethez (beleértve a gyorsulásmérőt is)
rng(999);
w_test_zajos  = w_test_tiszta + 0.10 * randn(size(w_test_tiszta));
v_test_zajos  = v_test_tiszta + 0.05 * randn(size(v_test_tiszta));
ax_test_zajos = ax_test_tiszta + 0.10 * randn(size(ax_test_tiszta));

% Szűrés ugyanazzal az ablakkal, mint a tanítóhalmaznál
w_test_sima = smoothdata(w_test_zajos, 'gaussian', 9);
v_test_sima = smoothdata(v_test_zajos, 'gaussian', 9);
ax_test_sima = smoothdata(ax_test_zajos, 'gaussian', 9);
vk_test_sima = p.r * w_test_sima;
lam_test_sima = max(min((vk_test_sima - v_test_sima) ./ max(max(vk_test_sima, v_test_sima), 0.5), 1.0), -1.0);

% Bemenet összeállítása a TANÍTÁSKOR MENTETT skálázással (5 bemenet)
X_test_dl = dlarray([T_test_vec / scales.T, ...
                     v_test_zajos / scales.v, ...
                     w_test_zajos / scales.omega, ...
                     lam_test_sima / scales.lambda, ...
                     ax_test_sima / scales.ax]', 'CB');

% EGYETLEN PREDIKCIÓ (mérés az inferencia idejére)
pred_timer = tic;
pred_test  = extractdata(predict(net, X_test_dl));
pred_time  = toc(pred_timer);

Fx_test_pred = pred_test(1, :)' * scales.Fx;
mu_test_raw  = 0.1 + 1.0 * (1 ./ (1 + exp(-pred_test(2, :)')));

% Sample & Hold + enyhe szűrés
mu_test_tartott = mu_test_raw;
utolso_mu = 0.85;
alpha = 0.3;
for k = 1:length(mu_test_tartott)
    if abs(T_test_vec(k)) > 60 && abs(lam_test_sima(k)) > 0.015
        utolso_mu = (1 - alpha) * utolso_mu + alpha * mu_test_raw(k);
    end
    mu_test_tartott(k) = utolso_mu;
end

rel_hiba_Fx = mean(abs(Fx_test_pred - Fx_test_valos)) / max(abs(Fx_test_valos)) * 100;
fprintf('Inferencia ideje (teljes 16 mp-es menetre): %.4f másodperc!\n', pred_time);
fprintf('Tesztmenet átlagos relatív Fx hibája (Sosem látott menet!): %.2f%%\n', rel_hiba_Fx);

%% 5. TESZTEREDMÉNYEK ÁBRÁZOLÁSA
figure('Name', 'Általánosító PINN tesztelése ismeretlen meneten');

subplot(2, 1, 1);
plot(t_test, Fx_test_valos, 'b-', 'LineWidth', 2); hold on;
plot(t_test, Fx_test_pred, 'r--', 'LineWidth', 2);
title(sprintf('Ismeretlen tesztmenet: Vonóerő F_x becslése (Hiba: %.2f%%)', rel_hiba_Fx));
ylabel('F_x [N]');
legend('Valós F_x', 'PINN predikció (tanítás nélkül)', 'Location', 'best');
grid on;

subplot(2, 1, 2);
plot(t_test, mu_test_vec, 'b-', 'LineWidth', 2); hold on;
plot(t_test, mu_test_tartott, 'r--', 'LineWidth', 2);
title('Ismeretlen tesztmenet: 3-lépcsős úttapadás (\mu) felismerése');
xlabel('Idő [s]'); ylabel('\mu [-]');
legend('Valós \mu(t) (0.85 -> 0.50 -> 0.25)', 'PINN becsült \mu(t)', 'Location', 'best');
ylim([0, 1.1]); grid on;

% 2. Ábra: Veszteségfüggvény alakulása
figure('Name', 'Veszteségfüggvény konvergenciája');
semilogy(1:total_iterations, loss_history, 'Color', [0.7 0.7 0.7], 'LineWidth', 0.8); hold on;
semilogy(1:total_iterations, movmean(loss_history, num_iterations), 'k-', 'LineWidth', 1.8);
title('2. Veszteségfüggvény alakulása');
xlabel('Tanítási lépés');
ylabel('Loss');
legend('Mini-batch loss', 'Epoch mozgóátlag', 'Location', 'best');
grid on;

%% VESZTESÉGFÜGGVÉNY
function [loss, grad] = evalMultiLoss(net_in, X_b, v_b, ax_b, p)
    out     = forward(net_in, X_b);
    Fx_pred = out(1, :) * p.scales.Fx;
    mu_hat  = 0.1 + 1.0 * sigmoid(out(2, :));

    % 1. Newton II.
    F_res = p.c_aero .* v_b .* abs(v_b) + p.f_roll .* p.Fz .* tanh(10 .* v_b);
    res_motion  = (Fx_pred - F_res - p.m .* ax_b) / p.scales.Fx;
    loss_motion = mean(res_motion.^2, 'all');

    % 2. Burckhardt egyenlet
    aktiv_maszk = abs(p.T_dl) > 60;
    Fx_burck    = p.Fz .* mu_hat .* (p.c1 .* (1 - exp(-p.c2 .* abs(p.lambda_dl))) - p.c3 .* abs(p.lambda_dl)) .* tanh(100 .* p.lambda_dl);
    res_slip    = (Fx_pred - Fx_burck) / p.scales.Fx;
    loss_slip   = mean((res_slip .* aktiv_maszk).^2, 'all');

    % 3. Kerék forgásegyenlet
    res_wheel  = (p.T_dl - p.r .* Fx_pred - p.Jw .* p.dw_dt) / p.scales.T;
    loss_wheel = mean(res_wheel.^2, 'all');

    % Összesített fizikai veszteség (időbeli simasági büntetés nélkül)
    loss = loss_motion + 0.8 * loss_slip + 0.5 * loss_wheel;
    grad = dlgradient(loss, net_in.Learnables);
end

%% TESZTMENET DIFFERENCIÁLEGYENLETE
function dydt = evTestDynamics(t, y, T_motor_fun, mu_fun, p)
    omega = max(y(1), 0);
    v     = max(y(2), 0.1);
    T_m   = T_motor_fun(t);
    mu    = mu_fun(t);
    
    v_wheel = p.r * omega;
    lambda  = max(min((v_wheel - v) / max([abs(v_wheel), abs(v), 0.5]), 1.0), -1.0);
    
    Fx    = p.Fz * mu * (p.c1 * (1 - exp(-p.c2 * abs(lambda))) - p.c3 * abs(lambda)) * sign(lambda);
    F_res = p.c_aero * v^2 + p.f_roll * p.Fz * tanh(10 * v);
    
    dydt = [(T_m - p.r * Fx) / p.Jw; (Fx - F_res) / p.m];
end