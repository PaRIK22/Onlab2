clear; clc; close all;

%% 1. TANÍTÓ ADATBÁZIS BETÖLTÉSE
load('ev_train_dataset_1000.mat');
fprintf('Adatbázis betöltve: %d menet (%d tanítópont)\n', N_menetek, length(T_all));

Fx_meres_all = Fx_valos_all + 15.0 * randn(size(Fx_valos_all));

%Sparse Fx meresek
meres_arany = 0.01; 
meres_maszk_all = double(rand(size(Fx_valos_all)) < meres_arany);

%nem kell
fprintf('Aktív Fx mérési pontok száma: %d / %d (%.2f%%)\n', ...
    sum(meres_maszk_all), length(meres_maszk_all), mean(meres_maszk_all)*100);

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
Fx_meres_dl = dlarray(Fx_meres_all', 'CB');
meres_maszk_dl = dlarray(meres_maszk_all', 'CB');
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

%Legellenallas nem ismert
c_aero_est = dlarray(0.0);

%% 3. MINI-BATCH ADAM TANÍTÁS
num_epochs = 100;       % Megnövelt epochszám a pontosabb konvergenciához
miniBatchSize  = 1024;      % Egyszerre 1024 pontból számol gradienst
N_osszes = size(X_train_dl, 2);
num_iterations = floor(N_osszes / miniBatchSize);
learnRate  = 0.002;
learnRate_c  = 0.005;
total_iterations = num_epochs * num_iterations;

trailingAvg = [];
sqTrailingAvg = [];
trailingAvg_c   = [];
sqTrailingAvg_c = [];
loss_history  = zeros(total_iterations, 1);
c_aero_history  = zeros(total_iterations, 1);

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
        p_b.Fx_meres_dl = Fx_meres_dl(:, idx_batch);
        p_b.meres_maszk_dl = meres_maszk_dl(:, idx_batch);
        
        global_iter = (epoch - 1) * num_iterations + iter;

        [loss, grad_net, grad_c] = dlfeval(@evalMultiLoss, net, c_aero_est, X_b, v_b, ax_b, p_b);
        
        [net, trailingAvg, sqTrailingAvg] = adamupdate(net, grad_net, trailingAvg, sqTrailingAvg, global_iter, learnRate);
        [c_aero_est, trailingAvg_c, sqTrailingAvg_c] = adamupdate(c_aero_est, grad_c, trailingAvg_c, sqTrailingAvg_c, global_iter, learnRate_c);
        
        current_loss = extractdata(loss);
        loss_history(global_iter) = current_loss;
        c_aero_history(global_iter) = extractdata(c_aero_est);
        epoch_loss = epoch_loss + extractdata(loss);
    end
    
    avg_epoch_loss = epoch_loss / num_iterations;
    
    % Tanulási ráta fokozatos csökkentése a finomhangoláshoz
    if epoch == round(num_epochs/2) || epoch == round((num_epochs/4) * 3)
        learnRate   = learnRate * 0.5;
        learnRate_c = learnRate_c * 0.5;
    end
    
    if mod(epoch, 25) == 0 || epoch == 1
        fprintf('Epoch %3d/%d | Átlagos Loss: %.6f | LR: %.5f | Becsült c_aero: %.4f\n', ...
            epoch, num_epochs, avg_epoch_loss, learnRate, extractdata(c_aero_est));
    end
end

fprintf('Tanítás kész! Teljes idő: %.2f mp | Végső becsült c_aero: %.4f (Hiba: %.2f%%)\n', ...
    toc(train_timer), extractdata(c_aero_est), abs(extractdata(c_aero_est) - p.c_aero)/p.c_aero * 100);

%% 4. TESZTELÉS
fprintf('\n=== VALIDÁLÁS ISMERETLEN TESZTMENETEKEN ===\n');
test_data = load('ev_test_dataset.mat');

% Bemenet összeállítása a TANÍTÁSKOR MENTETT (scales) skálázással!
X_test_all_dl = dlarray([test_data.T_all / scales.T, ...
                         test_data.v_zajos_all / scales.v, ...
                         test_data.w_zajos_all / scales.omega, ...
                         test_data.lambda_s_all / scales.lambda, ...
                         test_data.ax_s_all / scales.ax]', 'CB');

% EGYETLEN PREDIKCIÓ A TELJES TESZTHALMAZRA (inferencia idejének mérése)
pred_timer = tic;
pred_all   = extractdata(predict(net, X_test_all_dl));
pred_time  = toc(pred_timer);

Fx_pred_all = pred_all(1, :)' * scales.Fx;
mu_raw_all  = 0.1 + 1.0 * (1 ./ (1 + exp(-pred_all(2, :)')));

% Átlagos relatív Fx hiba a teljes tesztadatbázisra
rel_hiba_osszes = mean(abs(Fx_pred_all - test_data.Fx_valos_all)) / max(abs(test_data.Fx_valos_all)) * 100;
fprintf('Inferencia ideje (%d tesztmenetre): %.4f másodperc!\n', test_data.N_menetek, pred_time);
fprintf('Teljes tesztadatbázis átlagos relatív Fx hibája: %.2f%%\n', rel_hiba_osszes);

% Egy kiválasztott menet kiemelése az ábrázoláshoz
menet_id      = 1;
idx_menet     = (menet_id - 1) * test_data.N_pont + 1 : menet_id * test_data.N_pont;

t_test        = test_data.t_vec;
T_test_vec    = test_data.T_all(idx_menet);
lam_test_sima = test_data.lambda_s_all(idx_menet);
Fx_test_valos = test_data.Fx_valos_all(idx_menet);
mu_test_vec   = test_data.mu_valos_all(idx_menet);
Fx_test_pred  = Fx_pred_all(idx_menet);
mu_test_raw   = mu_raw_all(idx_menet);

% Sample & Hold + enyhe szűrés
mu_test_tartott = mu_test_raw;
utolso_mu = 0.85;
alpha = 0.3;
for k = 1:length(mu_test_tartott)
    if abs(T_test_vec(k)) > 60 && abs(lam_test_sima(k)) > 0.015
        %EMA szűrő
        utolso_mu = (1 - alpha) * utolso_mu + alpha * mu_test_raw(k);
    end
    mu_test_tartott(k) = utolso_mu;
end

rel_hiba_Fx = mean(abs(Fx_test_pred - Fx_test_valos)) / max(abs(Fx_test_valos)) * 100;
fprintf('Tesztmenet átlagos relatív Fx hibája: %.2f%%\n', rel_hiba_Fx);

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
semilogy(1:total_iterations, movmean(loss_history, num_iterations), 'k-', 'LineWidth', 1.8);
title('2. Veszteségfüggvény alakulása');
xlabel('Tanítási lépés');
ylabel('Loss');
legend('Epoch mozgóátlag', 'Location', 'best');
grid on;

%3. Ábra: légellenállási együttható
figure('Name', 'Légellenállási együttható')
plot(1:total_iterations, c_aero_history, 'r-', 'LineWidth', 1.8); hold on;
yline(p.c_aero, 'b--', 'LineWidth', 2);
title(sprintf('2. Ismeretlen légellenállási együttható (c_{aero}) megtanulása (Végső: %.4f)', extractdata(c_aero_est)));
xlabel('Tanítási lépés'); ylabel('c_{aero} [N\cdots^2/m^2]');
legend('PINN által becsült c_{aero}', sprintf('Valódi c_{aero} = %.2f', p.c_aero), 'Location', 'best');
ylim([-0.05, 0.5]); grid on;


%% VESZTESÉGFÜGGVÉNY
function [loss, grad_net, grad_c] = evalMultiLoss(net_in, c_aero_est, X_b, v_b, ax_b, p)
    out     = forward(net_in, X_b);
    Fx_pred = out(1, :) * p.scales.Fx;
    mu_hat  = 0.1 + 1.0 * sigmoid(out(2, :));

    % 1. Newton II.
    F_res  = c_aero_est .* v_b .* abs(v_b) + p.f_roll .* p.Fz .* tanh(10 .* v_b);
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

    %4. Data loss
    res_data = ((Fx_pred - p.Fx_meres_dl) / p.scales.Fx) .* p.meres_maszk_dl;
    aktiv_db = sum(p.meres_maszk_dl, 'all') + 1e-8;
    loss_data = sum(res_data.^2, 'all') / aktiv_db;

    % Összesített fizikai veszteség (időbeli simasági büntetés nélkül)
    loss = loss_motion + 0.8 * loss_slip + 0.5 * loss_wheel + loss_data;
    [grad_net, grad_c] = dlgradient(loss, net_in.Learnables, c_aero_est);
end
