clear; clc; close all;

%% 1. TANÍTÓ ADATBÁZIS BETÖLTÉSE ÉS RITKA MÉRÉSEK SZIMULÁLÁSA
load('ev_train_dataset_1000.mat');
fprintf('Adatbázis betöltve: %d menet (%d tanítópont)\n', N_menetek, length(T_all));

Fx_meres_all = Fx_valos_all + 15.0 * randn(size(Fx_valos_all)); % +-15 N mérési zaj

% Ritka mérési maszk 
meres_arany     = 0.05; 
meres_maszk_all = double(rand(size(Fx_valos_all)) < meres_arany);

fprintf('Aktív Fx mérési pontok száma: %d / %d (%.2f%%)\n', ...
    sum(meres_maszk_all), length(meres_maszk_all), mean(meres_maszk_all)*100);

% Hálózat bemenete (5 jellemző): [T_norm, v_norm, omega_norm, lambda_sima_norm, ax_sima_norm]
X_train_dl = dlarray([T_all / scales.T, ...
                      v_zajos_all / scales.v, ...
                      w_zajos_all / scales.omega, ...
                      lambda_s_all / scales.lambda, ...
                      ax_s_all / scales.ax]', 'CB');

% Fizikai és adatalapú veszteségfüggvényhez szükséges vektorok dlarray-ben
ax_dl          = dlarray(ax_zajos_all', 'CB');
dw_dt_dl       = dlarray(dw_dt_all', 'CB');
T_dl           = dlarray(T_all', 'CB');
lambda_dl      = dlarray(lambda_s_all', 'CB');
Fx_meres_dl    = dlarray(Fx_meres_all', 'CB');
meres_maszk_dl = dlarray(meres_maszk_all', 'CB');
p.scales       = scales;

%% 2. Háló
% 5 bemenet -> 3 rejtett réteg (32-32-32 neuron) -> 3 kimenet [Fx_norm, mu_raw, F_disc_norm]
neuron_szam = 32;
layers = [
    featureInputLayer(5, 'Normalization', 'none')
    fullyConnectedLayer(neuron_szam)
    tanhLayer
    fullyConnectedLayer(neuron_szam)
    tanhLayer
    fullyConnectedLayer(neuron_szam)
    tanhLayer
    fullyConnectedLayer(3) % 3. kimenet: az ismeretlen menetellenállási erő (F_disc)
];
net = dlnetwork(layers);

%% 3. MINI-BATCH ADAM TANÍTÁS
num_epochs       = 100;
miniBatchSize    = 1024;
N_osszes         = size(X_train_dl, 2);
num_iterations   = floor(N_osszes / miniBatchSize);
total_iterations = num_epochs * num_iterations;
learnRate        = 0.002;

trailingAvg   = [];
sqTrailingAvg = [];
loss_history  = zeros(total_iterations, 1);

fprintf('\n=== STRUKTURÁLIS DISZKREPANCIA PINN TANÍTÁSA ===\n');
train_timer = tic;

for epoch = 1:num_epochs
    perm_idx   = randperm(N_osszes);
    epoch_loss = 0;
    
    for iter = 1:num_iterations
        idx_batch = perm_idx((iter - 1) * miniBatchSize + 1 : iter * miniBatchSize);
        
        X_b  = X_train_dl(:, idx_batch);
        ax_b = ax_dl(:, idx_batch);
        
        p_b                = p;
        p_b.dw_dt          = dw_dt_dl(:, idx_batch);
        p_b.T_dl           = T_dl(:, idx_batch);
        p_b.lambda_dl      = lambda_dl(:, idx_batch);
        p_b.Fx_meres_dl    = Fx_meres_dl(:, idx_batch);
        p_b.meres_maszk_dl = meres_maszk_dl(:, idx_batch);
        
        global_iter = (epoch - 1) * num_iterations + iter;

        [loss, grad_net] = dlfeval(@evalPinn, net, X_b, ax_b, p_b);
        [net, trailingAvg, sqTrailingAvg] = adamupdate(net, grad_net, trailingAvg, sqTrailingAvg, global_iter, learnRate);
        
        current_loss = extractdata(loss);
        loss_history(global_iter) = current_loss;
        epoch_loss = epoch_loss + current_loss;
    end
    
    avg_epoch_loss = epoch_loss / num_iterations;
    
    if epoch == round(num_epochs/2) || epoch == round((num_epochs/4) * 3)
        learnRate = learnRate * 0.5;
    end
    
    if mod(epoch, 25) == 0 || epoch == 1
        fprintf('Epoch %3d/%d | Átlagos Loss: %.6f | LR: %.5f\n', ...
            epoch, num_epochs, avg_epoch_loss, learnRate);
    end
end

fprintf('Tanítás kész! Teljes idő: %.2f mp\n', toc(train_timer));

%% 4. TESZTELÉS ÉS A MEGTANULT ELLENÁLLÁS-KARAKTERISZTIKA KIÉRTÉKELÉSE
fprintf('\n=== VALIDÁLÁS ISMERETLEN TESZTMENETEKEN ===\n');
test_data = load('ev_test_dataset.mat');

X_test_all_dl = dlarray([test_data.T_all / scales.T, ...
                         test_data.v_zajos_all / scales.v, ...
                         test_data.w_zajos_all / scales.omega, ...
                         test_data.lambda_s_all / scales.lambda, ...
                         test_data.ax_s_all / scales.ax]', 'CB');

pred_timer = tic;
pred_all   = extractdata(predict(net, X_test_all_dl));
pred_time  = toc(pred_timer);

Fx_pred_all     = pred_all(1, :)' * scales.Fx;
mu_raw_all      = 0.1 + 1.0 * (1 ./ (1 + exp(-pred_all(2, :)')));
F_disc_pred_all = pred_all(3, :)' * scales.Fx; % A hálózat által tanult ismeretlen ellenállás!

% Valódi (rejtett) menetellenállási erő a tesztadatokon (csak az összehasonlításhoz!)
F_res_valos_all = p.c_aero .* test_data.v_zajos_all .* abs(test_data.v_zajos_all) ...
                + p.f_roll .* p.Fz .* tanh(10 .* test_data.v_zajos_all);

rel_hiba_osszes = mean(abs(Fx_pred_all - test_data.Fx_valos_all)) / max(abs(test_data.Fx_valos_all)) * 100;
mae_Fdisc       = mean(abs(F_disc_pred_all - F_res_valos_all));

fprintf('Inferencia ideje (%d tesztmenetre): %.4f másodperc!\n', test_data.N_menetek, pred_time);
fprintf('Teljes tesztadatbázis átlagos relatív Fx hibája: %.2f%%\n', rel_hiba_osszes);
fprintf('Ismeretlen menetellenállás (F_disc) átlagos hibája: %.2f N\n', mae_Fdisc);

% 1. tesztmenet kiemelése
menet_id      = 1;
idx_menet     = (menet_id - 1) * test_data.N_pont + 1 : menet_id * test_data.N_pont;

t_test        = test_data.t_vec;
T_test_vec    = test_data.T_all(idx_menet);
lam_test_sima = test_data.lambda_s_all(idx_menet);
Fx_test_valos = test_data.Fx_valos_all(idx_menet);
mu_test_vec   = test_data.mu_valos_all(idx_menet);
Fx_test_pred  = Fx_pred_all(idx_menet);
mu_test_raw   = mu_raw_all(idx_menet);

% Sample & Hold + EMA szűrő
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

%% 5. TESZTEREDMÉNYEK ÁBRÁZOLÁSA
figure('Name', 'Grey-Box PINN tesztelése ismeretlen meneten');

subplot(2, 1, 1);
plot(t_test, Fx_test_valos, 'b-', 'LineWidth', 2); hold on;
plot(t_test, Fx_test_pred, 'r--', 'LineWidth', 2);
title(sprintf('Ismeretlen tesztmenet: Vonóerő F_x becslése (Hiba: %.2f%%)', rel_hiba_Fx));
ylabel('F_x [N]');
legend('Valós F_x', 'PINN predikció', 'Location', 'best');
grid on;

subplot(2, 1, 2);
plot(t_test, mu_test_vec, 'b-', 'LineWidth', 2); hold on;
plot(t_test, mu_test_tartott, 'r--', 'LineWidth', 2);
title('Ismeretlen tesztmenet: Úttapadás (\mu) felismerése ismeretlen ellenállás mellett');
xlabel('Idő [s]'); ylabel('\mu [-]');
legend('Valós \mu(t)', 'PINN becsült \mu(t)', 'Location', 'best');
ylim([0, 1.1]); grid on;

% 2. Ábra: A képlet nélkül megtanult menetellenállási görbe F_disc(v)
figure('Name', 'Felfedezett ismeretlen menetellenállási karakterisztika');
v_sort_grid = linspace(0, max(test_data.v_zajos_all), 200)';
F_res_analitikus = p.c_aero .* v_sort_grid.^2 + p.f_roll .* p.Fz .* tanh(10 .* v_sort_grid);

scatter(test_data.v_zajos_all(1:10:end), F_disc_pred_all(1:10:end), 12, 'r', 'filled', 'MarkerFaceAlpha', 0.35); hold on;
plot(v_sort_grid, F_res_analitikus, 'b-', 'LineWidth', 2.5);
title(sprintf('Képlet nélkül megtanult menetellenállás F_{disc}(v) (MAE: %.1f N)', mae_Fdisc));
xlabel('Járműsebesség v [m/s]');
ylabel('Ellenállási erő F_{res} [N]');
legend('PINN által felfedezett F_{disc}(v)', 'Valós (rejtett) F_{aero}(v) + F_{roll}(v)', 'Location', 'northwest');
grid on;

% 3. Ábra: Veszteségfüggvény
figure('Name', 'Veszteségfüggvény konvergenciája');
semilogy(1:total_iterations, movmean(loss_history, num_iterations), 'k-', 'LineWidth', 1.8);
title('Veszteségfüggvény alakulása');
xlabel('Tanítási lépés'); ylabel('Loss');
grid on;

%% Pinn eval
function [loss, grad_net] = evalPinn(net_in, X_b, ax_b, p)
    out         = forward(net_in, X_b);
    Fx_pred     = out(1, :) * p.scales.Fx;
    mu_hat      = 0.1 + 1.0 * sigmoid(out(2, :));
    F_disc_pred = out(3, :) * p.scales.Fx; % Az ismeretlen ellenállási erő

    % 1. Hiányos Newton II.
    res_motion  = (Fx_pred - F_disc_pred - p.m .* ax_b) / p.scales.Fx;
    loss_motion = mean(res_motion.^2, 'all');

    % 2. Burckhardt egyenlet 
    aktiv_maszk = abs(p.T_dl) > 60;
    Fx_burck    = p.Fz .* mu_hat .* (p.c1 .* (1 - exp(-p.c2 .* abs(p.lambda_dl))) - p.c3 .* abs(p.lambda_dl)) .* tanh(100 .* p.lambda_dl);
    res_slip    = (Fx_pred - Fx_burck) / p.scales.Fx;
    loss_slip   = mean((res_slip .* aktiv_maszk).^2, 'all');

    % 3. Kerék forgásegyenlet
    res_wheel  = (p.T_dl - p.r .* Fx_pred - p.Jw .* p.dw_dt) / p.scales.T;
    loss_wheel = mean(res_wheel.^2, 'all');

    % 4. Ritka adatalapú veszteség 
    res_data  = ((Fx_pred - p.Fx_meres_dl) / p.scales.Fx) .* p.meres_maszk_dl;
    aktiv_db  = sum(p.meres_maszk_dl, 'all') + 1e-8;
    loss_data = sum(res_data.^2, 'all') / aktiv_db;

    % Összesített veszteség
    loss     = loss_motion + 0.8 * loss_slip + 0.5 * loss_wheel + loss_data;
    grad_net = dlgradient(loss, net_in.Learnables);
end