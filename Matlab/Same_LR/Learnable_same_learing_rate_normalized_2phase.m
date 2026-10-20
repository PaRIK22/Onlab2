clear; clc; close all;

%% 1. ADATGENERÁLÁS (25 001 pont, nincs külön kollokáció)
dt = 0.001;
t_meres = (0:dt:25)'; % Pontosan 25 001 db pont

ode_func = @(t, x) [x(2); (1.5 - 0.05*t) * (1 - x(1)^2) * x(2) - x(1)];
[~, x_adat] = ode45(ode_func, t_meres, [0.1; 0]); 
x_tiszta = x_adat(:, 1);

% Zaj
zaj_szint = 0.001; 
x_zajos = x_tiszta + zaj_szint * randn(size(x_tiszta));

% dlarray formátum
T_dl = dlarray(t_meres', 'CB'); 
X_cel_dl = dlarray(x_zajos', 'CB');

%% 2. ARCHITEKTÚRA ÉS KÖZÖS NORMALIZÁLT PARAMÉTERVEKTOR
neuron_szam = 32; 
layers = [
    featureInputLayer(1, 'Normalization', 'none') 
    fullyConnectedLayer(neuron_szam)                    
    tanhLayer                                     
    fullyConnectedLayer(neuron_szam)                    
    tanhLayer                                     
    fullyConnectedLayer(1)                        
];
net = dlnetwork(layers);

% Skálafaktorok
scale_a = 1.0;
scale_b = 0.05;

% Kezdeti becslés: mindkettő 0.0-ról indul
% params_phys = [a_tilde; b_tilde]
params_phys = dlarray([1.0; 1.0]);

%% 3. OPTIMALIZÁLÓ: EGYETLEN KÖZÖS LEARNING RATE
numEpochs = 20000;
global_learnRate = 0.001; % EGYETLEN közös tanulási ráta mindennek

% Adam belső memóriái
trailingAvg_net = [];   
sqTrailingAvg_net = []; 

trailingAvg_phys = [];
sqTrailingAvg_phys = [];

%% 4. TANÍTÁSI CIKLUS (NINCS WARMUP, EGYBEN TANULNAK)
loss_history = zeros(numEpochs, 1);
a_history = zeros(numEpochs, 1);
b_history = zeros(numEpochs, 1);

fprintf('Tanítás indítása: 1 közös learning rate, normalizált paraméterek (25001 pont)...\n');

warmup_epochs = 2000; % Eleinte csak pontok, 0 fizikai súly -> 2k elég

for epoch = 1:numEpochs
    if epoch <= warmup_epochs
        lambda_phys = 0.0;
    else
        lambda_phys = 1.0;
    end
    % Gradiens számítás
    [loss, grad_net, grad_phys] = dlfeval(@pinnLossNormalized, net, params_phys, T_dl, X_cel_dl, lambda_phys); 
    
    % Hálózat frissítése a közös rátával
    [net, trailingAvg_net, sqTrailingAvg_net] = adamupdate(...
        net, grad_net, trailingAvg_net, sqTrailingAvg_net, epoch, global_learnRate);
    
    if epoch > warmup_epochs
        eff_epoch = epoch - warmup_epochs; % Adam torzításkorrekció lekezelése
        [params_phys, trailingAvg_phys, sqTrailingAvg_phys] = adamupdate(...
            params_phys, grad_phys, trailingAvg_phys, sqTrailingAvg_phys, eff_epoch, global_learnRate);
    end

    % Visszaskálázott valós fizikai paraméterek kinyerése
    akt_p = extractdata(params_phys);
    a_real_akt = scale_a * akt_p(1);
    b_real_akt = scale_b * akt_p(2);
    
    % Mentés a plotokhoz
    loss_history(epoch) = extractdata(loss);
    a_history(epoch) = a_real_akt;
    b_history(epoch) = b_real_akt;
   
    if mod(epoch, 500) == 0
        fprintf('Epoch %5d/%d | Hiba: %.5f | Becsült a: %.4f (Valós: 1.5) | Becsült b: %.4f (Valós: 0.05)\n', ...
            epoch, numEpochs, extractdata(loss), a_real_akt, b_real_akt);
    end
end

%% 5. ÁBRÁZOLÁS
x_nn_predikcio = extractdata(predict(net, T_dl)); 
x_nn_plot = x_nn_predikcio'; 

figure('Name', 'PINN Inverz Eredmények (Normalizált LR)', 'Position', [100, 100, 900, 500]);
plot(t_meres, x_zajos, 'k', 'LineWidth', 0.5); hold on;
plot(t_meres, x_tiszta, 'b', 'LineWidth', 2);
plot(t_meres, x_nn_plot, 'r--', 'LineWidth', 2);
title(sprintf('Normalizált egybesített LR | Becsült: a = %.3f, b = %.4f | Valós: a = 1.50, b = 0.05', ...
    a_history(end), b_history(end)));
xlabel('Time [s]'); ylabel('Position [x]');
legend('Noisy data', 'Ideal data', 'PINN prediction');
grid on;

figure('Name', 'Inverz Paraméter Konvergencia', 'Position', [150, 150, 950, 450]);
subplot(1, 2, 1);
semilogy(1:numEpochs, loss_history, 'k-', 'LineWidth', 1.5);
title('Veszteség alakulása (Loss)');
xlabel('Epoch'); ylabel('Loss (log skála)');
grid on;

subplot(1, 2, 2);
plot(1:numEpochs, a_history, 'b-', 'LineWidth', 2); hold on;
yline(1.5, 'b--', 'Valós a = 1.5', 'LineWidth', 1.5);
plot(1:numEpochs, b_history, 'r-', 'LineWidth', 2);
yline(0.05, 'r--', 'Valós b = 0.05', 'LineWidth', 1.5);
title('Fizikai paraméterek alakulása');
xlabel('Epoch'); ylabel('Paraméter érték');
legend('Becsült a(t)', 'Valós a', 'Becsült b(t)', 'Valós b', 'Location', 'best');
grid on;

%% 6. EGYESÍTETT, NORMALIZÁLT VESZTESÉGFÜGGVÉNY
function [loss, grad_net, grad_phys] = pinnLossNormalized(net, params_phys, t_dl, x_cel_dl, lambda_phys)
    % 1. Adathiba
    x_pred = forward(net, t_dl);
    loss_data = mse(x_pred, x_cel_dl);
    
    % 2. Deriváltak számítása az idő szerint
    v_pred = dlgradient(sum(x_pred, 'all'), t_dl, 'EnableHigherDerivatives', true);
    a_pred = dlgradient(sum(v_pred, 'all'), t_dl, 'EnableHigherDerivatives', true);
    
    % 3. Visszaskálázás a fizikai világba
    % params_phys(1) = a_tilde, params_phys(2) = b_tilde
    a_real = 1.0  * params_phys(1);
    b_real = 0.01 * params_phys(2);
    
    mu_eff = a_real - b_real .* t_dl;
    
    % 4. Fizikai reziduál
    a_fizika = a_pred - mu_eff .* (1 - x_pred.^2) .* v_pred + x_pred;
    loss_physics = mean(a_fizika.^2, 'all');
    
    % Kezdeti sebesség kényszer: v(0) = 0
    loss_ic_v = v_pred(1)^2;
    
    % Teljes hiba
    loss = loss_data + lambda_phys * loss_physics + 0.1 * loss_ic_v;
    
    % Gradiens képzés közvetlenül a normalizált params_phys szerint
    [grad_net, grad_phys] = dlgradient(loss, net.Learnables, params_phys); 
end