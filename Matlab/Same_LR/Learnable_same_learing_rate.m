clear; clc; close all;

%% 1. ADATGENERÁLÁS (25 001 pont, nincs külön kollokáció)
dt = 0.01;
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

%% 2. ARCHITEKTÚRA ÉS KÖZÖS PARAMÉTERVEKTOR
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

% Tanulandó paraméterek egyetlen vektorban: [a; b]
% Kezdeti becslés: a_0 = 0.0, b_0 = 0.0 (ahogy az eredetidben volt)
params_phys = dlarray([0.0; 0.0]);

%% 3. OPTIMALIZÁLÓ: EGYETLEN KÖZÖS LEARNING RATE
numEpochs = 25000;
global_learnRate = 0.002; % EGYETLEN ráta mindennek!

% Adam memóriák a hálózathoz
trailingAvg_net = [];   
sqTrailingAvg_net = []; 

% Adam memóriák a fizikai paramétervektorhoz
trailingAvg_phys = [];
sqTrailingAvg_phys = [];

%% 4. TANÍTÁSI CIKLUS (NINCS WARMUP, EGYÜTT TANULNAK)
loss_history = zeros(numEpochs, 1);
a_history = zeros(numEpochs, 1);
b_history = zeros(numEpochs, 1);

fprintf('Tanítás indítása: 1 közös learning rate, nincs warmup (25001 ponton)...\n');

for epoch = 1:numEpochs
    % Gradiens számítás (a fizika rögtön 1.0 súllyal aktív)
    [loss, grad_net, grad_phys] = dlfeval(@pinnLossUnified, net, params_phys, T_dl, X_cel_dl); 
    
    % Hálózat frissítése a közös rátával
    [net, trailingAvg_net, sqTrailingAvg_net] = adamupdate(...
        net, grad_net, trailingAvg_net, sqTrailingAvg_net, epoch, global_learnRate);
    
    % Fizikai paraméterek frissítése UGYANAZZAL a közös rátával és epochtal
    [params_phys, trailingAvg_phys, sqTrailingAvg_phys] = adamupdate(...
        params_phys, grad_phys, trailingAvg_phys, sqTrailingAvg_phys, epoch, global_learnRate);
    
    % Mentés és naplózás
    akt_p = extractdata(params_phys);
    loss_history(epoch) = extractdata(loss);
    a_history(epoch) = akt_p(1);
    b_history(epoch) = akt_p(2);
   
    if mod(epoch, 500) == 0
        fprintf('Epoch %5d/%d | Hiba: %.5f | Becsült a: %.4f (Valós: 1.5) | Becsült b: %.4f (Valós: 0.05)\n', ...
            epoch, numEpochs, extractdata(loss), akt_p(1), akt_p(2));
    end
end

%% 5. ÁBRÁZOLÁS
x_nn_predikcio = extractdata(predict(net, T_dl)); 
x_nn_plot = x_nn_predikcio'; 

figure('Name', 'PINN Inverz Eredmények (Egyesített LR)', 'Position', [100, 100, 900, 500]);
plot(t_meres, x_zajos, 'k', 'LineWidth', 0.5); hold on;
plot(t_meres, x_tiszta, 'b', 'LineWidth', 2);
plot(t_meres, x_nn_plot, 'r--', 'LineWidth', 2);
title(sprintf('Egyesített LR | Becsült: a = %.3f, b = %.4f | Valós: a = 1.50, b = 0.05', ...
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
yline(1.5, 'b--', 'Target a = 1.5', 'LineWidth', 1.5);
plot(1:numEpochs, b_history, 'r-', 'LineWidth', 2);
yline(0.05, 'r--', 'Target b = 0.05', 'LineWidth', 1.5);
title('Parameter Trajectories (a = 1.7014, b = 0.0742)');
xlabel('Epoch'); ylabel('Parameter value');
legend('Estimated a(t)', 'Target a', 'Estimated b(t)', 'Target b', 'Location', 'best');
grid on;

%% 6. EGYESÍTETT VESZTESÉGFÜGGVÉNY
function [loss, grad_net, grad_phys] = pinnLossUnified(net, params_phys, t_dl, x_cel_dl)
    x_pred = forward(net, t_dl);
    loss_data = mse(x_pred, x_cel_dl);
    
    v_pred = dlgradient(sum(x_pred, 'all'), t_dl, 'EnableHigherDerivatives', true);
    a_pred = dlgradient(sum(v_pred, 'all'), t_dl, 'EnableHigherDerivatives', true);
    
    % mu_eff kibontása a közös vektorból: a - b*t
    mu_eff = params_phys(1) - params_phys(2) .* t_dl;
    
    a_fizika = a_pred - mu_eff .* (1 - x_pred.^2) .* v_pred + x_pred;
    loss_physics = mean(a_fizika.^2, 'all');
    
    loss_ic_v = v_pred(1)^2;
    
    % Nincs feltételes lambda: a fizika végig 1.0 súllyal megy
    loss = loss_data + 1.0 * loss_physics + 0.1 * loss_ic_v;
    
    [grad_net, grad_phys] = dlgradient(loss, net.Learnables, params_phys); 
end