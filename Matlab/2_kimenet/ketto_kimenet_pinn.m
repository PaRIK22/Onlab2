clear; clc; close all;

%% 1. KÖZVETLEN ADATGENERÁLÁS ÉS KOLLOKÁCIÓS PONTOK
% A) MÉRÉSI ADATOK GENERÁLÁSA (Közvetlenül 2 000 pont generálása)
N_data = 2000;
t_meres = linspace(0, 25, N_data)';

ode_func = @(t, x) [x(2); 1.5 * (1 - x(1)^2) * x(2) - x(1)];
[~, x_adat] = ode45(ode_func, t_meres, [0.1; 0]); 
x_tiszta = x_adat(:, 1);

% Zaj hozzáadása a mért adatokhoz
zaj_szint = 0.001; 
x_zajos = x_tiszta + zaj_szint * randn(size(x_tiszta));

% B) FÜGGETLEN KOLLOKÁCIÓS PONTOK (Kizárólag a differenciálegyenlethez)
N_coll = 2000; 
t_coll = linspace(0, 25, N_coll)';

% dlarray formátum
T_data_dl = dlarray(t_meres', 'CB'); 
X_data_dl = dlarray(x_zajos', 'CB');
T_coll_dl = dlarray(t_coll', 'CB');

%% 2. ARCHITEKTÚRA ÉS SKÁLÁZÁS (KIMENET: [x(t); mu(t)])
neuron_szam = 32; 
layers = [
    featureInputLayer(1, 'Normalization', 'none') 
    fullyConnectedLayer(neuron_szam)                    
    tanhLayer                                     
    fullyConnectedLayer(neuron_szam)                    
    tanhLayer                                     
    fullyConnectedLayer(2)  % 1. kimenet: x(t), 2. kimenet: mu(t)
];
net = dlnetwork(layers);

%% 3. ELSŐ SZAKASZ: ADAM TANÍTÁS (WARMUP NÉLKÜL)
adam_epochs = 10000;
lbfgs_iterations = 1000;
global_learnRate = 0.001;
lambda_phys = 5; % Nincs warmup, kezdettől fogva él a fizika

trailingAvg_net = [];   
sqTrailingAvg_net = []; 

total_iterations = adam_epochs + lbfgs_iterations;
loss_history = zeros(total_iterations, 1);
mu_mean_history = zeros(total_iterations, 1);
loss_data_history = zeros(total_iterations, 1);
loss_physics_history = zeros(total_iterations, 1);
loss_ic_history = zeros(total_iterations, 1);

fprintf('=== 1. SZAKASZ: ADAM (Összesen %d epoch, warmup nélkül) ===\n', adam_epochs);
total_timer = tic;
adam_timer = tic;

for epoch = 1:adam_epochs
    % Függvényhívás dlfeval-lal (a hálózat maga állítja elő x-et és mu-t is)
    [loss, grad_net, loss_data_val, loss_phys_val, loss_ic_val, mu_mean_val] = ...
        dlfeval(@evalLossAndGradientsCollocation, net, T_data_dl, X_data_dl, T_coll_dl, lambda_phys);
    
    % Hálózat frissítése
    [net, trailingAvg_net, sqTrailingAvg_net] = adamupdate(net, grad_net, trailingAvg_net, sqTrailingAvg_net, epoch, global_learnRate);
    
    loss_history(epoch) = extractdata(loss);
    mu_mean_history(epoch) = extractdata(mu_mean_val);
    loss_data_history(epoch) = extractdata(loss_data_val);
    loss_physics_history(epoch) = extractdata(loss_phys_val);
    loss_ic_history(epoch) = extractdata(loss_ic_val);
   
    if mod(epoch, 1000) == 0
        fprintf('Adam Epoch %5d/%d | Hiba: %.5e | Átlag mu kimenet: %.4f\n', ...
            epoch, adam_epochs, loss_history(epoch), mu_mean_history(epoch));
    end
end

adam_time = toc(adam_timer);
fprintf('Adam futási idő: %.2f másodperc (%.2f perc)\n', adam_time, adam_time / 60);

%% 4. MÁSODIK SZAKASZ: BEÉPÍTETT L-BFGS FINOMHANGOLÁS
fprintf('\n=== 2. SZAKASZ: BEÉPÍTETT L-BFGS FINOMHANGOLÁS ===\n');
lbfgs_timer = tic;
lbfgs_state = [];       
lambda_phys = 5;

% lossFcn a beépített lbfgsupdate-hez
lossFcn = @(network) dlfeval(@evalLossAndGradientsCollocation, ...
    network, T_data_dl, X_data_dl, T_coll_dl, lambda_phys);

for iter = 1:lbfgs_iterations
    % L-BFGS kvázi-Newton frissítés közvetlenül a hálózatra
    [net, lbfgs_state] = lbfgsupdate(net, lossFcn, lbfgs_state);
    
    % Állapot kiértékelése a naplózáshoz
    [loss_lbfgs, ~, loss_data_val, loss_phys_val, loss_ic_val, mu_mean_val] = lossFcn(net);
    
    idx = adam_epochs + iter;
    loss_history(idx) = extractdata(loss_lbfgs);
    mu_mean_history(idx) = extractdata(mu_mean_val);
    loss_data_history(idx) = extractdata(loss_data_val);
    loss_physics_history(idx) = extractdata(loss_phys_val);
    loss_ic_history(idx) = extractdata(loss_ic_val);
    
    if mod(iter, 100) == 0 || iter == lbfgs_iterations
        fprintf('L-BFGS Iter %4d/%d | Hiba: %.5e | Átlag mu kimenet: %.5f\n', ...
            iter, lbfgs_iterations, loss_history(idx), mu_mean_history(idx));
    end
end

lbfgs_time = toc(lbfgs_timer);
total_time = toc(total_timer);
fprintf('L-BFGS futási idő: %.2f másodperc (%.2f perc)\n', lbfgs_time, lbfgs_time / 60);
fprintf('Teljes futási idő: %.2f másodperc (%.2f perc)\n', total_time, total_time / 60);

%% 5. ÁBRÁZOLÁS
% Finom referencia időtengely a szép kirajzoláshoz
t_finom = linspace(0, 25, 2500)';
[~, x_finom_tiszta] = ode45(ode_func, t_finom, [0.1; 0]);
mu_elmeleti = 1.5 * t_finom;

T_finom_dl = dlarray(t_finom', 'CB');
pred_finom = extractdata(predict(net, T_finom_dl)); 
x_nn_predikcio = pred_finom(1, :)';
mu_nn_predikcio = pred_finom(2, :)';

figure('Name', 'PINN eredmény', 'Position', [100, 100, 900, 550]);
plot(t_meres, x_zajos, 'k.', 'MarkerSize', 5); hold on;
plot(t_finom, x_finom_tiszta(:, 1), 'b', 'LineWidth', 2);
plot(t_finom, x_nn_predikcio, 'r--', 'LineWidth', 2);
title('Pálya rekonstrukció és zajszűrés');
xlabel('Idő [s]'); ylabel('x(t)');
legend('Generált mérési pontok (zajos)', 'Valós tiszta pálya', 'PINN predikció'); grid on;

figure('Name', 'Mu paraméter változása és lefutása', 'Position', [150, 150, 900, 550]);
subplot(1, 2, 1);
plot(1:total_iterations, mu_mean_history, 'r-', 'LineWidth', 1.5); hold on;
yline(mean(mu_elmeleti), 'k--', 'Valós átlagos \mu');
title('Átlagos becsült \mu az iterációk során');
xlabel('Tanítási lépés'); ylabel('Átlagos \mu');
legend('Becsült átlag \mu', 'Elméleti átlag \mu'); grid on;

subplot(1, 2, 2);
plot(t_finom, mu_elmeleti, 'b-', 'LineWidth', 2); hold on;
plot(t_finom, mu_nn_predikcio, 'r--', 'LineWidth', 2);
title('A hálózat által becsült \mu(t) függvény lefutása');
xlabel('Idő [s]'); ylabel('\mu(t)');
legend('Valós \mu(t) = 1.5 - 0.05t', 'Hálózat \mu(t) kimenete'); grid on;

figure('Name', 'Loss változása', 'Position', [200, 200, 900, 550]);
semilogy(1:total_iterations, loss_history, 'k-', 'LineWidth', 1.5); hold on;
semilogy(1:total_iterations, loss_data_history, 'b-', 'LineWidth', 1.2);
semilogy(1:total_iterations, loss_physics_history, 'r-', 'LineWidth', 1.2);
semilogy(1:total_iterations, loss_ic_history, 'g-', 'LineWidth', 1.2);
title('Loss komponensek változása logaritmikus skálán');
xlabel('Tanítási lépés'); ylabel('Loss');
legend('Teljes loss', 'Adat loss', 'Fizikai loss', 'Kezdeti feltétel loss'); grid on;

%% 6. KOLLOKÁCIÓS VESZTESÉGFÜGGVÉNY
function [loss, grad_net, loss_data, loss_physics, loss_ic, mu_mean] = evalLossAndGradientsCollocation(...
    net_in, t_data, x_data_target, t_coll, lambda_phys)

    % 1. Adathiba (kizárólag az 1. kimenetre a mérési pontokon)
    pred_data = forward(net_in, t_data);
    x_pred_data = pred_data(1, :);
    loss_data = mse(x_pred_data, x_data_target);
    
    % 2. Fizikai reziduál kollokációs pontokon
    pred_coll = forward(net_in, t_coll);
    x_pred_coll  = pred_coll(1, :); % 1. kimenet: elmozdulás
    mu_pred_coll = pred_coll(2, :); % 2. kimenet: maga a mu(t)
    
    mu_mean = mean(mu_pred_coll);

    % Idő szerinti deriváltak autograddel
    v_pred_coll = dlgradient(sum(x_pred_coll, 'all'), t_coll, 'EnableHigherDerivatives', true);
    a_pred_coll = dlgradient(sum(v_pred_coll, 'all'), t_coll, 'EnableHigherDerivatives', true);
    
    % Van der Pol differenciálegyenlet reziduál
    res = a_pred_coll - mu_pred_coll .* (1 - x_pred_coll.^2) .* v_pred_coll + x_pred_coll;
    loss_physics = mean(res.^2, 'all');
    
    % 3. Kezdeti feltételek
    loss_ic_x = (x_pred_coll(1) - 0.1)^2;
    loss_ic_v = v_pred_coll(1)^2;
    loss_ic = 0.1 * (loss_ic_x + loss_ic_v);
    
    loss = loss_data + lambda_phys * loss_physics + loss_ic;
    
    % 4. Gradiens képzés kizárólag a hálózat tanulható súlyaira
    grad_net = dlgradient(loss, net_in.Learnables);
end