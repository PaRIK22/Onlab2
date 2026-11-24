clear; clc; close all;

%% 1. KÖZVETLEN ADATGENERÁLÁS ÉS KOLLOKÁCIÓS PONTOK
N_data = 50;
t_meres = linspace(0, 25, N_data)';

% Meresi adatok generalasa 
ode_func = @(t, x) [x(2); 1.5 * (1 - x(1)^2) * x(2) - x(1)];
%ode_func = @(t, x) [x(2); (1.5 - 0.05*t) * (1 - x(1)^2) * x(2) - x(1)];
[~, x_adat] = ode45(ode_func, t_meres, [0.1; 0]); 
x_tiszta = x_adat(:, 1);

% Zaj hozzáadása a mért adatokhoz
zaj_szint = 0.001; 
x_zajos = x_tiszta + zaj_szint * randn(size(x_tiszta));

% Kollokációs pontok a differenciálegyenlet kiértékeléséhez
N_coll = 300; 
t_coll = linspace(0, 25, N_coll)';

% dlarray formátum
T_data_dl = dlarray(t_meres', 'CB'); 
X_data_dl = dlarray(x_zajos', 'CB');
T_coll_dl = dlarray(t_coll', 'CB');

%% 2. ARCHITEKTÚRA
neuron_szam = 32; 
layers = [
    featureInputLayer(1, 'Normalization', 'none') 
    fullyConnectedLayer(neuron_szam)                    
    tanhLayer                                     
    fullyConnectedLayer(neuron_szam)                    
    tanhLayer           
    fullyConnectedLayer(neuron_szam)                    
    tanhLayer 
    fullyConnectedLayer(2)  % 1. kimenet: x(t), 2. kimenet: mu(t)
];
net = dlnetwork(layers);

%% 3. Háló
warmup_epochs = 1000; 
adam_epochs = 20000;
lbfgs_iterations = 600;
global_learnRate = 0.001;

trailingAvg_net = [];   
sqTrailingAvg_net = []; 

total_iterations = adam_epochs + lbfgs_iterations;
loss_history = zeros(total_iterations, 1);
loss_data_history = zeros(total_iterations, 1);
loss_physics_history = zeros(total_iterations, 1);

fprintf('=== 1. SZAKASZ: ADAM (Összesen %d epoch) ===\n', adam_epochs);
total_timer = tic;
adam_timer = tic;

netCell = {net};

for epoch = 1:adam_epochs
    if epoch <= warmup_epochs
        lambda_phys = 0.0;
    else
        lambda_phys = 1.0;
    end
    
    % Függvényhívás dlfeval-lal
    [loss, gradsCell, loss_data_val, loss_phys_val, loss_ic_val, mu_coll_pred] = dlfeval(@evalLossAndGradients2Output, netCell, T_data_dl, X_data_dl, T_coll_dl, lambda_phys);
    
    grad_net = gradsCell{1};

    % Hálózat súlyainak frissítése
    [net, trailingAvg_net, sqTrailingAvg_net] = adamupdate(net, grad_net, trailingAvg_net, sqTrailingAvg_net, epoch, global_learnRate);
    
    netCell = {net};

    %plot
    loss_history(epoch) = extractdata(loss);
    loss_data_history(epoch) = extractdata(loss_data_val);
    loss_physics_history(epoch) = extractdata(loss_phys_val);
   
    if mod(epoch, 1000) == 0
        fprintf('Adam Epoch %5d/%d | Hiba: %.5f | Fizikai Loss: %.5f | Átlag mu: %.4f\n', epoch, adam_epochs, loss_history(epoch), loss_physics_history(epoch), mu_mean_history(epoch));
    end
end

adam_time = toc(adam_timer);
fprintf('Adam futási idő: %.2f másodperc (%.2f perc)\n', adam_time, adam_time / 60);

%% 4. MÁSODIK SZAKASZ: BEÉPÍTETT L-BFGS FINOMHANGOLÁS
fprintf('\n=== 2. SZAKASZ: BEÉPÍTETT L-BFGS FINOMHANGOLÁS ===\n');
lbfgs_timer = tic;
lbfgs_state = [];       
lambda_phys = 1.0;

% lossFcn beágyazott dlfeval-lal közvetlenül ugyanarra a függvényre
lossFcn = @(pCell) dlfeval(@evalLossAndGradients2Output, pCell, T_data_dl, X_data_dl, T_coll_dl, lambda_phys);

for iter = 1:lbfgs_iterations
    % L-BFGS kvázi-Newton frissítés
    [netCell, lbfgs_state] = lbfgsupdate(netCell, lossFcn, lbfgs_state);
    
    % Állapot kiértékelése a naplózáshoz
    [loss_lbfgs, ~, loss_data_val, loss_phys_val, loss_ic_val, mu_coll_pred] = lossFcn(netCell);
    
    idx = adam_epochs + iter;
    loss_history(idx) = extractdata(loss_lbfgs);
    loss_data_history(idx) = extractdata(loss_data_val);
    loss_physics_history(idx) = extractdata(loss_phys_val);
    
    if mod(iter, 100) == 0 || iter == lbfgs_iterations
        fprintf('L-BFGS Iter %4d/%d | Hiba: %.5f | Fizikai Loss: %.5f | Átlag mu: %.4f\n', ...
            iter, lbfgs_iterations, loss_history(idx), loss_physics_history(idx), mu_mean_history(idx));
    end
end

net = netCell{1};

lbfgs_time = toc(lbfgs_timer);
total_time = toc(total_timer);
fprintf('L-BFGS futási idő: %.2f másodperc (%.2f perc)\n', lbfgs_time, lbfgs_time / 60);
fprintf('Teljes futási idő: %.2f másodperc (%.2f perc)\n', total_time, total_time / 60);

%% 5. KIÉRTÉKELÉS ÉS ÁBRÁZOLÁS
t_finom = linspace(0, 25, 2500)';
[~, x_finom_tiszta] = ode45(ode_func, t_finom, [0.1; 0]);
T_finom_dl = dlarray(t_finom', 'CB');

% Forward kiértékelés a finom időrácson
pred_finom = extractdata(forward(net, T_finom_dl));
x_nn_pred = pred_finom(1, :)';
mu_nn_pred = pred_finom(2, :)';
mu_valos_elmeleti = 1.5 * ones(size(t_finom));%
%mu_valos_elmeleti = 1.5 - 0.05 * t_finom;

% 1. Ábra: Pálya illeszkedése
figure('Name', 'Pálya rekonstrukció', 'Position', [100, 100, 800, 450]);
plot(t_meres, x_zajos, 'k.', 'MarkerSize', 8); hold on;
plot(t_finom, x_finom_tiszta(:, 1), 'b', 'LineWidth', 2);
plot(t_finom, x_nn_pred, 'r--', 'LineWidth', 1.8);
title('Pálya illeszkedése x(t)');
xlabel('Idő [s]'); ylabel('x(t)');
legend('Zajos mért pontok', 'Valós tiszta pálya', 'PINN jósolt x(t)'); grid on;

% 2. Ábra: A hálózat által talált mu(t) függvényalak
figure('Name', 'Becsült mu profil', 'Position', [150, 150, 800, 450]);
plot(t_finom, mu_valos_elmeleti, 'k--', 'LineWidth', 2); hold on;
plot(t_finom, mu_nn_pred, 'r-', 'LineWidth', 1.8);
title('A hálózat 2. kimenete: \mu(t) becslése');
xlabel('Idő [s]'); ylabel('\mu(t)');
legend('Valós célfüggvény (\mu = 1.5)', 'Hálózat által jósolt \mu(t)'); grid on;

% 3. Ábra: Loss komponensek a teljes folyamat alatt (Adam + L-BFGS)
figure('Name', 'Loss változása', 'Position', [200, 200, 800, 450]);
semilogy(1:total_iterations, loss_history, 'k-', 'LineWidth', 1.5); hold on;
semilogy(1:total_iterations, loss_data_history, 'b-', 'LineWidth', 1.2);
semilogy(1:total_iterations, loss_physics_history, 'r-', 'LineWidth', 1.2);
xline(adam_epochs, 'm--', 'L-BFGS kezdete', 'LineWidth', 1.5);
title('Loss komponensek alakulása (Adam + L-BFGS)');
xlabel('Iteráció'); ylabel('Loss');
legend('Teljes loss', 'Adat loss', 'Fizikai loss', 'Kezdeti feltétel loss', 'L-BFGS kezdete'); grid on;

%% 6. KOLLOKÁCIÓS VESZTESÉGFÜGGVÉNY (EGYETLEN KÖZÖS FÜGGVÉNY)
function [loss, gradsCell, loss_data, loss_physics, loss_ic, mu_pred_coll] = evalLossAndGradients2Output(paramsCell, t_data, x_data_target, t_coll, lambda_phys)

    net_in = paramsCell{1};

    % 1. Adathiba a mérési pontokon (csak az 1. kimenetet, x-et illesztjük a méréshez)
    pred_data = forward(net_in, t_data);
    x_pred_data = pred_data(1, :);
    loss_data = mse(x_pred_data, x_data_target);
    
    % 2. Fizikai reziduál a kollokációs pontokon
    pred_coll = forward(net_in, t_coll);
    x_pred_coll = pred_coll(1, :);
    mu_pred_coll = pred_coll(2, :); % A háló 2. kimenete adja a mu-t
    
    % Idő szerinti deriválás az automatikus differenciálóval
    v_pred_coll = dlgradient(sum(x_pred_coll, 'all'), t_coll, 'EnableHigherDerivatives', true);
    a_pred_coll = dlgradient(sum(v_pred_coll, 'all'), t_coll, 'EnableHigherDerivatives', true);
    
    % Van der Pol reziduál: a - mu(t)*(1 - x^2)*v + x = 0
    res = a_pred_coll - mu_pred_coll .* (1 - x_pred_coll.^2) .* v_pred_coll + x_pred_coll;
    loss_physics = mean(res.^2, 'all');
    
    % 3. Kezdeti feltételek
    loss_ic_x = (x_pred_coll(1) - 0.1)^2;
    loss_ic_v = v_pred_coll(1)^2;
    loss_ic = 0.1 * (loss_ic_x + loss_ic_v);
    
    %Mu derivalt buntetese hullamzas ellen
    dmu_dt = dlgradient(sum(mu_pred_coll, 'all'), t_coll, 'EnableHigherDerivatives', true);
    loss_smooth = 10 * mean(dmu_dt.^2, 'all');

    % Teljes veszteség
    loss = loss_data + lambda_phys * loss_physics + loss_ic + loss_smooth;
    
    % Gradiens a hálózat összes tanulható súlyára
    grad_net = dlgradient(loss, net_in.Learnables);
    gradsCell = {grad_net};
end