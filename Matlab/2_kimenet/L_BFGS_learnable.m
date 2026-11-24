clear; clc; close all;

%% 1. ADATGENERÁLÁS
dt = 0.001;
t_meres = (0:dt:25)';

ode_func = @(t, x) [x(2); (1.5 - 0.05*t) * (1 - x(1)^2) * x(2) - x(1)];
[~, x_adat] = ode45(ode_func, t_meres, [0.1; 0]); 
x_tiszta = x_adat(:, 1);

% Zaj
zaj_szint = 0.001; 
x_zajos = x_tiszta + zaj_szint * randn(size(x_tiszta));

% dlarray formátum
T_dl = dlarray(t_meres', 'CB'); 
X_cel_dl = dlarray(x_zajos', 'CB');

%% 2. ARCHITEKTÚRA ÉS SKÁLÁZÁS
neuron_szam = 32; 
layers = [
    featureInputLayer(1, 'Normalization', 'none') 
    fullyConnectedLayer(neuron_szam)                    
    tanhLayer                                     
    fullyConnectedLayer(neuron_szam)                    
    tanhLayer    
    fullyConnectedLayer(neuron_szam)                    
    tanhLayer     
    fullyConnectedLayer(1)                        
];
net = dlnetwork(layers);

scale_a = 1.0;
scale_b = 0.01;

% Normalizált kezdeti tipp
params_phys = dlarray([1.0; 1.0]);

%% 3. ADAM
warmup_epochs = 2000; 
adam_epochs = 5000; % 2000 warmup + 6000 együttes lépés
lbfgs_iterations = 1500;
global_learnRate = 0.001;

trailingAvg_net = [];   
sqTrailingAvg_net = []; 
trailingAvg_phys = [];
sqTrailingAvg_phys = [];

loss_history_adam = zeros(adam_epochs, 1);
a_history_adam = zeros(adam_epochs, 1);
b_history_adam = zeros(adam_epochs, 1);

total_iterations = adam_epochs + lbfgs_iterations;
loss_history = zeros(total_iterations, 1);
a_history = zeros(total_iterations, 1);
b_history = zeros(total_iterations, 1);
loss_data_history = zeros(total_iterations, 1);
loss_physics_history = zeros(total_iterations, 1);
loss_ic_history = zeros(total_iterations, 1);

fprintf('=== 1. SZAKASZ: ADAM (Összesen %d epoch) ===\n', adam_epochs);

total_timer = tic;
adam_timer = tic;

for epoch = 1:adam_epochs
    if epoch <= warmup_epochs
        lambda_phys = 0.0;
    else
        lambda_phys = 1.0;
    end
    
    % Csomagolás cell tömbbe a bemenethez
    paramsCell = {net, params_phys};

    % Függvényhívás dlfeval-lal
    [loss, gradsCell, loss_data_value, loss_physics_value, loss_ic_value] = ...
        dlfeval(@evalLossAndGradientsCell, paramsCell, T_dl, X_cel_dl, lambda_phys, scale_a, scale_b);

    % Szétbontás az Adam számára
    grad_net = gradsCell{1};
    grad_phys = gradsCell{2};

    % Hálózat frissítése
    [net, trailingAvg_net, sqTrailingAvg_net] = adamupdate(net, grad_net, trailingAvg_net, sqTrailingAvg_net, epoch, global_learnRate);
    
    % Fizikai paraméterek frissítése a warmup után
    if epoch > warmup_epochs
        eff_epoch = epoch - warmup_epochs;
        [params_phys, trailingAvg_phys, sqTrailingAvg_phys] = adamupdate(params_phys, grad_phys, trailingAvg_phys, sqTrailingAvg_phys, eff_epoch, global_learnRate);
    end
    
    %plot
    akt_p = extractdata(params_phys);
    loss_history_adam(epoch) = extractdata(loss);
    a_history_adam(epoch) = scale_a * akt_p(1);
    b_history_adam(epoch) = scale_b * akt_p(2);
    loss_history(epoch) = loss_history_adam(epoch);
    a_history(epoch) = a_history_adam(epoch);
    b_history(epoch) = b_history_adam(epoch);
    loss_data_history(epoch) = extractdata(loss_data_value);
    loss_physics_history(epoch) = extractdata(loss_physics_value);
    loss_ic_history(epoch) = extractdata(loss_ic_value);
   
    if mod(epoch, 1000) == 0
        fprintf('Adam Epoch %5d/%d | Hiba: %.5f | Becsült a: %.4f | Becsült b: %.4f\n', ...
            epoch, adam_epochs, extractdata(loss), a_history_adam(epoch), b_history_adam(epoch));
    end
end

adam_time = toc(adam_timer);
fprintf('Adam futási idő: %.2f másodperc (%.2f perc)\n', ...
    adam_time, adam_time / 60);

%% 4. MÁSODIK SZAKASZ: L-BFGS (lbfgsupdate a dlfeval-ba ágyazott lossFcn-nel)
fprintf('\n=== 2. SZAKASZ: BEÉPÍTETT L-BFGS FINOMHANGOLÁS ===\n');

lbfgs_timer = tic;

lbfgs_state = [];       

% A tanítandó változók cell tömbje
learnablesCell = {net, params_phys};

% Az L-BFGS már a teljes fizikai loss-t optimalizálja.
lambda_phys = 1.0;
lossFcn = @(pCell) dlfeval(@evalLossAndGradientsCell, pCell, T_dl, X_cel_dl, lambda_phys, scale_a, scale_b);

for iter = 1:lbfgs_iterations
    % L-BFGS frissítés: (parameters, lossFcn, solverState)
    [learnablesCell, lbfgs_state] = lbfgsupdate(learnablesCell, lossFcn, lbfgs_state);

    % Az aktuális L-BFGS állapot naplózása a közös görbékhez
    [loss_lbfgs, ~, loss_data_value, loss_physics_value, loss_ic_value] = ...
        dlfeval(@evalLossAndGradientsCell, learnablesCell, T_dl, X_cel_dl, lambda_phys, scale_a, scale_b);
    akt_p = extractdata(learnablesCell{2});
    history_index = adam_epochs + iter;
    loss_history(history_index) = extractdata(loss_lbfgs);
    a_history(history_index) = scale_a * akt_p(1);
    b_history(history_index) = scale_b * akt_p(2);
    loss_data_history(history_index) = extractdata(loss_data_value);
    loss_physics_history(history_index) = extractdata(loss_physics_value);
    loss_ic_history(history_index) = extractdata(loss_ic_value);
    
    % Naplózás
    if mod(iter, 50) == 0 || iter == lbfgs_iterations
        a_akt = scale_a * akt_p(1);
        b_akt = scale_b * akt_p(2);
        fprintf('L-BFGS Iter %3d/%d | Becsült a: %.5f | Becsült b: %.5f\n', ...
            iter, lbfgs_iterations, a_akt, b_akt);
    end
end

lbfgs_time = toc(lbfgs_timer);
total_time = toc(total_timer);
fprintf('L-BFGS futási idő: %.2f másodperc (%.2f perc)\n', ...
    lbfgs_time, lbfgs_time / 60);
fprintf('Teljes futási idő: %.2f másodperc (%.2f perc)\n', ...
    total_time, total_time / 60);

% Végső állapot kicsomagolása a cellából
net = learnablesCell{1};
params_phys = learnablesCell{2};

akt_p_opt = extractdata(params_phys);
a_vegleges = scale_a * akt_p_opt(1);
b_vegleges = scale_b * akt_p_opt(2);

fprintf('\n=== VÉGEREDMÉNY ===\n');
fprintf('Becsült a: %.5f (Valós: 1.50) | Hiba: %.2f%%\n', a_vegleges, abs(a_vegleges-1.5)/1.5*100);
fprintf('Becsült b: %.5f (Valós: 0.05) | Hiba: %.2f%%\n', b_vegleges, abs(b_vegleges-0.05)/0.05*100);

%% 5. ÁBRÁZOLÁS
x_nn_predikcio = extractdata(predict(net, T_dl)); 

figure('Name', 'PINN eredmény', 'Position', [100, 100, 900, 550]);
plot(t_meres, x_zajos, 'k', 'LineWidth', 0.5); hold on;
plot(t_meres, x_tiszta, 'b', 'LineWidth', 2);
plot(t_meres, x_nn_predikcio', 'r--', 'LineWidth', 2);
title(sprintf('Pálya | a = %.4f, b = %.5f', a_vegleges, b_vegleges));
xlabel('Idő [s]'); ylabel('x(t)');
legend('Zajos', 'Valós tiszta', 'L-BFGS'); grid on;

figure('Name', 'Paraméterek változása', 'Position', [150, 150, 900, 550]);
plot(1:total_iterations, a_history, 'b-', 'LineWidth', 1.5); hold on;
yline(1.5, 'b--', 'Célérték a = 1.5');
plot(1:total_iterations, b_history, 'r-', 'LineWidth', 1.5);
yline(0.05, 'r--', 'Célérték b = 0.05');
title('Az a és b paraméter változása');
xlabel('Tanítási lépés'); ylabel('Érték');
legend('a', 'Célérték a', 'b', 'Célérték b'); grid on;

figure('Name', 'Loss változása', 'Position', [200, 200, 900, 550]);
semilogy(1:total_iterations, loss_history, 'k-', 'LineWidth', 1.5); hold on;
semilogy(1:total_iterations, loss_data_history, 'b-', 'LineWidth', 1.2);
semilogy(1:total_iterations, loss_physics_history, 'r-', 'LineWidth', 1.2);
semilogy(1:total_iterations, loss_ic_history, 'g-', 'LineWidth', 1.2);
title('Loss komponensek változása logaritmikus skálán');
xlabel('Tanítási lépés'); ylabel('Loss (logaritmikus skála)');
legend('Teljes loss', 'Adat loss', 'Fizikai loss', 'Kezdeti feltétel loss');
grid on;

%% 6. EGYESÍTETT VESZTESÉGFÜGGVÉNY
function [loss, gradsCell, loss_data, loss_physics, loss_ic_v] = evalLossAndGradientsCell(paramsCell, t_dl, x_cel_dl, lambda_phys, scale_a, scale_b)
    net_in = paramsCell{1};
    phys_in = paramsCell{2};
    
    % Hálózati kimenet és mérési adat hiba
    x_pred = forward(net_in, t_dl);
    loss_data = mse(x_pred, x_cel_dl);
    
    % Idő szerinti deriváltak autograddel
    v_pred = dlgradient(sum(x_pred, 'all'), t_dl, 'EnableHigherDerivatives', true);
    a_pred = dlgradient(sum(v_pred, 'all'), t_dl, 'EnableHigherDerivatives', true);
    
    % Fizikai visszaskálázás és reziduál
    a_real = scale_a * phys_in(1);
    b_real = scale_b * phys_in(2);
    mu_eff = a_real - b_real .* t_dl;
    
    res = a_pred - mu_eff .* (1 - x_pred.^2) .* v_pred + x_pred;
    loss_physics = mean(res.^2, 'all');
    
    lambda_ic = 0.1;

    loss_ic_x = (x_pred(1) - 0.1)^2;
    loss_ic_v = v_pred(1)^2;
    loss = loss_data + lambda_phys * loss_physics + lambda_ic * loss_ic_v + lambda_ic * loss_ic_x;
    
    % Gradiens képzés
    [grad_net, grad_phys] = dlgradient(loss, net_in.Learnables, phys_in);
    
    % Csomagolás cell tömbbe: [loss, gradsCell]
    gradsCell = {grad_net, grad_phys};
end