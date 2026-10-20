clear; clc; close all;

%% 1. KÖZVETLEN ADATGENERÁLÁS ÉS KOLLOKÁCIÓS PONTOK
N_data = 2000;
t_meres = linspace(0, 25, N_data)';
ode_func = @(t, x) [x(2); (1.5 - 0.05*t) * (1 - x(1)^2) * x(2) - x(1)];
[~, x_adat] = ode45(ode_func, t_meres, [0.1; 0]); 
x_tiszta = x_adat(:, 1);

% Zaj hozzáadása a mért adatokhoz
zaj_szint = 0.001; 
x_zajos = x_tiszta + zaj_szint * randn(size(x_tiszta));

% Független kollokációs pontok
N_coll = 3000; 
t_coll = linspace(0, 25, N_coll)';

% dlarray formátum
T_data_dl = dlarray(t_meres', 'CB'); 
X_data_dl = dlarray(x_zajos', 'CB');
T_coll_dl = dlarray(t_coll', 'CB');

%% 2. ARCHITEKTÚRA ÉS SKÁLÁZÁS
neuron_szam = 64; 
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

% Időfelező pont a mérés hossza alapján (ortogonalizációs bázis)
t_mid = 12.5; 

scale_mu0 = 1.0;
scale_b   = 0.01; 

% Normalizált kezdeti paramétertipp [mu0_norm; b_norm]
params_phys = dlarray([1.0; 1.0]);

%% 3. ELSŐ SZAKASZ: ADAM TANÍTÁS
warmup_epochs = 1500; 
adam_epochs = 6000;
lbfgs_iterations = 3000;
global_learnRate = 0.001;

trailingAvg_net = [];   
sqTrailingAvg_net = []; 
trailingAvg_phys = [];
sqTrailingAvg_phys = [];

%plot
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
        lambda_phys = 2.0;
    end
    
    paramsCell = {net, params_phys};
    
    % Függvényhívás az ortogonalizált loss függvénnyel
    [loss, gradsCell, loss_data_val, loss_phys_val, loss_ic_val] = ...
        dlfeval(@evalLossAndGradientsOrthogonal, paramsCell, T_data_dl, X_data_dl, T_coll_dl, ...
                lambda_phys, scale_mu0, scale_b, t_mid);
    
    grad_net = gradsCell{1};
    grad_phys = gradsCell{2};

    [net, trailingAvg_net, sqTrailingAvg_net] = adamupdate(net, grad_net, trailingAvg_net, sqTrailingAvg_net, epoch, global_learnRate);
    
    if epoch > warmup_epochs
        eff_epoch = epoch - warmup_epochs;
        [params_phys, trailingAvg_phys, sqTrailingAvg_phys] = adamupdate(...
            params_phys, grad_phys, trailingAvg_phys, sqTrailingAvg_phys, eff_epoch, global_learnRate);
    end

    akt_p = extractdata(params_phys);
    mu0_akt = scale_mu0 * akt_p(1);
    b_akt   = scale_b   * akt_p(2);
    a_akt   = mu0_akt + t_mid * b_akt; % a rekonstruálása
    
    loss_history(epoch) = extractdata(loss);
    a_history(epoch) = a_akt;
    b_history(epoch) = b_akt;
    loss_data_history(epoch) = extractdata(loss_data_val);
    loss_physics_history(epoch) = extractdata(loss_phys_val);
    loss_ic_history(epoch) = extractdata(loss_ic_val);
   
    if mod(epoch, 1000) == 0
        fprintf('Adam Epoch %5d/%d | Hiba: %.5f | Becsült a: %.4f | Becsült b: %.4f\n', ...
            epoch, adam_epochs, extractdata(loss), a_akt, b_akt);
    end
end

adam_time = toc(adam_timer);
fprintf('Adam futási idő: %.2f másodperc (%.2f perc)\n', adam_time, adam_time / 60);

%% 4. MÁSODIK SZAKASZ: BEÉPÍTETT L-BFGS FINOMHANGOLÁS
fprintf('\n=== 2. SZAKASZ: BEÉPÍTETT L-BFGS FINOMHANGOLÁS ===\n');
lbfgs_timer = tic;
lbfgs_state = [];       
learnablesCell = {net, params_phys};
lambda_phys = 2.0;

% lossFcn beágyazott dlfeval-lal
lossFcn = @(pCell) dlfeval(@evalLossAndGradientsOrthogonal, ...
    pCell, T_data_dl, X_data_dl, T_coll_dl, lambda_phys, scale_mu0, scale_b, t_mid);

for iter = 1:lbfgs_iterations
    [learnablesCell, lbfgs_state] = lbfgsupdate(learnablesCell, lossFcn, lbfgs_state);
    
    [loss_lbfgs, ~, loss_data_val, loss_phys_val, loss_ic_val] = lossFcn(learnablesCell);
    
    akt_p = extractdata(learnablesCell{2});
    mu0_akt = scale_mu0 * akt_p(1);
    b_akt   = scale_b   * akt_p(2);
    a_akt   = mu0_akt + t_mid * b_akt;
    
    idx = adam_epochs + iter;
    loss_history(idx) = extractdata(loss_lbfgs);
    a_history(idx) = a_akt;
    b_history(idx) = b_akt;
    loss_data_history(idx) = extractdata(loss_data_val);
    loss_physics_history(idx) = extractdata(loss_phys_val);
    loss_ic_history(idx) = extractdata(loss_ic_val);
    
    if mod(iter, 100) == 0 || iter == lbfgs_iterations
        fprintf('L-BFGS Iter %4d/%d | Becsült a: %.5f | Becsült b: %.5f\n', ...
            iter, lbfgs_iterations, a_akt, b_akt);
    end
end

lbfgs_time = toc(lbfgs_timer);
total_time = toc(total_timer);
fprintf('L-BFGS futási idő: %.2f másodperc (%.2f perc)\n', lbfgs_time, lbfgs_time / 60);
fprintf('Teljes futási idő: %.2f másodperc (%.2f perc)\n', total_time, total_time / 60);

% Végső állapot kicsomagolása
net = learnablesCell{1};
params_phys = learnablesCell{2};
akt_p_opt = extractdata(params_phys);

mu0_vegleges = scale_mu0 * akt_p_opt(1);
b_vegleges   = scale_b   * akt_p_opt(2);
a_vegleges   = mu0_vegleges + t_mid * b_vegleges;

fprintf('\n=== VÉGEREDMÉNY ===\n');
fprintf('Becsült a: %.5f (Valós: 1.50) | Hiba: %.2f%%\n', a_vegleges, abs(a_vegleges-1.5)/1.5*100);
fprintf('Becsült b: %.5f (Valós: 0.05) | Hiba: %.2f%%\n', b_vegleges, abs(b_vegleges-0.05)/0.05*100);

%% 5. ÁBRÁZOLÁS
t_finom = linspace(0, 25, 2500)';
[~, x_finom_tiszta] = ode45(ode_func, t_finom, [0.1; 0]);
T_finom_dl = dlarray(t_finom', 'CB');
x_nn_predikcio = extractdata(predict(net, T_finom_dl)); 

figure('Name', 'PINN eredmény', 'Position', [100, 100, 900, 550]);
plot(t_meres, x_zajos, 'k.', 'MarkerSize', 5); hold on;
plot(t_finom, x_finom_tiszta(:, 1), 'b', 'LineWidth', 2);
plot(t_finom, x_nn_predikcio', 'r--', 'LineWidth', 2);
title(sprintf('Pálya | a = %.4f, b = %.5f', a_vegleges, b_vegleges));
xlabel('Idő [s]'); ylabel('x(t)');
legend('Mért zajos adatok', 'Valós tiszta pálya', 'PINN predikció'); grid on;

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
xlabel('Tanítási lépés'); ylabel('Loss');
legend('Teljes loss', 'Adat loss', 'Fizikai loss', 'Kezdeti feltétel loss'); grid on;

%% 6. ORTOGONALIZÁLT KOLLOKÁCIÓS VESZTESÉGFÜGGVÉNY
function [loss, gradsCell, loss_data, loss_physics, loss_ic] = evalLossAndGradientsOrthogonal(...
    paramsCell, t_data, x_data_target, t_coll, lambda_phys, scale_mu0, scale_b, t_mid)

    net_in = paramsCell{1};
    phys_in = paramsCell{2};
    
    % 1. Adathiba a mérési pontokon
    x_pred_data = forward(net_in, t_data);
    loss_data = mse(x_pred_data, x_data_target);
    
    % 2. Fizikai reziduál a kollokációs pontokon
    x_pred_coll = forward(net_in, t_coll);
    v_pred_coll = dlgradient(sum(x_pred_coll, 'all'), t_coll, 'EnableHigherDerivatives', true);
    a_pred_coll = dlgradient(sum(v_pred_coll, 'all'), t_coll, 'EnableHigherDerivatives', true);
    
    % Paraméterek és ortogonális csillapítás
    mu0_real = scale_mu0 * phys_in(1);
    b_real   = scale_b   * phys_in(2);
    
    % mu(t) = mu0 - b * (t - t_mid)
    mu_eff = mu0_real - b_real .* (t_coll - t_mid);
    
    res = a_pred_coll - mu_eff .* (1 - x_pred_coll.^2) .* v_pred_coll + x_pred_coll;
    loss_physics = mean(res.^2, 'all');
    
    % 3. Kezdeti feltételek
    loss_ic_x = (x_pred_coll(1) - 0.1)^2;
    loss_ic_v = v_pred_coll(1)^2;
    loss_ic = 0.1 * (loss_ic_x + loss_ic_v);
    
    loss = loss_data + lambda_phys * loss_physics + loss_ic;
    
    % 4. Gradiens képzés
    [grad_net, grad_phys] = dlgradient(loss, net_in.Learnables, phys_in);
    gradsCell = {grad_net, grad_phys};
end