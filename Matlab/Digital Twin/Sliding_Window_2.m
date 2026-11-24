clear; clc; close all;
load('meresi_adatok.mat');

%% 1. CSÚSZÓABLAK ÉS HÁLÓZAT BEÁLLÍTÁSAI
T_ablak = 10.0;       % Ablakszélesség [s]
dT_lepes = 2.5;       % Ablak léptetése [s]
t_kezdetek = 0 : dT_lepes : (T_max - T_ablak);
ablakok_szama = length(t_kezdetek);

% Normált kollokációs pontok [-1, 1] tartományon a tanh rétegekhez
N_coll = 2000;
t_coll_norm = linspace(-1, 1, N_coll)';
T_coll_dl = dlarray(t_coll_norm', 'CB');

% Időskálázási szorzó a deriváltakhoz (dt_norm / dt = 2 / T_ablak)
%t_norm = 2.0 * ((t_meres(idx) - t_start) / T_ablak) - 1.0
%t_norm = 2*t/T_ablak - 2*t_start/T_ablak-1
%dt_norm/dt = 2*t/T_ablak = 0.2 = dt_scale
% v_pred_coll = dx/dt = (dx / dt_norm) * (dt_norm / dt) = v_norm * dt_scale

% Gyorsula:
% a_pred_coll = d^2x / dt^2 = d/dt (dx/dt)
% a_pred_coll = d/dt (v_norm * dt_scale)
% a_pred_coll = dt_scale * (d/dt (v_norm))

% d/dt (v_norm) = (dv_norm / dt_norm) * (dt_norm / dt) = a_norm * dt_scale
% a_pred_coll = dt_scale * (a_norm * dt_scale) = (dt_scale)^2 * a_norm
dt_scale = 2.0 / T_ablak;

neuron_szam = 32; 
layers = [
    featureInputLayer(1, 'Normalization', 'none') 
    fullyConnectedLayer(neuron_szam)                    
    tanhLayer                                     
    fullyConnectedLayer(neuron_szam)                    
    tanhLayer                                     
    fullyConnectedLayer(1)                        
];

% Gyári névleges kezdőérték az 1. ablakhoz
mu_aktualis = 1.50;

% Eredménytárolók
t_ablak_kozep = zeros(ablakok_szama, 1);
mu_becsult_history = zeros(ablakok_szama, 1);
mu_valos_ablak = zeros(ablakok_szama, 1);

%% 2. CSÚSZÓABLAKOS DIGITÁLIS IKER CIKLUS
for w = 1:ablakok_szama
    t_start = t_kezdetek(w);
    t_end = t_start + T_ablak;
    t_ablak_kozep(w) = (t_start + t_end) / 2;
    
    % Aktuális ablak kivágása és normálása [-1, 1] közé
    idx = (t_meres >= t_start) & (t_meres <= t_end); %mask
    t_ablak_norm = 2.0 * ((t_meres(idx) - t_start) / T_ablak) - 1.0; %[-1,1] koze
    x_ablak_zajos = x_zajos(idx);
    mu_valos_ablak(w) = mean(mu_valos(idx));
    
    T_data_dl = dlarray(t_ablak_norm', 'CB');
    X_data_dl = dlarray(x_ablak_zajos', 'CB');

    net = dlnetwork(layers);
    params_phys = dlarray(mu_aktualis);
    
    % --- 1. SZAKASZ: ADAM TANÍTÁS (Pálya-stabilizált warmuppal) ---
    warmup_epochs = 1500;
    adam_epochs = 2500;
    lr_net = 0.003; %optimalizalni
    lr_phys = 0.001; %optimalizalni
    trailingAvg_net = []; 
    sqTrailingAvg_net = [];
    trailingAvg_phys = [];
    sqTrailingAvg_phys = [];
    phys_step = 0;
    
    for epoch = 1:adam_epochs
        % Először csak a pályát tanítjuk, a fizikát csak akkor kapcsoljuk be,
        % ha letelt a warmup ÉS a pálya már rásimult a hullámra (loss_data < 1e-3)
        if epoch <= warmup_epochs
            lambda_phys = 0.0;
        else
            lambda_phys = 1.0; %0.2? Erdemes lenne kihagyni?
        end
        
        paramsCell = {net, params_phys};
        [~, gradsCell, loss_data_val] = dlfeval(@evalLossAndGradientsCollocation, paramsCell, T_data_dl, X_data_dl, T_coll_dl, lambda_phys, dt_scale);
        
        [net, trailingAvg_net, sqTrailingAvg_net] = adamupdate(net, gradsCell{1}, trailingAvg_net, sqTrailingAvg_net, epoch, lr_net);
        
        if epoch > warmup_epochs && extractdata(loss_data_val) < 1e-3
            phys_step = phys_step + 1; %adam megbolondul ha nem 0-tol indulnak az epochjai -> tulrant ha azt hiszi le van maradva
            [params_phys, trailingAvg_phys, sqTrailingAvg_phys] = adamupdate(params_phys, gradsCell{2}, trailingAvg_phys, sqTrailingAvg_phys, phys_step, lr_phys);
        end
    end
    
    % --- 2. SZAKASZ: L-BFGS FINOMHANGOLÁS ---
    lbfgs_iterations = 600;
    lbfgs_state = [];
    learnablesCell = {net, params_phys};
    lambda_phys = 1.0;
    
    lossFcn = @(pCell) dlfeval(@evalLossAndGradientsCollocation, pCell, T_data_dl, X_data_dl, T_coll_dl, lambda_phys, dt_scale);
    
    for iter = 1:lbfgs_iterations
        [learnablesCell, lbfgs_state] = lbfgsupdate(learnablesCell, lossFcn, lbfgs_state);
    end
    
    % Eredmény kinyerése
    net = learnablesCell{1};
    params_phys = learnablesCell{2};
    mu_aktualis = double(extractdata(params_phys));
    mu_becsult_history(w) = mu_aktualis;
    
    fprintf('Ablak %2d/%2d [%4.1f - %4.1f s] | Valós mu: %.4f | Becsült mu: %.4f', ...
        w, ablakok_szama, t_start, t_end, mu_valos_ablak(w), mu_aktualis);
end

%% 3. EREDMÉNYEK MENTÉSE
save('twin_eredmenyek.mat', 't_ablak_kozep', 'mu_becsult_history', 'mu_valos_ablak', 'T_ablak', 'dT_lepes');

%% 4. VESZTESÉGFÜGGVÉNY
function [loss, gradsCell, loss_data, loss_physics] = evalLossAndGradientsCollocation(...
    paramsCell, t_data, x_data_target, t_coll, lambda_phys, dt_scale)

    net_in = paramsCell{1};
    phys_in = paramsCell{2};
    
    % 1. Adathiba
    x_pred_data = forward(net_in, t_data);
    loss_data = mse(x_pred_data, x_data_target);
    
    % 2. Fizikai reziduál (láncszabály korrekcióval: d/dt = dt_scale * d/dt_norm)
    x_pred_coll = forward(net_in, t_coll);
    v_norm = dlgradient(sum(x_pred_coll, 'all'), t_coll, 'EnableHigherDerivatives', true);
    a_norm = dlgradient(sum(v_norm, 'all'), t_coll, 'EnableHigherDerivatives', true);
    
    v_pred_coll = dt_scale .* v_norm;
    a_pred_coll = (dt_scale^2) .* a_norm;
    
    res = a_pred_coll - phys_in .* (1 - x_pred_coll.^2) .* v_pred_coll + x_pred_coll;
    loss_physics = mean(res.^2, 'all');
    
    loss = loss_data + lambda_phys * loss_physics;
    
    [grad_net, grad_phys] = dlgradient(loss, net_in.Learnables, phys_in);
    gradsCell = {grad_net, grad_phys};
end