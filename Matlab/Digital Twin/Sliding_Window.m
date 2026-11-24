clear; clc; close all;
load('meresi_adatok.mat');

%% 1. CSÚSZÓABLAK ÉS HÁLÓZAT BEÁLLÍTÁSAI
T_ablak = 10.0;       % Ablakszélesség [s]
dT_lepes = 2.5;       % Ablak léptetése [s]
t_kezdetek = 0 : dT_lepes : (T_max - T_ablak);
ablakok_szama = length(t_kezdetek);

% Független kollokációs pontok a lokális [0, T_ablak] tartományon
N_coll = 2000;
t_coll = linspace(0, T_ablak, N_coll)';
T_coll_dl = dlarray(t_coll', 'CB');

% Hálózat architektúra (eredeti kód alapján) pinn nelkul lehet e
% kimenetkent becsulni a netet es a mu-t is -> ha igen, utana lehet
% megnezni pinnel es szetvarlasztani
neuron_szam = 32; 
layers = [
    featureInputLayer(1, 'Normalization', 'none') 
    fullyConnectedLayer(neuron_szam)                    
    tanhLayer                                     
    fullyConnectedLayer(neuron_szam)                    
    tanhLayer                                     
    fullyConnectedLayer(1)                        
];

% "Gyári" névleges kezdőérték az 1. ablakhoz
mu_aktualis = 1.50;

% Eredménytárolók az ablakokhoz
t_ablak_kozep = zeros(ablakok_szama, 1);
mu_becsult_history = zeros(ablakok_szama, 1);
mu_valos_ablak = zeros(ablakok_szama, 1);

%% 2. CSÚSZÓABLAKOS DIGITÁLIS IKER CIKLUS
for w = 1:ablakok_szama
    t_start = t_kezdetek(w);
    t_end = t_start + T_ablak;
    t_ablak_kozep(w) = (t_start + t_end) / 2;
    
    % Aktuális ablak adatainak kivágása és eltolása lokális [0, T_ablak] időre
    idx = (t_meres >= t_start) & (t_meres <= t_end); % csak az ablak adatai
    t_ablak_meres = t_meres(idx) - t_start; %0-10 koze transzformalas (tanh telitodik??)
    x_ablak_zajos = x_zajos(idx);
    mu_valos_ablak(w) = mean(mu_valos(idx));
    
    T_data_dl = dlarray(t_ablak_meres', 'CB');
    X_data_dl = dlarray(x_ablak_zajos', 'CB');
    
    % Új hálózat az ablakhoz, a fizikai paraméter viszont öröklődik!
    net = dlnetwork(layers);
    params_phys = dlarray(mu_aktualis);
    
    % --- 1. SZAKASZ: ADAM TANÍTÁS ---
    warmup_epochs = 1000;
    adam_epochs = 2000;
    global_learnRate = 0.002;
    trailingAvg_net = []; 
    sqTrailingAvg_net = [];
    trailingAvg_phys = []; 
    sqTrailingAvg_phys = [];
    
    for epoch = 1:adam_epochs
        if epoch <= warmup_epochs
            lambda_phys = 0.0;
        else
            lambda_phys = 1.0;
        end
        
        paramsCell = {net, params_phys};
        [~, gradsCell] = dlfeval(@evalLossAndGradientsCollocation, paramsCell, T_data_dl, X_data_dl, T_coll_dl, lambda_phys);
        
        grad_net = gradsCell{1};
        grad_phys = gradsCell{2};
        
        [net, trailingAvg_net, sqTrailingAvg_net] = adamupdate(net, grad_net, trailingAvg_net, sqTrailingAvg_net, epoch, global_learnRate);
        
        if epoch > warmup_epochs
            eff_epoch = epoch - warmup_epochs;
            [params_phys, trailingAvg_phys, sqTrailingAvg_phys] = adamupdate(...
                params_phys, grad_phys, trailingAvg_phys, sqTrailingAvg_phys, eff_epoch, global_learnRate);
        end
    end
    
    % --- 2. SZAKASZ: L-BFGS FINOMHANGOLÁS ---
    lbfgs_iterations = 500;
    lbfgs_state = [];
    learnablesCell = {net, params_phys};
    lambda_phys = 1.0; %optimalizalni
    
    lossFcn = @(pCell) dlfeval(@evalLossAndGradientsCollocation, pCell, T_data_dl, X_data_dl, T_coll_dl, lambda_phys);
    
    for iter = 1:lbfgs_iterations
        [learnablesCell, lbfgs_state] = lbfgsupdate(learnablesCell, lossFcn, lbfgs_state);
    end
    
    % Végső állapot kicsomagolása és átörökítése a következő ablakra
    net = learnablesCell{1};
    params_phys = learnablesCell{2};
    mu_aktualis = double(extractdata(params_phys)); %dlarray miatt extract kell
    mu_becsult_history(w) = mu_aktualis;
    
    %pinn vegso predikcios ertekek

    fprintf('Ablak %2d/%2d [%4.1f - %4.1f s] | Valós mu: %.4f | Becsült mu: %.4f\n', ...
        w, ablakok_szama, t_start, t_end, mu_valos_ablak(w), mu_aktualis);
end

%% 3. EREDMÉNYEK MENTÉSE
output_dir = fullfile(fileparts(mfilename('fullpath')), 'Generated_data');
save(fullfile(output_dir, 'twin_eredmenyek.mat'), 't_ablak_kozep', 'mu_becsult_history', ...
    'mu_valos_ablak', 'T_ablak', 'dT_lepes');

%% 4.VESZTESÉGFÜGGVÉNY
function [loss, gradsCell, loss_data, loss_physics] = evalLossAndGradientsCollocation(...
    paramsCell, t_data, x_data_target, t_coll, lambda_phys)

    net_in = paramsCell{1};
    phys_in = paramsCell{2};
    
    % 1. Adathiba a mért pontokon
    x_pred_data = forward(net_in, t_data);
    loss_data = mse(x_pred_data, x_data_target);
    
    % 2. Fizikai reziduál a kollokációs pontokon
    x_pred_coll = forward(net_in, t_coll);
    v_pred_coll = dlgradient(sum(x_pred_coll, 'all'), t_coll, 'EnableHigherDerivatives', true);
    a_pred_coll = dlgradient(sum(v_pred_coll, 'all'), t_coll, 'EnableHigherDerivatives', true);
    
    res = a_pred_coll - phys_in .* (1 - x_pred_coll.^2) .* v_pred_coll + x_pred_coll;
    loss_physics = mean(res.^2, 'all');
    
    loss = loss_data + lambda_phys * loss_physics;
    
    % 3. Gradiens képzés
    [grad_net, grad_phys] = dlgradient(loss, net_in.Learnables, phys_in);
    gradsCell = {grad_net, grad_phys};
end