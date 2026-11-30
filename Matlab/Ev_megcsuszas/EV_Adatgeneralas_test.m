clear; clc; close all;

%% 1. EV FIZIKAI PARAMÉTEREI (Negyedjármű - 100%-ban egyezik a tanítóval)
p.m = 450;           % Negyedjármű tömege [kg]
p.Jw = 1.2;          % Kerék + hajtáslánc tehetetlenségi nyomatéka [kg*m^2]
p.r = 0.32;          % Kerék sugara [m]
p.g = 9.81;          % Nehézségi gyorsulás [m/s^2]
p.Fz = p.m * p.g;    % Függőleges kerékterhelés [N]
p.c_aero = 0.35;     % Légellenállási együttható [N*s^2/m^2]
p.f_roll = 0.012;    % Gördülési ellenállási tényező [-]

% Burckhardt gumiabroncs-modell paraméterek
p.c1 = 1.28;
p.c2 = 23.99;
p.c3 = 0.52;

%% 2. TESZT ADATBÁZIS BEÁLLÍTÁSOK
N_menetek = 100;     % 100 teljesen új, ismeretlen tesztmenet
T_max = 16;          % Hosszabb menetek (16 s) az időbeli általánosítás tesztelésére
fs = 20;             % Mintavételi frekvencia [Hz]
N_pont = T_max * fs; % 320 pont / menet
t_vec = linspace(0, T_max, N_pont)';

rng(999);            % KÜLÖNBÖZŐ seed a tanítóhalmazhoz (42) képest!

% Előallokálás
N_osszes     = N_menetek * N_pont;
T_all        = zeros(N_osszes, 1);
v_zajos_all  = zeros(N_osszes, 1);
w_zajos_all  = zeros(N_osszes, 1);
ax_zajos_all = zeros(N_osszes, 1);
ax_s_all     = zeros(N_osszes, 1); 
dw_dt_all    = zeros(N_osszes, 1);
lambda_s_all = zeros(N_osszes, 1);
Fx_valos_all = zeros(N_osszes, 1);
mu_valos_all = zeros(N_osszes, 1);
menet_vege   = false(N_osszes, 1);

fprintf('=== %d ISMERETLEN EV TESZTMENET GENERÁLÁSA ===\n', N_menetek);
gen_timer = tic;

m_idx = 1;
while m_idx <= N_menetek
    if m_idx == 1
        % Az 1. menet egy dedikált 3-lépcsős (száraz -> vizes -> jeges) stresszteszt
        v0 = 8.0;
        y0 = [v0 / p.r; v0];
        mu_fun = @(t) 0.85 .* (t < 5.0) + 0.50 .* (t >= 5.0 & t < 11.0) + 0.25 .* (t >= 11.0);
        T_motor_fun = @(t) 550 .* (1 <= t & t <= 3) - 420 .* (4 <= t & t <= 8.0) ...
                         + 480 .* (9.5 <= t & t <= 12.5) - 350 .* (13.5 <= t & t <= 15.5);
    else
        % Többi 99 menet: véletlenszerű profilok (ugyanazzal a fizikával, mint a tanító)
        v0 = 2.0 + 20.0 * rand();
        y0 = [v0 / p.r; v0];
        
        mu_tipus = randi([0, 3]);
        mu_1 = 0.15 + 0.80 * rand();
        mu_2 = 0.15 + 0.80 * rand();
        t_valt = 3.0 + 9.0 * rand(); % 16 s-os menethez igazítva
        
        switch mu_tipus
            case 0
                mu_fun = @(t) mu_1 + 0 * t;
            case 1
                mu_fun = @(t) mu_1 .* (t < t_valt) + mu_2 .* (t >= t_valt);
            case 2
                mu_fun = @(t) mu_1 + (mu_2 - mu_1) .* (t / T_max);
            case 3
                mu_kozep = 0.25 + 0.60 * rand();
                mu_amp1  = 0.015 + 0.025 * rand();
                mu_amp2  = 0.005 + 0.015 * rand();
                f1       = 0.4 + 0.8 * rand();
                f2       = 1.2 + 1.8 * rand();
                mu_fun   = @(t) mu_kozep + mu_amp1 * sin(2 * pi * f1 * t) ...
                                         + mu_amp2 * cos(2 * pi * f2 * t);
        end
        
        T_tipus = randi([0, 3]);
        T_pos = 250 + 950 * rand();
        T_neg = -(200 + 850 * rand());
        
        switch T_tipus
            case 0
                t1 = 0.5 + 1.5 * rand();
                t2 = t1 + 2.0 + 3.0 * rand();
                t3 = t2 + 1.0 + 1.5 * rand();
                t4 = min(T_max - 0.5, t3 + 2.5 + 3.0 * rand());
                T_motor_fun = @(t) T_pos .* (t >= t1 & t <= t2) + T_neg .* (t >= t3 & t <= t4);
            case 1
                f_T   = 0.15 + 0.35 * rand();
                fazis = 2 * pi * rand();
                T_amp = 400 + 700 * rand();
                T_motor_fun = @(t) T_amp * sin(2 * pi * f_T * t + fazis) .* (t >= 0.5);
            case 2
                t1 = 3.5 + 4.0 * rand();
                t2 = t1 + 0.8 + 1.5 * rand();
                t3 = min(T_max - 0.5, t2 + 2.5 + 3.0 * rand());
                T_motor_fun = @(t) (T_pos * (t / t1)) .* (t <= t1) + T_neg .* (t >= t2 & t <= t3);
            case 3
                t1 = 0.4 + 1.0 * rand();
                t2 = t1 + 1.5 + 1.8 * rand();
                t3 = t2 + 0.5 + 0.8 * rand();
                t4 = t3 + 1.5 + 1.8 * rand();
                t5 = t4 + 0.5 + 0.8 * rand();
                t6 = t5 + 1.5 + 1.8 * rand();
                t7 = t6 + 0.5 + 0.8 * rand();
                t8 = min(T_max - 0.3, t7 + 1.5 + 1.8 * rand());
                T_motor_fun = @(t) T_pos .* (t >= t1 & t <= t2) + T_neg .* (t >= t3 & t <= t4) ...
                                 + (0.7 * T_pos) .* (t >= t5 & t <= t6) + (0.8 * T_neg) .* (t >= t7 & t <= t8);
        end
    end
    
    % 4. Differenciálegyenlet megoldása
    ode_ev = @(t, y) evWheelDynamics(t, y, T_motor_fun, mu_fun, p);
    [~, y_tiszta] = ode45(ode_ev, t_vec, y0);
    
    w_tiszta = y_tiszta(:, 1);
    v_tiszta = y_tiszta(:, 2);
    
    % Valós referencia-mennyiségek
    T_m_vec  = T_motor_fun(t_vec);
    mu_m_vec = mu_fun(t_vec);
    v_ker    = p.r * w_tiszta;
    lam_vec  = (v_ker - v_tiszta) ./ max(max(abs(v_ker), abs(v_tiszta)), 0.1);
    lam_vec  = max(min(lam_vec, 1.0), -1.0);
    
    Fx_vec    = p.Fz .* mu_m_vec .* (p.c1 * (1 - exp(-p.c2 * abs(lam_vec))) - p.c3 * abs(lam_vec)) .* sign(lam_vec);
    F_res     = p.c_aero * v_tiszta .* abs(v_tiszta) + p.f_roll * p.Fz * tanh(10 * v_tiszta);
    ax_tiszta = (Fx_vec - F_res) / p.m;
    
    if max(abs(Fx_vec)) > 15000 || any(isnan(Fx_vec)) || length(w_tiszta) ~= N_pont
        continue;
    end
    
    % 5. Szenzorzaj hozzáadása
    zaj_szorzo = 0.8 + 0.4 * rand();
    w_zajos  = w_tiszta + (0.10 * zaj_szorzo) * randn(size(w_tiszta));
    v_zajos  = v_tiszta + (0.05 * zaj_szorzo) * randn(size(v_tiszta));
    ax_zajos = ax_tiszta + (0.10 * zaj_szorzo) * randn(size(ax_tiszta));
    
    % 6. Menetenkénti deriválás és simítás (pontosan ugyanazzal az ablakkal!)
    dw_dt_m   = gradient(w_zajos, t_vec);
    w_sima_m  = smoothdata(w_zajos, 'gaussian', 9);
    v_sima_m  = smoothdata(v_zajos, 'gaussian', 9);
    ax_sima_m = smoothdata(ax_zajos, 'gaussian', 9); 
    vk_sima   = p.r * w_sima_m;
    lam_sima  = (vk_sima - v_sima_m) ./ max(max(abs(vk_sima), abs(v_sima_m)), 0.1);
    lam_sima  = max(min(lam_sima, 1.0), -1.0);
    
    % 7. Mentés a közös tömbökbe
    idx_start = (m_idx - 1) * N_pont + 1;
    idx_end   = m_idx * N_pont;
    
    T_all(idx_start:idx_end)        = T_m_vec;
    v_zajos_all(idx_start:idx_end)  = v_zajos;
    w_zajos_all(idx_start:idx_end)  = w_zajos;
    ax_zajos_all(idx_start:idx_end) = ax_zajos;
    ax_s_all(idx_start:idx_end)     = ax_sima_m;
    dw_dt_all(idx_start:idx_end)    = dw_dt_m;
    lambda_s_all(idx_start:idx_end) = lam_sima;
    Fx_valos_all(idx_start:idx_end) = Fx_vec;
    mu_valos_all(idx_start:idx_end) = mu_m_vec;
    menet_vege(idx_end)             = true;
    
    m_idx = m_idx + 1;
end

fprintf('Tesztadatok generálása kész (%.2f mp) | Összes tesztpont: %d\n', ...
        toc(gen_timer), N_osszes);

%% 3. TANÍTÁSI SKÁLÁZÁS ÁTVÉTELE ÉS MENTÉS
% FONTOS: A tanítóhalmazból mentett scales-t használjuk, nem számolunk újat!
train_scales = load('ev_train_dataset_1000.mat', 'scales');
scales = train_scales.scales;

save('ev_test_dataset.mat', 'p', 'scales', 'N_menetek', 'N_pont', 't_vec', ...
     'T_all', 'v_zajos_all', 'w_zajos_all', 'ax_zajos_all', 'ax_s_all', 'dw_dt_all', ...
     'lambda_s_all', 'Fx_valos_all', 'mu_valos_all', 'menet_vege');

fprintf('Tesztadatbázis elmentve: ev_test_dataset.mat\n');

%% Diffegyenlet
function dydt = evWheelDynamics(t, y, T_motor_fun, mu_fun, p)
    omega = y(1);
    v     = y(2);
    
    T_m = T_motor_fun(t);
    mu  = mu_fun(t);
    
    v_wheel = p.r * omega;
    lambda  = (v_wheel - v) / max([abs(v_wheel), abs(v), 0.1]);
    lambda  = max(min(lambda, 1.0), -1.0);
    
    Fx    = p.Fz * mu * (p.c1 * (1 - exp(-p.c2 * abs(lambda))) - p.c3 * abs(lambda)) * sign(lambda);
    F_res = p.c_aero * v .* abs(v) + p.f_roll * p.Fz * tanh(10 * v);
    
    domega_dt = (T_m - p.r * Fx) / p.Jw;
    dv_dt     = (Fx - F_res) / p.m;
    
    dydt = [domega_dt; dv_dt];
end