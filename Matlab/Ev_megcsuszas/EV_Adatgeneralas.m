clear; clc; close all;

%% 1. EV FIZIKAI PARAMÉTEREI (Negyedjármű)
p.m = 450;    % Negyedjármű tömege [kg]
p.Jw = 1.2;    % Kerék + hajtáslánc tehetetlenségi nyomatéka [kg*m^2]
p.r = 0.32;    % Kerék sugara [m]
p.g = 9.81;    % Nehézségi gyorsulás [m/s^2]
p.Fz = p.m * p.g;    % Függőleges kerékterhelés [N]
p.c_aero = 0.35;     % Légellenállási együttható [N*s^2/m^2]
p.f_roll = 0.012;    % Gördülési ellenállási tényező [-]

% Burckhardt gumiabroncs-modell paraméterek
p.c1 = 1.28;
p.c2 = 23.99;
p.c3 = 0.52;

%% 2. ADATBÁZIS BEÁLLÍTÁSOK
N_menetek = 1000;   % Tanító menetek száma (100 menet x 240 pont = 24 000 pont)
T_max = 12; % Egy menet hossza [s]
fs = 20; % Mintavételi frekvencia [Hz]
N_pont = T_max * fs;  % 240 pont / menet
t_vec = linspace(0, T_max, N_pont)';

rng(42); % Reprodukálhatóság (később kikommentezhető)

% Előallokálás a gyorsasághoz
N_osszes = N_menetek * N_pont;
T_all = zeros(N_osszes, 1);
v_zajos_all = zeros(N_osszes, 1);
w_zajos_all = zeros(N_osszes, 1);
ax_zajos_all = zeros(N_osszes, 1);
ax_s_all = zeros(N_osszes, 1); 
dw_dt_all = zeros(N_osszes, 1);
lambda_s_all = zeros(N_osszes, 1);
Fx_valos_all = zeros(N_osszes, 1);
mu_valos_all = zeros(N_osszes, 1);
menet_vege = false(N_osszes, 1); % Jelöli a menethatárokat

fprintf('=== %d VÁLTOZATOS EV MENET GENERÁLÁSA ===\n', N_menetek);
gen_timer = tic;

m_idx = 1;
while m_idx <= N_menetek
    % 1. Véletlen kezdőértékek v, omega
    v0 = 2.0 + 20.0 * rand();
    y0 = [v0 / p.r; v0];
    
    % 2. Változatos úttapadás profil kiválasztása (4 típus)
    mu_tipus = randi([0, 3]);
    mu_1 = 0.15 + 0.80 * rand(); % [0.15 .. 0.95]
    mu_2 = 0.15 + 0.80 * rand();
    t_valt = 3.0 + 6.0 * rand(); % Váltás ideje [3 .. 9 s]
    
    switch mu_tipus
        case 0 % Konstans útfelület
            mu_fun = @(t) mu_1 + 0 * t;
        case 1 % Hirtelen útfelület-váltás (pl. száraz -> jég vagy fordítva)
            mu_fun = @(t) mu_1 .* (t < t_valt) + mu_2 .* (t >= t_valt);
        case 2 % Fokozatos (rámpás) átmenet
            mu_fun = @(t) mu_1 + (mu_2 - mu_1) .* (t / T_max);
        case 3 % Foltos / hullámzó útfelület
            mu_kozep = 0.25 + 0.60 * rand();
            mu_amp1  = 0.015 + 0.025 * rand();      % Fő mikro-kilengés [0.015 .. 0.04]
            mu_amp2  = 0.005 + 0.015 * rand();      % Másodlagos finom egyenetlenség
            f1       = 0.4 + 0.8 * rand();          % Gyorsabb változás [0.4 .. 1.2 Hz]
            f2       = 1.2 + 1.8 * rand();          % Magasabb frekvenciás érdesség
            mu_fun   = @(t) mu_kozep + mu_amp1 * sin(2 * pi * f1 * t) ...
                                     + mu_amp2 * cos(2 * pi * f2 * t);
    end
    
    % 3. Változatos motornyomaték profil kiválasztása (4 típus)
    T_tipus  = randi([0, 3]);
    T_pos = 250 + 950 * rand();    % Gyorsító nyomaték [250 .. 1200 Nm]
    T_neg = -(200 + 850 * rand()); % Fékező nyomaték [-200 .. -1050 Nm]
    
    switch T_tipus
        case 0 % Klasszikus lépcsős gyorsítás - gurulás - fékezés
            t1 = 0.5 + 1.5 * rand();
            t2 = t1 + 2.0 + 2.5 * rand();
            t3 = t2 + 1.0 + 1.5 * rand();
            t4 = min(T_max - 0.5, t3 + 2.0 + 2.5 * rand());
            T_motor_fun = @(t) T_pos .* (t >= t1 & t <= t2) + T_neg .* (t >= t3 & t <= t4);
            
        case 1 % Szinuszos / dinamikus pedálkezelés
            f_T   = 0.15 + 0.35 * rand();
            fazis = 2 * pi * rand();
            T_amp = 400 + 700 * rand();
            T_motor_fun = @(t) T_amp * sin(2 * pi * f_T * t + fazis) .* (t >= 0.5);
            
        case 2 % Rámpás felfutású gyorsítás -> gurulas -> fekezes -> gurulas
            t1 = 3.0 + 3.5 * rand();                         % Rámpa vége [3.0 .. 6.5 s]
            t2 = t1 + 0.8 + 1.5 * rand();                    % Fékezés kezdete (gurulás után)
            t3 = min(T_max - 0.5, t2 + 2.0 + 2.5 * rand());  % Fékezés vége
            T_motor_fun = @(t) (T_pos * (t / t1)) .* (t <= t1) + T_neg .* (t >= t2 & t <= t3);
            
        case 3 % Dupla impulzusos ciklus
            t1 = 0.4 + 1.0 * rand();                         % 1. gyorsítás kezdete
            t2 = t1 + 1.5 + 1.5 * rand();                    % 1. gyorsítás vége
            t3 = t2 + 0.5 + 0.8 * rand();                    % 1. fékezés kezdete
            t4 = t3 + 1.2 + 1.3 * rand();                    % 1. fékezés vége
            t5 = t4 + 0.5 + 0.8 * rand();                    % 2. gyorsítás kezdete
            t6 = t5 + 1.2 + 1.5 * rand();                    % 2. gyorsítás vége
            t7 = t6 + 0.5 + 0.8 * rand();                    % 2. fékezés kezdete
            t8 = min(T_max - 0.3, t7 + 1.2 + 1.5 * rand());  % 2. fékezés vége
            
            T_motor_fun = @(t) T_pos .* (t >= t1 & t <= t2) + T_neg .* (t >= t3 & t <= t4) + (0.7 * T_pos) .* (t >= t5 & t <= t6) + (0.8 * T_neg) .* (t >= t7 & t <= t8);
    end
    % 4. Differenciálegyenlet megoldása (beépített fizikai korlátokkal)
    ode_ev = @(t, y) evWheelDynamics(t, y, T_motor_fun, mu_fun, p);
    [~, y_tiszta] = ode45(ode_ev, t_vec, y0);
    
    w_tiszta = y_tiszta(:, 1);
    v_tiszta = y_tiszta(:, 2);
    
    % Valós referencia-mennyiségek
    T_m_vec = T_motor_fun(t_vec);
    mu_m_vec = mu_fun(t_vec);
    v_ker = p.r * w_tiszta;
    lam_vec = (v_ker - v_tiszta) ./ max(max(abs(v_ker), abs(v_tiszta)), 0.1);
    lam_vec = max(min(lam_vec, 1.0), -1.0); % Fizikai korlát [-1, +1]
    
    Fx_vec = p.Fz .* mu_m_vec .* (p.c1 * (1 - exp(-p.c2 * abs(lam_vec))) - p.c3 * abs(lam_vec)) .* sign(lam_vec);
    F_res = p.c_aero * v_tiszta .* abs(v_tiszta) + p.f_roll * p.Fz * tanh(10 * v_tiszta);
    ax_tiszta = (Fx_vec - F_res) / p.m;
    
    % Biztonsági ellenőrzés: ha numerikusan instabil a menet, eldobjuk és újrageneráljuk
    if max(abs(Fx_vec)) > 15000 || any(isnan(Fx_vec)) || length(w_tiszta) ~= N_pont
        continue;
    end
    
    % 5. Szenzorzaj hozzáadása (menetenként változó zajintenzitással is)
    zaj_szorzo = 0.8 + 0.4 * rand(); % 0.8-1.2
    w_zajos = w_tiszta + (0.10 * zaj_szorzo) * randn(size(w_tiszta));
    v_zajos = v_tiszta + (0.05 * zaj_szorzo) * randn(size(v_tiszta));
    ax_zajos = ax_tiszta + (0.10 * zaj_szorzo) * randn(size(ax_tiszta));
    
    % 6. MENETENKÉNTI deriválás és simítás
    dw_dt_m  = gradient(w_zajos, t_vec);
    w_sima_m = smoothdata(w_zajos, 'gaussian', 9); % Nem kauzális -> generált adatoknál számít?
    v_sima_m = smoothdata(v_zajos, 'gaussian', 9);
    ax_sima_m = smoothdata(ax_zajos, 'gaussian', 9); 
    vk_sima = p.r * w_sima_m;
    lam_sima = (vk_sima - v_sima_m) ./ max(max(abs(vk_sima), abs(v_sima_m)), 0.1);
    lam_sima = max(min(lam_sima, 1.0), -1.0); % Fizikai korlát [-1, +1]
    
    % 7. Mentés a közös tömbökbe
    idx_start = (m_idx - 1) * N_pont + 1;
    idx_end   = m_idx * N_pont;
    
    T_all(idx_start:idx_end) = T_m_vec;
    v_zajos_all(idx_start:idx_end)  = v_zajos;
    w_zajos_all(idx_start:idx_end)  = w_zajos;
    ax_zajos_all(idx_start:idx_end) = ax_zajos;
    ax_s_all(idx_start:idx_end) = ax_sima_m;
    dw_dt_all(idx_start:idx_end) = dw_dt_m;
    lambda_s_all(idx_start:idx_end) = lam_sima;
    Fx_valos_all(idx_start:idx_end) = Fx_vec;
    mu_valos_all(idx_start:idx_end) = mu_m_vec;
    menet_vege(idx_end) = true;
    
    m_idx = m_idx + 1;
end

fprintf('Generálás kész (%.2f mp) | Összes tanítópont: %d | Max |Fx|: %.1f N\n', ...
        toc(gen_timer), N_osszes, max(abs(Fx_valos_all)));

%% 3. DINAMIKUS SKÁLÁZÁSI TÉNYEZŐK ÉS MENTÉS
scales.T      = max(abs(T_all));
scales.v      = max(abs(v_zajos_all));
scales.omega  = max(abs(w_zajos_all));
scales.lambda = max(abs(lambda_s_all));
scales.ax     = max(abs(ax_s_all));
scales.Fx     = max(abs(p.m * ax_zajos_all));

save('ev_train_dataset_1000.mat', 'p', 'scales', 'N_menetek', 'N_pont', 't_vec', ...
     'T_all', 'v_zajos_all', 'w_zajos_all', 'ax_zajos_all', 'ax_s_all', 'dw_dt_all', ...
     'lambda_s_all', 'Fx_valos_all', 'mu_valos_all', 'menet_vege');

fprintf('Adatbázis elmentve: ev_train_dataset.mat\n');

%% 4. GYORS ELLENŐRZŐ ÁBRA (Első 4 menet áttekintése)
figure('Name', 'Generált tanító menetek mintája');
for k = 1:4
    idx = (k-1)*N_pont + 1 : k*N_pont;
    subplot(2, 2, k);
    yyaxis left;
    plot(t_vec, Fx_valos_all(idx), 'b-', 'LineWidth', 1.5);
    ylabel('F_x [N]');
    yyaxis right;
    plot(t_vec, mu_valos_all(idx), 'r--', 'LineWidth', 1.5);
    ylim([0, 1.1]); ylabel('\mu [-]');
    title(sprintf('%d. menet (v_0 = %.1f m/s)', k, v_zajos_all(idx(1))));
    xlabel('Idő [s]'); grid on;
end

%% Diffegyenlet
function dydt = evWheelDynamics(t, y, T_motor_fun, mu_fun, p)
    omega = y(1);
    v = y(2);
    
    T_m = T_motor_fun(t);
    mu = mu_fun(t);
    
    v_wheel = p.r * omega;
    lambda = (v_wheel - v) / max([abs(v_wheel), abs(v), 0.1]);
    lambda = max(min(lambda, 1.0), -1.0);
    
    Fx = p.Fz * mu * (p.c1 * (1 - exp(-p.c2 * abs(lambda))) - p.c3 * abs(lambda)) * sign(lambda);
    F_res = p.c_aero * v .* abs(v) + p.f_roll * p.Fz * tanh(10 * v);
    
    domega_dt = (T_m - p.r * Fx) / p.Jw;
    dv_dt = (Fx - F_res) / p.m;
    
    dydt = [domega_dt; dv_dt];
end