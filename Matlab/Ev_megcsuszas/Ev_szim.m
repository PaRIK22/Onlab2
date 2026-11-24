clear; clc; close all;

%% 1. EV FIZIKAI PARAMÉTEREI (Negyed)
m = 450;            % Negyedjármű tömege (1800 kg-os EV / 4 kerék) [kg]
Jw = 1.2;           % Kerék + hajtáslánc redukált tehetetlenségi nyomatéka [kg*m^2]
r = 0.32;           % Kerék sugara [m]
g = 9.81;           % Nehézségi gyorsulás [m/s^2]
Fz = m * g;         % Függőleges kerékterhelés [N]
c_aero = 0.35;      % Légellenállási együttható (1 kerék) [N*s^2/m^2]
f_roll = 0.012;     % Gördülési ellenállási tényező [-]

% Burckhardt gumiabroncs-modell paraméterek (általános személyautó)
c1 = 1.28;          % Tapadási csúcsérték-tényező
c2 = 23.99;         % Csúszási merevség (alakparaméter) - kis csúszásra nagyobb vonóerő
c3 = 0.52;          % Nagy csúszásnál fellépő esés- optimalis csuszasi pont

%% 2. IDŐABLAK, MOTORNYOMATÉK ÉS ÚTTAPADÁS PROFIL
T_max = 10;                         % Szimulációs idő [s]
N_data = 200;                       % Mintavételi pontok száma (20 Hz)
t_meres = linspace(0, T_max, N_data)';

% Motornyomaték profil [Nm]: 0-4s erőteljes gyorsítás, 4-6s gurulás, 6-10s regeneratív fékezés
T_motor_fun = @(t) 380 .* (1 <= t & t <= 4) - 260 .* (t >= 6 & t <= 10);

% Valós, időben változó út-abroncs tapadási együttható (szárazról nedves útra ér)
a_valos = 0.85;
b_valos = 0.04;
mu_fun = @(t) a_valos - b_valos * t;

%% 3. SZIMULÁCIÓ (ode45)
% Állapotvektor: y(1) = omega (kerék szögsebesség [rad/s]), y(2) = v (jármű sebesség [m/s])
% Kezdeti állapot: az autó 5 m/s (18 km/h) sebességgel halad, tiszta gördüléssel
v0 = 5.0;
y0 = [v0 / r; v0];

ode_ev = @(t, y) evWheelDynamics(t, y, T_motor_fun, mu_fun, m, Jw, r, Fz, c_aero, f_roll, c1, c2, c3);
[~, y_tiszta] = ode45(ode_ev, t_meres, y0);

omega_tiszta = y_tiszta(:, 1);
v_tiszta     = y_tiszta(:, 2);

% Szenzorzaj hozzáadása (kerékfordulatszám-jeladó és járműsebesség-becslés zaja)
rng(42);
omega_zajos = omega_tiszta + 0.15 * randn(size(omega_tiszta));
v_zajos     = v_tiszta     + 0.05 * randn(size(v_tiszta));

% Utólagos kiszámítás az ábrázoláshoz (csúszás, vonóerő, motornyomaték, tapadás)
T_vec  = T_motor_fun(t_meres);
mu_vec = mu_fun(t_meres);
v_ker  = r * omega_tiszta;
lambda_vec = (v_ker - v_tiszta) ./ max(max(v_ker, v_tiszta), 0.5);
Fx_vec = Fz .* mu_vec .* (c1 * (1 - exp(-c2 * abs(lambda_vec))) - c3 * abs(lambda_vec)) .* sign(lambda_vec);

%% 4. ÁBRÁZOLÁS
figure;
yyaxis left;
plot(t_meres, v_tiszta * 3.6, 'b-', 'LineWidth', 1.8); hold on;
plot(t_meres, v_zajos * 3.6, 'k.', 'MarkerSize', 5);
ylabel('Sebesség [km/h]');

yyaxis right;
plot(t_meres, lambda_vec * 100, 'm-', 'LineWidth', 1.6);
ylabel('Kerékcsúszás \lambda [%]');
title('1. Járműsebesség (mért vs. valós) és a kialakuló kerékcsúszás');
xlabel('Idő [s]');
legend('Valós sebesség (v)', 'Zajos szenzor (v_{zajos})', 'Kerékcsúszás (\lambda)', 'Location', 'best');
grid on;

% 2. Ábra: Motornyomaték (bemenet) és az úttapadás (keresett paraméter)
figure;
yyaxis left;
plot(t_meres, T_vec, 'k-', 'LineWidth', 1.8);
ylabel('Motornyomaték T_{motor} [Nm]');

yyaxis right;
plot(t_meres, mu_vec, 'g-', 'LineWidth', 2.2);
ylabel('Úttapadás \mu(t) [-]');
ylim([0.3 1.0]);
title('2. Gerjesztés (motornyomaték) és a rejtett úttapadás változása');
xlabel('Idő [s]');
legend('Motornyomaték T_{motor}(t)', 'Valós úttapadás \mu(t)', 'Location', 'best');
grid on;

%% LOKÁLIS DIFFERENCIÁLEGYENLET FÜGGVÉNY
function dydt = evWheelDynamics(t, y, T_motor_fun, mu_fun, m, Jw, r, Fz, c_aero, f_roll, c1, c2, c3)
    omega = y(1);
    v = y(2);
    
    T_m = T_motor_fun(t);
    mu  = mu_fun(t);
    
    % Kerékcsúszás
    v_wheel = r * omega;
    lambda  = (v_wheel - v) / max([abs(v_wheel), abs(v), 0.5]);
    
    % Burckhardt gumiabroncs vonó-/fékezőerő:
    % Fx = Fz*mu*(c1*(1-e^(-c2*|lambda|))-c3*|lambda|)
    Fx = Fz * mu * (c1 * (1 - exp(-c2 * abs(lambda))) - c3 * abs(lambda)) * sign(lambda);
    
    % Menetellenállások (légellenállás + gördülési ellenállás)
    F_res = c_aero * v^2 + f_roll * Fz * tanh(10 * v);
    
    % Mozgásegyenletek
    %omega' * J = T_m - r * F_x
    domega_dt = (T_m - r * Fx) / Jw;
    %v'*m = Fx - F_res
    dv_dt     = (Fx - F_res) / m;
    
    dydt = [domega_dt; dv_dt];
end