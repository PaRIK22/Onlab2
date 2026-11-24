clear; clc; close all;

%% 1. IDŐTARTOMÁNY ÉS KÚSZÓ PARAMÉTERPROFIL
T_max = 60;
N_data = 4800; % 80 Hz mintavételezés
t_meres = linspace(0, T_max, N_data)';

% Időfüggő csillapítási profil: gyári érték (1.5) -> lineáris kúszás -> új állandó (0.6)
mu_profil = @(t) 1.50 .* (t < 15) + (1.50 - 0.03 .* (t - 15)) .* (t >= 15 & t <= 45) + 0.60 .* (t > 45);

%% 2. ODE SZIMULÁCIÓ ÉS ZAJGENERÁLÁS
%x'' = mu(t)*(1-x^2)*x'-x
%x(1) = x, x(2) = x'
ode_func = @(t, x) [x(2); mu_profil(t) * (1 - x(1)^2) * x(2) - x(1)];
opts = odeset('RelTol', 1e-8, 'AbsTol', 1e-10);
[~, x_adat] = ode45(ode_func, t_meres, [0.1; 0], opts); 

x_tiszta = x_adat(:, 1);
mu_valos = mu_profil(t_meres);

zaj_szint = 0.001; 
rng(42); % Fix a reprodukálhatósághoz
x_zajos = x_tiszta + zaj_szint * randn(size(x_tiszta));

plot(x_zajos);
figure;
plot(mu_valos);

%% 3. MENTÉS
output_dir = fullfile(fileparts(mfilename('fullpath')), 'Generated_data');
save(fullfile(output_dir, 'meresi_adatok.mat'), 't_meres', 'x_tiszta', 'x_zajos', 'mu_valos', 'zaj_szint', 'T_max');

% Measurements/ElsoFeladat50Hz/pre_gwySampFull.dat