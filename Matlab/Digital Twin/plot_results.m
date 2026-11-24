clear; close all;

%% 1. ADATOK ÉS EREDMÉNYEK BETÖLTÉSE
load('meresi_adatok.mat');
load('twin_eredmenyek.mat');

%% 2. HIBASZÁMÍTÁS
abs_hiba = abs(mu_becsult_history - mu_valos_ablak);
rel_hiba_szazalek = (abs_hiba ./ mu_valos_ablak) * 100;
mean_hiba = mean(rel_hiba_szazalek);

%% 3. ÁBRÁZOLÁS
figure('Name', 'Digitális Iker Kiértékelés');

%Valós vs. Becsült paraméterkúszás
plot(t_meres, mu_valos, 'b-', 'LineWidth', 2); hold on;
plot(t_ablak_kozep, mu_valos_ablak, 'bo', 'MarkerSize', 5);
plot(t_ablak_kozep, mu_becsult_history, 'ro-', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
title('Paraméterkövetés');
xlabel('Idő [s]'); 
ylabel('\mu érték');
legend('Valós \mu(t) profil', 'Ablakok valós átlaga', 'PINN becslés', 'Location', 'northeast');
grid on;
