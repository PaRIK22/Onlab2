%% 1. SZIMULÁCIÓ EGYENLETBŐL

t = linspace(0, 25, 50)';
ode_func = @(t, x) [x(2); (1.5 - 0.05*t) * (1 - x(1)^2) * x(2) - x(1)];
%(a-a*x^2) * v
%(-b*t +  b*t*x^2 ) * v
[~, x_adat] = ode45(ode_func, t, [0.1; 0]);

x = x_adat(:, 1);   % Elmozdulás x(t)
v = x_adat(:, 2);   % Sebesség dx/dt

%% 2. Jacobi mátrix
J_a = -(1 - x.^2) .* v;    
J_b =  t .* (1 - x.^2) .* v;

% Jacobi
J_Sima = [J_a, J_b];
J_norm = [J_a / norm(J_a), J_b / norm(J_b)];

%% 3. SVD FELBONTÁS ÉS KONDÍCIÓSZÁM
[~, S_Sima, V_Sima] = svd(J_Sima);
s_Sima = diag(S_Sima);
cond_Sima = s_Sima(1) / s_Sima(2);

[~, S_norm, V_norm] = svd(J_norm);
s_norm = diag(S_norm);
cond_norm = s_norm(1) / s_norm(2);

%% 4. EREDMÉNYEK KIÍRÁSA
fprintf('=== SVD ÉS AZONOSÍTHATÓSÁGI VIZSGÁLAT ===\n');
fprintf('Sima szinguláris értékek:     sigma_1 = %.4f, sigma_2 = %.4f\n', s_Sima(1), s_Sima(2));
fprintf('Sima kondíciószám:            %.2f\n\n', cond_Sima);

fprintf('Normált szinguláris értékek: sigma_1 = %.4f, sigma_2 = %.4f\n', s_norm(1), s_norm(2));
fprintf('Normált kondíciószám:        %.2f\n\n', cond_norm);

disp(V_Sima);
