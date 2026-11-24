lambda = linspace(0, 1, 500); % Csúszás 0%-tól 100%-ig
c1 = 1.28; c2 = 23.99; c3 = 0.52;
Fz = 450 * 9.81;

% Normalizált tapadási görbe (mu = 1 mellett)
mu_gorbe = c1 * (1 - exp(-c2 * lambda)) - c3 * lambda;

figure('Name', 'Burckhardt gumiabroncs karakterisztika');
plot(lambda * 100, Fz * 0.85 * mu_gorbe, 'b-', 'LineWidth', 2); hold on;
plot(lambda * 100, Fz * 0.45 * mu_gorbe, 'g--', 'LineWidth', 2);
plot(lambda * 100, Fz * 0.15 * mu_gorbe, 'r:', 'LineWidth', 2);
xline(1.35, 'k--', 'Szimulációnk max. csúszása (1.35%)');
title('Burckhardt gumiabroncs-modell: Vonóerő a kerékcsúszás függvényében');
xlabel('Kerékcsúszás \lambda [%]'); ylabel('Hosszirányú vonóerő F_x [N]');
legend('Száraz út (\mu = 0.85)', 'Nedves út (\mu = 0.45)', 'Jeges út (\mu = 0.15)', 'Location', 'best');
grid on;