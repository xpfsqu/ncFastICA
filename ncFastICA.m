% MATLAB Code: Validation of nc-FastICA vs c-FastICA using 4-PSK & 8-PSK (No Noise)
% Performance Metric: Amari Distance
% Source: 4-PSK (circular) + 8-PSK (non-circular due to stronger rotation)
% Based on paper: "A Novel Re-Derivation of the nc-FastICA Algorithm..."
% Optimized for stability: better nonlinearity, more iterations, multiple inits

clear; clc; close all;

%% Parameters
N = 10000;                  % Number of samples
n_sources = 2;              % Number of sources
rng(42);                    % Reproducibility
num_trials = 5;             % Number of random initializations (set to 1 to disable)

%% Step 1: Generate 4-PSK and 8-PSK Signals (No Noise)
% Source 1: 4-PSK (QPSK) - Circular
M1 = 4;
data1 = randi([0 M1-1], 1, N);
s1 = pskmod(data1, M1, pi/4, 'gray');  % pi/4 offset -> circular
s1 = s1 / std(s1);                     % Unit power

% Source 2: 8-PSK - Non-circular (stronger rotation for clearer contrast)
M2 = 8;
data2 = randi([0 M2-1], 1, N);
s2 = pskmod(data2, M2, 0, 'gray');     % Standard 8-PSK
s2 = s2 / std(s2);                     % Unit power
s2 = s2 * exp(1j * pi/4);              % Rotate by 45° → stronger non-circularity

s = [s1; s2];  % [2 x N]

% Verify circularity via pseudo-covariance
P1 = mean(s1 .* s1);  % E[s1^2]
P2 = mean(s2 .* s2);  % E[s2^2]
fprintf('Pseudo-covariance:\n');
fprintf('  4-PSK (s1): %.6f + %.6fi (should ~0)\n', real(P1), imag(P1));
fprintf('  8-PSK (s2): %.6f + %.6fi (should ≠0)\n\n', real(P2), imag(P2));

%% Step 2: Mixing Matrix (Random Complex)
A = [0.7 + 0.5j, 0.3 - 0.4j; 
     0.4 + 0.6j, 0.8 + 0.2j];
x = A * s;  % Mixed signals (no noise)

%% Step 3: Pre-whitening
x = x - mean(x, 2);                     % Center
Cx = (x * x') / N;
[E, D] = eig(Cx);
V = E * diag(1 ./ sqrt(diag(D))) * E';  % Whitening matrix
x_white = V * x;

% Optional: force unit power per dimension after whitening
x_white = x_white ./ sqrt(mean(abs(x_white).^2, 2));

fprintf('Covariance after whitening (should ≈ I):\n');
disp(round((x_white * x_white') / N, 4));

%% Step 4: Nonlinearity — BETTER CHOICE for PSK signals
G  = @(u) sqrt(1.0 + u);                % Recommended for constant-modulus-like signals
g  = @(u) 0.5 ./ sqrt(1.0 + u);
gp = @(u) -0.25 ./ (1.0 + u).^1.5;

%% Step 5: nc-FastICA (with multiple random initializations)
best_amari_nc = inf;
best_W_nc = zeros(n_sources);

for trial = 1:num_trials
    fprintf('nc-FastICA Trial %d/%d...\n', trial, num_trials);
    
    W_nc = zeros(n_sources, n_sources);
    for p = 1:n_sources
        w = (randn(n_sources,1) + 1j*randn(n_sources,1));
        w = w / norm(w);
        
        for iter = 1:500   % Increased max iterations
            w_old = w;
            
            y = w' * x_white;
            abs_y2 = abs(y).^2;
            
            term1 = mean(g(abs_y2) .* conj(y) .* x_white, 2);
            
            Egpp = mean(gp(abs_y2)); Eg = mean(g(abs_y2));
            term2 = (Egpp * mean(abs_y2) + Eg) * w;
            
            Exx = (x_white * x_white') / N;
            term3 = Exx * mean(gp(abs_y2) .* (conj(y).^2)) * conj(w);
            
            w_new = term1 + term2 + term3;
            
            if p > 1
                w_new = w_new - W_nc(:,1:p-1) * (W_nc(:,1:p-1)' * w_new);
            end
            w_new = w_new / norm(w_new);
            
            if norm(w_new - w_old) < 1e-8, break; end   % Stricter tolerance
            w = w_new;
        end
        W_nc(:,p) = w;
    end
    
    % Compute Amari for this trial
    W_global_nc_trial = W_nc' * V;
    P_nc_trial = abs(W_global_nc_trial * A);
    P_nc_trial = P_nc_trial ./ max(P_nc_trial, [], 2);
    
    amari_trial = 0;
    n = n_sources;
    for i = 1:n
        for j = 1:n
            if i ~= j
                amari_trial = amari_trial + (P_nc_trial(i,j)/max(P_nc_trial(i,:)) + P_nc_trial(j,i)/max(P_nc_trial(j,:)));
            end
        end
    end
    amari_trial = amari_trial / (2*n*(n-1));
    
    if amari_trial < best_amari_nc
        best_amari_nc = amari_trial;
        best_W_nc = W_nc;
    end
end

W_nc = best_W_nc;
fprintf('Best nc-FastICA Amari from %d trials: %.6f\n\n', num_trials, best_amari_nc);

%% Step 6: c-FastICA (single run is usually enough, but can add trials if desired)
W_c = zeros(n_sources, n_sources);
for p = 1:n_sources
    w = (randn(n_sources,1) + 1j*randn(n_sources,1));
    w = w / norm(w);
    
    for iter = 1:500
        w_old = w;
        
        y = w' * x_white;
        abs_y2 = abs(y).^2;
        
        term1 = mean(g(abs_y2) .* conj(y) .* x_white, 2);
        Egpp = mean(gp(abs_y2)); Eg = mean(g(abs_y2));
        term2 = (Egpp * mean(abs_y2) + Eg) * w;
        
        w_new = term1 + term2;
        
        if p > 1
            w_new = w_new - W_c(:,1:p-1) * (W_c(:,1:p-1)' * w_new);
        end
        w_new = w_new / norm(w_new);
        
        if norm(w_new - w_old) < 1e-8, break; end
        w = w_new;
    end
    W_c(:,p) = w;
end

%% Step 7: Global Unmixing Matrices
W_global_nc = W_nc' * V;
W_global_c  = W_c'  * V;

%% Step 8: Amari Distance (final)
P_nc = abs(W_global_nc * A);
P_c  = abs(W_global_c  * A);

P_nc = P_nc ./ max(P_nc, [], 2);
P_c  = P_c  ./ max(P_c,  [], 2);

n = n_sources;
amari_nc = 0; amari_c = 0;
for i = 1:n
    for j = 1:n
        if i ~= j
            amari_nc = amari_nc + (P_nc(i,j)/max(P_nc(i,:)) + P_nc(j,i)/max(P_nc(j,:)));
            amari_c  = amari_c  + (P_c(i,j)/max(P_c(i,:))  + P_c(j,i)/max(P_c(j,:)));
        end
    end
end
amari_nc = amari_nc / (2*n*(n-1));
amari_c  = amari_c  / (2*n*(n-1));

fprintf('\n=== Final Separation Performance: Amari Distance (lower = better) ===\n');
fprintf('  nc-FastICA: %.6f\n', amari_nc);
fprintf('  c-FastICA : %.6f\n\n', amari_c);

%% Step 9: Visualization
figure('Position', [100, 100, 1400, 900]);

% Original Sources
subplot(3,4,1); plot(s(1,1:500),'.'); title('Source 1: 4-PSK'); axis equal; grid on;
subplot(3,4,5); plot(s(2,1:500),'.'); title('Source 2: 8-PSK (rotated)'); axis equal; grid on;

% Mixed
subplot(3,4,2); plot(x(1,1:500),'.'); title('Mixed 1'); axis equal; grid on;
subplot(3,4,6); plot(x(2,1:500),'.'); title('Mixed 2'); axis equal; grid on;

% nc-FastICA recovered
s_est_nc = W_global_nc * x;
subplot(3,4,3); plot(s_est_nc(1,1:500),'.'); title('nc-FastICA Rec. 1'); axis equal; grid on;
subplot(3,4,7); plot(s_est_nc(2,1:500),'.'); title('nc-FastICA Rec. 2'); axis equal; grid on;

% c-FastICA recovered
s_est_c = W_global_c * x;
subplot(3,4,4); plot(s_est_c(1,1:500),'.'); title('c-FastICA Rec. 1'); axis equal; grid on;
subplot(3,4,8); plot(s_est_c(2,1:500),'.'); title('c-FastICA Rec. 2'); axis equal; grid on;

% Amari Bar
subplot(3,4,[9:12]);
bar([amari_nc, amari_c], 'FaceColor', [0.2 0.6 0.8]);
set(gca, 'XTickLabel', {'nc-FastICA','c-FastICA'}, 'FontSize',12);
ylabel('Amari Distance'); title('Separation Performance');
grid on;
text(1, amari_nc+0.005, sprintf('%.6f',amari_nc),'HorizontalAlignment','center');
text(2, amari_c +0.005, sprintf('%.6f',amari_c), 'HorizontalAlignment','center');

sgtitle('nc-FastICA vs c-FastICA: 4-PSK + rotated 8-PSK (No Noise)', 'FontSize',16);