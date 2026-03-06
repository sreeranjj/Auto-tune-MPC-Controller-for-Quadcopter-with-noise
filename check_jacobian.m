% This script tests the accuracy of different Jacobian approximation methods
% by comparing their predictions against actual controller output changes

clc;
clear all;
close all;

addpath('Common\');
addpath('mex\');

%% Set up test parameters
% Physical parameters
m = 4.34;
J = diag([0.0820, 0.0845, 0.1377]);
dt = 0.01;

% Controller gains
struct_gain = struct();
struct_gain.K1 = diag([2, 5, 5, 1]);
struct_gain.K2 = diag([1, 1]);
struct_gain.Beta_OuterLoop = diag([15, 15]);
struct_gain.Beta_InnerLoop = diag([11, 5, 5, 2]);

% Flatten gain structure to vector
k_vec = [
    diag(struct_gain.K1);
    diag(struct_gain.K2);
    diag(struct_gain.Beta_OuterLoop);
    diag(struct_gain.Beta_InnerLoop)
];

% Generate test state
p = [1.0; 2.0; 3.0];      % Position
v = [0.1; 0.2; 0.3];      % Velocity
omega = [0.01; 0.02; 0.03]; % Angular velocity
R = eye(3);               % Identity rotation matrix
X = [p; v; omega; reshape(R, 9, 1)];

% Generate desired state
desired.x = [1.5; 2.5; 3.5];  % Desired position
desired.v = [0; 0; 0];        % Desired velocity

% Initialize controller state
controller_state = initialize_controller_state(m, J, struct_gain);

% Get baseline control input
[u_base, ~] = smc_controller_casadi(desired, X, controller_state, dt, m, J, struct_gain);

fprintf('Baseline control input:\n');
fprintf('Thrust: %.6f\n', u_base(1));
fprintf('Moments: [%.6f, %.6f, %.6f]\n\n', u_base(2), u_base(3), u_base(4));

%% Test 1: Verify dh/dtheta using finite differences
fprintf('===== Testing dh/dtheta sensitivity =====\n');

% Perturbation size
eps = 1e-5;

% Compute Jacobian using finite differences
dhdtheta_fd = zeros(4, length(k_vec));

% Loop through each parameter
for i = 1:length(k_vec)
    % Perturb one parameter
    k_vec_perturbed = k_vec;
    k_vec_perturbed(i) = k_vec(i) + eps;
    
    % Update struct_gain
    struct_gain_perturbed = struct_gain;
    if i <= 4
        struct_gain_perturbed.K1(i,i) = k_vec_perturbed(i);
    elseif i <= 6
        struct_gain_perturbed.K2(i-4,i-4) = k_vec_perturbed(i);
    elseif i <= 8
        struct_gain_perturbed.Beta_OuterLoop(i-6,i-6) = k_vec_perturbed(i);
    else
        struct_gain_perturbed.Beta_InnerLoop(i-8,i-8) = k_vec_perturbed(i);
    end
    
    % Get perturbed control
    [u_perturbed, ~] = smc_controller_casadi(desired, X, controller_state, dt, m, J, struct_gain_perturbed);
    
    % Compute sensitivity
    dhdtheta_fd(:,i) = (u_perturbed - u_base) / eps;
end

% Get analytical Jacobian
try
    dhdtheta_analytical = full(grad_h_theta_fcn(X, [desired.x; desired.v], k_vec, m, J));
    
    % Compare results
    fprintf('Jacobian comparison (dh/dtheta) for selected elements:\n');
    for i = 1:4  % Control dimension
        for j = [1, 5, 7, 9]  % Selected parameters
            fprintf('dh%d/dtheta%d: Analytical = %.6f, Finite Diff = %.6f, Rel Error = %.2f%%\n', ...
                i, j, dhdtheta_analytical(i,j), dhdtheta_fd(i,j), ...
                100*abs(dhdtheta_analytical(i,j) - dhdtheta_fd(i,j))/max(1e-10, abs(dhdtheta_fd(i,j))));
        end
        fprintf('\n');
    end
catch ME
    fprintf('Error computing analytical Jacobian: %s\n', ME.message);
    dhdtheta_analytical = zeros(size(dhdtheta_fd));
end

%% Test 2: Test sensitivity propagation
fprintf('===== Testing sensitivity propagation =====\n');

% Initialize sensitivity matrix (identity perturbation)
dxdtheta_current = zeros(18, length(k_vec));

% Compute sensitivities using different methods
try
    % Method 1: Using analytical Jacobians 
    [dxdtheta_next_analytical, ~] = sensitivityComputation(dxdtheta_current, X, u_base, [desired.x; desired.v], struct('dt', dt, 'm', m, 'J', J), k_vec);
    
    % Method 2: Using finite difference approach
    [dxdtheta_next_fd, ~] = sensitivityComputation_finite_diff(dxdtheta_current, X, u_base, desired, struct('dt', dt, 'm', m, 'J', J), k_vec);
    
    % Compare only non-zero elements for clarity
    compare_idx = find(abs(dxdtheta_next_fd) > 1e-6);
    if ~isempty(compare_idx)
        fprintf('Comparing non-zero sensitivity elements:\n');
        for idx = compare_idx(:)'
            [row, col] = ind2sub(size(dxdtheta_next_fd), idx);
            fprintf('dx%d/dtheta%d: Analytical = %.6e, Finite Diff = %.6e, Rel Error = %.2f%%\n', ...
                row, col, dxdtheta_next_analytical(row,col), dxdtheta_next_fd(row,col), ...
                100*abs(dxdtheta_next_analytical(row,col) - dxdtheta_next_fd(row,col))/max(1e-10, abs(dxdtheta_next_fd(row,col))));
        end
    else
        fprintf('No significant non-zero sensitivity elements found for comparison.\n');
    end
catch ME
    fprintf('Error in sensitivity comparison: %s\n', ME.message);
end

%% Test 3: Verify gradient directions
fprintf('\n===== Testing gradient directions =====\n');

% Define a small loss function (e.g., error in z-position)
position_error = X(1:3) - desired.x;
loss = norm(position_error)^2;

% Compute loss gradient using both methods
dLdtheta_analytical = zeros(1, length(k_vec));
dLdtheta_fd = zeros(1, length(k_vec));

% Use the sensitivity matrices if available
if exist('dxdtheta_next_analytical', 'var') && exist('dxdtheta_next_fd', 'var')
    % Extract position sensitivity portion (first 3 rows)
    dx_pos_dtheta_analytical = dxdtheta_next_analytical(1:3,:);
    dx_pos_dtheta_fd = dxdtheta_next_fd(1:3,:);
    
    % Compute gradient using chain rule: dL/dtheta = dL/dx * dx/dtheta
    dLdx = 2 * position_error';  % Gradient of squared error
    dLdtheta_analytical = dLdx * dx_pos_dtheta_analytical;
    dLdtheta_fd = dLdx * dx_pos_dtheta_fd;
    
    % Compare gradient directions (cosine similarity)
    norm_analytical = norm(dLdtheta_analytical);
    norm_fd = norm(dLdtheta_fd);
    
    if norm_analytical > 1e-10 && norm_fd > 1e-10
        cosine_similarity = dot(dLdtheta_analytical, dLdtheta_fd) / (norm_analytical * norm_fd);
        angle_deg = acosd(cosine_similarity);
        
        fprintf('Gradient direction comparison:\n');
        fprintf('Cosine similarity: %.4f (angle = %.2f degrees)\n', cosine_similarity, angle_deg);
        
        % Detailed comparison of largest gradient components
        [~, idx_analytical] = sort(abs(dLdtheta_analytical), 'descend');
        [~, idx_fd] = sort(abs(dLdtheta_fd), 'descend');
        
        fprintf('\nTop 5 parameters by gradient magnitude:\n');
        fprintf('Analytical: %s\n', mat2str(idx_analytical(1:min(5,end))));
        fprintf('Finite Diff: %s\n', mat2str(idx_fd(1:min(5,end))));
    else
        fprintf('Gradient magnitudes too small for meaningful comparison.\n');
    end
else
    fprintf('Sensitivity matrices not available for gradient comparison.\n');
end

%% Helper function
function controller_state = initialize_controller_state(m, J, struct_gain)
    % Initialize controller state structure for SMC controller
    controller_state = struct();
    
    % Dirty derivative filters
    controller_state.dyidt = struct('tau', 0.0125, 'order', 1, 'x_d1', [], 'dxdt', []);
    controller_state.dyidt2 = struct('tau', 0.025, 'order', 2, 'x_d1', [], 'dxdt', []);
    controller_state.dyodt = struct('tau', 0.025, 'order', 1, 'x_d1', [], 'dxdt', []);
    controller_state.dyodt2 = struct('tau', 0.05, 'order', 2, 'x_d1', [], 'dxdt', []);
    
    % Previous thrust
    controller_state.u1_d1 = 0;
    
    % Previous control input (for fallback)
    controller_state.prev_u = [m*9.81; 0; 0; 0];  % Default control - hover
    
    % Physical parameters
    controller_state.g = 9.81;
    controller_state.mass = m;
    controller_state.I = J;
    
    % Control gains
    controller_state.K1 = struct_gain.K1;
    controller_state.K2 = struct_gain.K2;
    controller_state.Beta_OuterLoop = struct_gain.Beta_OuterLoop;
    controller_state.Beta_InnerLoop = struct_gain.Beta_InnerLoop;
end