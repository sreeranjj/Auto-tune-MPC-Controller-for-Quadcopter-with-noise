%% SMC Controller Gain Optimization - Improved Version
% This script optimizes the gains for the SMC controller with improved stability
% and robustness measures.

clear;
clc;
close all;

disp('==================================================');
disp('Quadrotor SMC Controller Gain Optimization');
disp('==================================================');

% Add required paths
addpath('Common\');

%% Optimization Parameters
% Define initial gains (starting point for optimization)
% Using more conservative values as starting points
initial_gains = [
    2.0;   % K1_z (altitude)
    5;   % K1_phi (roll) - reduced from 5.0
    5;   % K1_theta (pitch) - reduced from 5.0
    1;   % K1_psi (yaw) - reduced from 1.0
    1;   % K2_x (x position) - reduced from 1.0
    1;   % K2_y (y position) - reduced from 1.0
    11;   % Beta_z (altitude switching) - reduced from 11.0
    5;   % Beta_phi (roll switching) - reduced from 5.0
    5;   % Beta_theta (pitch switching) - reduced from 5.0
    2;   % Beta_psi (yaw switching) - reduced from 2.0
    15.0;   % Beta_x (x position switching) - reduced from 15.0
    15.0    % Beta_y (y position switching) - reduced from 15.0
];

initial_gains = initial_gains*0.8;


% Define tighter lower and upper bounds for the gains
lb = [0.1; 0.1; 0.1; 0.1; 0.1; 0.1; 0.5; 0.5; 0.5; 0.5; 0.5; 0.5];        % Lower bounds
ub = [5; 10; 10; 3.0; 3.0; 3.0; 20.0; 10.0; 10.0; 5.0; 30.0; 30.0];   % Much lower upper bounds for stability

% Define optimization options
options = optimoptions('fmincon', ...
                      'Display', 'iter', ...
                      'MaxFunctionEvaluations', 600, ...
                      'MaxIterations', 40, ...
                      'OptimalityTolerance', 1e-3, ...
                      'StepTolerance', 1e-3);

% Define cost function weights - more emphasis on stability
weights = struct();
weights.position = 150;     % Position tracking error weight
weights.control = 0.01;     % Control effort weight - increased from 0.01
weights.smoothness = 0.01;  % Control smoothness weight - increased from 0.1
weights.completion = 0.01;  % Simulation completion weight - increased from 1.0
weights.attitude = 1;    % Attitude tracking weight

% Define control limits for saturation
control_limits = [50; 5; 5; 5]; % [thrust; roll_moment; pitch_moment; yaw_moment]

% Use a flag to select which trajectory generator to use
% 0 = standard trajectory, 1 = simple trajectory
use_simple_trajectory = 0;

%% Initial Evaluation
disp('Evaluating performance with initial gains...');
try
    [cost_initial, metrics_initial] = evaluate_controller(initial_gains, weights, control_limits, true, use_simple_trajectory);
    fprintf('Initial cost: %.4f\n', cost_initial);
catch e
    disp(['Error during initial evaluation: ' e.message]);
    % Try running with plotting disabled if visual plotting fails
    disp('Retrying without plotting...');
    [cost_initial, metrics_initial] = evaluate_controller(initial_gains, weights, control_limits, false, use_simple_trajectory);
    fprintf('Initial cost: %.4f\n', cost_initial);
end

%% Progressive optimization approach
% Start with a more basic reference trajectory for initial optimization
disp('Phase 1: Optimizing with simplified trajectory...');

% Set flag to use simplified trajectory
use_simple_trajectory = 1;

% Run first optimization phase with simplified trajectory
tic;
[intermediate_gains, intermediate_cost] = fmincon(@(gains) evaluate_controller(gains, weights, control_limits, false, use_simple_trajectory), ...
                                              initial_gains, [], [], [], [], lb, ub, [], options);
phase1_time = toc;

fprintf('Phase 1 complete. Cost: %.4f\n', intermediate_cost);

% Set flag to use original trajectory
use_simple_trajectory = 0;

% Phase 2: Optimize with full trajectory starting from intermediate gains
disp('Phase 2: Optimizing with full trajectory...');
tic;
[optimal_gains, final_cost] = fmincon(@(gains) evaluate_controller(gains, weights, control_limits, false, use_simple_trajectory), ...
                                    intermediate_gains, [], [], [], [], lb, ub, [], options);
phase2_time = toc;
optimization_time = phase1_time + phase2_time;

%% Final Evaluation with Optimized Gains
disp('Evaluating performance with optimized gains...');
try
    [~, metrics_final] = evaluate_controller(optimal_gains, weights, control_limits, true, use_simple_trajectory);
catch e
    disp(['Error during final evaluation: ' e.message]);
    % Continue without plotting if needed
end

%% Display Results
disp('==================================================');
disp('Optimization Results:');
disp('==================================================');
fprintf('Optimization completed in %.2f seconds\n', optimization_time);
fprintf('Initial cost: %.4f\n', cost_initial);
fprintf('Final cost: %.4f\n', final_cost);
fprintf('Improvement: %.2f%%\n', ((cost_initial - final_cost)/cost_initial)*100);

% Display initial vs optimized gains
display_gains_comparison(initial_gains, optimal_gains);

% Save results
save_results = input('Save optimization results? (y/n): ', 's');
if lower(save_results) == 'y'
    save('smc_optimized_gains.mat', 'initial_gains', 'optimal_gains', 'cost_initial', 'final_cost', 'metrics_initial', 'metrics_final', 'control_limits');
    disp('Results saved to smc_optimized_gains.mat');
end

%% Helper Functions

function display_gains_comparison(initial_gains, optimal_gains)
    % Display a comparison of initial and optimized gains
    gain_names = {'K1_z', 'K1_phi', 'K1_theta', 'K1_psi', 'K2_x', 'K2_y', ...
                  'Beta_z', 'Beta_phi', 'Beta_theta', 'Beta_psi', 'Beta_x', 'Beta_y'};
    
    fprintf('\n%-10s %-10s %-10s %-10s\n', 'Gain', 'Initial', 'Optimized', 'Change(%)');
    fprintf('%-10s %-10s %-10s %-10s\n', '----', '-------', '---------', '--------');
    
    for i = 1:length(gain_names)
        change = ((optimal_gains(i) - initial_gains(i))/initial_gains(i))*100;
        fprintf('%-10s %-10.4f %-10.4f %+.2f%%\n', gain_names{i}, initial_gains(i), optimal_gains(i), change);
    end
    fprintf('\n');
end

function [cost, metrics] = evaluate_controller(gains, weights, control_limits, do_plot, use_simple_trajectory)
    % Function to evaluate controller performance with given gains
    % Added use_simple_trajectory parameter to select trajectory
    
    if nargin < 4
        do_plot = false;
    end
    
    if nargin < 5
        use_simple_trajectory = 0; % Default to standard trajectory
    end
    
    %% Simulation parameters
    t_final = 20;         % Simulation time (s)
    Ts = 0.01;          % Sample time (s)
    t_vec = 0:Ts:t_final;
    n_steps = length(t_vec);
    
    %% Quadrotor parameters
    param = struct();
    param.m = 3.81;             % Mass (kg)
    param.J = diag([0.1, 0.1, 0.1]);  % Inertia tensor
    param.g = 9.81;             % Gravity
    
    %% Initialize states
    x0 = zeros(3, 1);         % Initial position [m]
    x0(3) = 0;                % Start at 0m altitude
    v0 = zeros(3, 1);         % Initial velocity [m/s]
    phi0 = 0;                 % Initial roll [rad]
    theta0 = 0;               % Initial pitch [rad]
    psi0 = 0;                 % Initial yaw [rad]
    
    % Initial rotation matrix from Euler angles
    R0 = euler_to_rotmat(phi0, theta0, psi0);
    
    % Initial angular velocity
    omega0 = zeros(3, 1);     % Initial angular velocity [rad/s]
    
    % Combine into state vector
    X0 = [x0; v0; omega0; reshape(R0, 9, 1)];
    
    %% Initialize controller state with optimization gains
    controller_state = initialize_controller_state_with_gains(gains);
    
    %% Generate reference trajectory based on flag
    if use_simple_trajectory
        ref_traj = generate_simple_trajectory(t_vec);
    else
        ref_traj = generate_standard_trajectory(t_vec);
    end
    
    %% Create storage for simulation results
    X_history = zeros(18, n_steps);
    X_history(:, 1) = X0;
    u_history = zeros(4, n_steps-1);  % Note: one less control input than states
    
    %% Main simulation loop
    X = X0;
    completed_steps = n_steps - 1;  % Default if all steps complete
    
    try
        for i = 1:n_steps-1
            % Current time
            t_current = t_vec(i);
            t_next = t_vec(i+1);
            
            % Get current reference/commanded state
            commanded = ref_traj(:, i);
            
            % Call controller to get control inputs with optimization gains
            [u, controller_state] = smc_controller(commanded, X, controller_state, Ts);
            
            % Apply control saturation
            u = min(max(u, -control_limits), control_limits);
            
            % Store control input
            u_history(:, i) = u;
            
            % Check for NaN or unreasonable values
            if any(isnan(u))
                % Early termination with penalty
                fprintf('NaN detected in control at time %.2f\n', t_current);
                completed_steps = i - 1;
                break;
            end
            
            % Define the ODE function with fixed control input
            odefun = @(t, X) dynamics(t, X, u, param);
            
            % Options for ode45
            options = odeset('RelTol', 1e-3, 'AbsTol', 1e-5);
            
            % Use ode45 to integrate
            try
                [~, X_ode] = ode45(odefun, [t_current, t_next], X, options);
                
                % Extract the final state
                X = X_ode(end, :)';
            catch e
                % Handle ODE error
                fprintf('ODE solver error at time %.2f: %s\n', t_current, e.message);
                completed_steps = i - 1;
                break;
            end
            
            % Check for NaN or unreasonable values in state
            if any(isnan(X)) || any(abs(X) > 1e6)
                % Early termination with penalty
                fprintf('Invalid state detected at time %.2f\n', t_next);
                completed_steps = i - 1;
                break;
            end
            
            % Early stopping if position error gets too large
            position_error = norm(X(1:3) - ref_traj(1:3, i+1));
            if position_error > 100  % Stop if error exceeds 100 meters
                fprintf('Position error too large (%.2f m) at time %.2f\n', position_error, t_next);
                completed_steps = i;
                break;
            end
            
            % Normalize the rotation matrix
            R = reshape(X(10:18), 3, 3);
            [U, ~, V] = svd(R);
            R_normalized = U * V';
            X(10:18) = reshape(R_normalized, 9, 1);
            
            % Store the state
            X_history(:, i+1) = X;
        end
    catch e
        % Handle any errors
        fprintf('Simulation error: %s\n', e.message);
        if exist('i', 'var')
            completed_steps = i - 1;
        else
            completed_steps = 0;
        end
    end
    
    % Trim the history arrays if needed
    if completed_steps < n_steps - 1
        X_history = X_history(:, 1:completed_steps+1);
        u_history = u_history(:, 1:min(completed_steps, size(u_history, 2)));
        t_vec = t_vec(1:completed_steps+1);
    end
    
    %% Calculate performance metrics
    
    % 1. Tracking error cost
    position_error = X_history(1:3, :) - ref_traj(1:3, 1:size(X_history, 2));
    position_mse = mean(sum(position_error.^2, 1));
    
    % Extract Euler angles from rotation matrices
    euler = zeros(3, size(X_history, 2));
    for i = 1:size(X_history, 2)
        R = reshape(X_history(10:18, i), 3, 3);
        [phi, theta, psi] = rotmat_to_euler(R);
        euler(:, i) = [phi; theta; psi];
    end
    
    % Calculate attitude tracking error
    yaw_error = euler(3, :) - ref_traj(9, 1:size(X_history, 2));
    attitude_mse = mean(yaw_error.^2);
    
    % 2. Control effort cost
    control_effort = mean(sum(u_history.^2, 1));
    
    % 3. Control limit violation penalty
    control_violations = max(0, abs(u_history) - repmat(control_limits, 1, size(u_history, 2)));
    control_limit_penalty = mean(sum(control_violations.^2, 1));
    
    % 4. Smoothness cost
    control_smoothness = 0;
    if size(u_history, 2) > 1
        control_diff = diff(u_history, 1, 2);
        control_smoothness = mean(sum(control_diff.^2, 1));
    end
    
    % 5. Penalty for early termination
    completion_ratio = completed_steps/(n_steps-1);
    completion_penalty = (1 - completion_ratio)^2 * 1000;
    
    % Store all metrics
    metrics = struct();
    metrics.position_mse = position_mse;
    metrics.attitude_mse = attitude_mse;
    metrics.control_effort = control_effort;
    metrics.control_limit_penalty = control_limit_penalty;
    metrics.control_smoothness = control_smoothness;
    metrics.completion_penalty = completion_penalty;
    metrics.completion_rate = completion_ratio;
    
    % Combined cost function with weights
    cost = weights.position * position_mse + ...
           weights.attitude * attitude_mse + ...
           weights.control * (control_effort + 5 * control_limit_penalty) + ...
           weights.smoothness * control_smoothness + ...
           weights.completion * completion_penalty;
    
    % Apply an additional heavy penalty if simulation barely started
    if completion_ratio < 0.1
        cost = cost * 10;
    end
    
    % Display cost breakdown occasionally during optimization
    if rand < 0.2 && ~do_plot  % Only show ~20% of the time to avoid cluttering output
        fprintf('MSE: %.4f, Attitude: %.4f, Effort: %.4f, Smoothness: %.4f, Completion: %.1f%%, Cost: %.4f\n', ...
            position_mse, attitude_mse, control_effort, control_smoothness, ...
            100*metrics.completion_rate, cost);
    end
    
    % Plot results if requested
    if do_plot
        % Create plots to visualize simulation results
        plot_results(t_vec, X_history, u_history, ref_traj(:, 1:length(t_vec)), metrics, weights);
    end
end

function controller_state = initialize_controller_state_with_gains(gains)
    % Initialize controller state structure with the specified gains
    
    controller_state = struct();
    
    % Dirty derivative filters
    controller_state.dyidt = struct('tau', 0.0125, 'order', 1, 'x_d1', [], 'dxdt', []);
    controller_state.dyidt2 = struct('tau', 0.025, 'order', 2, 'x_d1', [], 'dxdt', []);
    controller_state.dyodt = struct('tau', 0.025, 'order', 1, 'x_d1', [], 'dxdt', []);
    controller_state.dyodt2 = struct('tau', 0.05, 'order', 2, 'x_d1', [], 'dxdt', []);
    
    % Previous thrust
    controller_state.u1_d1 = 0;
    
    % Physical parameters
    controller_state.g = 9.81;
    controller_state.mass = 3.81;
    controller_state.I = diag([0.1, 0.1, 0.1]);
    
    % Extract gains from the optimization vector
    K1_z = gains(1);
    K1_phi = gains(2);
    K1_theta = gains(3);
    K1_psi = gains(4);
    K2_x = gains(5);
    K2_y = gains(6);
    Beta_z = gains(7);
    Beta_phi = gains(8);
    Beta_theta = gains(9);
    Beta_psi = gains(10);
    Beta_x = gains(11);
    Beta_y = gains(12);
    
    % Set the controller gains
    controller_state.K1 = diag([K1_z, K1_phi, K1_theta, K1_psi]);
    controller_state.K2 = diag([K2_x, K2_y]);
    controller_state.Beta_inner = diag([Beta_z, Beta_phi, Beta_theta, Beta_psi]);
    controller_state.Beta_outer = diag([Beta_x, Beta_y]);
end

function R = euler_to_rotmat(phi, theta, psi)
    % Convert Euler angles to rotation matrix
    
    % Roll rotation
    Rx = [1 0 0; 
          0 cos(phi) -sin(phi); 
          0 sin(phi) cos(phi)];
      
    % Pitch rotation
    Ry = [cos(theta) 0 sin(theta); 
          0 1 0; 
          -sin(theta) 0 cos(theta)];
      
    % Yaw rotation
    Rz = [cos(psi) -sin(psi) 0; 
          sin(psi) cos(psi) 0; 
          0 0 1];
    
    % Combined rotation (ZYX order)
    R = Rz * Ry * Rx;
end

function [phi, theta, psi] = rotmat_to_euler(R)
    % Convert rotation matrix to Euler angles (ZYX convention)
    % This assumes R is a proper rotation matrix
    
    % Extract Euler angles from rotation matrix
    phi = atan2(R(3,2), R(3,3));        % Roll
    theta = -asin(R(3,1));              % Pitch
    psi = atan2(R(2,1), R(1,1));        % Yaw
end

function commanded = generate_standard_trajectory(t_vec)
    % Generate reference trajectory for simulation
    % This creates a sinusoidal trajectory
    
    n_steps = length(t_vec);
    commanded = zeros(12, n_steps);
    
    for i = 1:n_steps
        t = t_vec(i);
        
        % Same trajectory as in the original code, but with reduced amplitude
        % for more stability during optimization
        amplitude_scale = 1;  % Reduce amplitude for easier tracking
        commanded(1, i) = amplitude_scale * sin(2*t);
        commanded(2, i) = amplitude_scale * sin(4*t);
        commanded(3, i) = amplitude_scale * sin(t);
        commanded(9, i) = 0;
    end
end

function commanded = generate_simple_trajectory(t_vec)
    % Generate a simplified reference trajectory for initial optimization
    % This creates a very simple trajectory that's easier to track
    
    n_steps = length(t_vec);
    commanded = zeros(12, n_steps);
    
    for i = 1:n_steps
        t = t_vec(i);
        
        % Very gentle sinusoidal movement with small amplitude
        amplitude_scale = 0.1;  % Very small amplitude
        commanded(1, i) = amplitude_scale * sin(t);  % Slower X movement
        commanded(2, i) = 0;                         % No Y movement initially
        commanded(3, i) = amplitude_scale * sin(t/2); % Very slow Z movement
        commanded(9, i) = 0;                         % No yaw rotation
    end
end

function plot_results(t, X_history, u_history, ref_traj, metrics, weights)
    % Create plots to visualize simulation results
    
    % Check dimensions and adjust as needed
    disp(['Size of t: ', num2str(size(t))]);
    disp(['Size of X_history: ', num2str(size(X_history))]);
    disp(['Size of u_history: ', num2str(size(u_history))]);
    
    % Ensure control history and time vector are compatible
    if size(u_history, 2) ~= length(t) - 1
        disp('Adjusting time vector for control inputs...');
        % Create a proper time vector for control inputs
        if size(u_history, 2) < length(t)
            % If control history is shorter, trim time vector
            t_control = t(1:size(u_history, 2));
        else
            % If control history is longer (shouldn't happen), trim control history
            u_history = u_history(:, 1:length(t)-1);
            t_control = t(1:end-1);
        end
    else
        % Vectors are already compatible
        t_control = t(1:end-1);
    end
    
    % Position plot
    figure('Name', 'Position Tracking');
    subplot(3, 1, 1);
    plot(t, X_history(1, :), 'b-', t, ref_traj(1, 1:length(t)), 'r--', 'LineWidth', 1.5);
    ylabel('X Position (m)');
    legend('Actual', 'Reference');
    title('Position Tracking');
    grid on;
    
    subplot(3, 1, 2);
    plot(t, X_history(2, :), 'b-', t, ref_traj(2, 1:length(t)), 'r--', 'LineWidth', 1.5);
    ylabel('Y Position (m)');
    grid on;
    
    subplot(3, 1, 3);
    plot(t, X_history(3, :), 'b-', t, ref_traj(3, 1:length(t)), 'r--', 'LineWidth', 1.5);
    xlabel('Time (s)');
    ylabel('Z Position (m)');
    grid on;
    
    % Control inputs plot - FIXED
    figure('Name', 'Control Inputs');
    subplot(4, 1, 1);
    plot(t_control, u_history(1, :), 'LineWidth', 1.5);
    ylabel('Thrust (N)');
    title('Control Inputs');
    grid on;
    
    subplot(4, 1, 2);
    plot(t_control, u_history(2, :), 'LineWidth', 1.5);
    ylabel('Roll Moment (Nm)');
    grid on;
    
    subplot(4, 1, 3);
    plot(t_control, u_history(3, :), 'LineWidth', 1.5);
    ylabel('Pitch Moment (Nm)');
    grid on;
    
    subplot(4, 1, 4);
    plot(t_control, u_history(4, :), 'LineWidth', 1.5);
    xlabel('Time (s)');
    ylabel('Yaw Moment (Nm)');
    grid on;
    
    % Extract Euler angles from rotation matrices
    n_steps = length(t);
    euler = zeros(3, n_steps);
    
    for i = 1:n_steps
        R = reshape(X_history(10:18, i), 3, 3);
        % Convert rotation matrix to Euler angles
        [phi, theta, psi] = rotmat_to_euler(R);
        euler(:, i) = [phi; theta; psi];
    end
    
    % Attitude plot
    figure('Name', 'Attitude');
    subplot(3, 1, 1);
    plot(t, euler(1, :), 'LineWidth', 1.5);
    ylabel('Roll (rad)');
    title('Attitude');
    grid on;
    
    subplot(3, 1, 2);
    plot(t, euler(2, :), 'LineWidth', 1.5);
    ylabel('Pitch (rad)');
    grid on;
    
    subplot(3, 1, 3);
    % Ensure the reference vector is the right size
    yaw_ref = ref_traj(9, 1:length(t));
    plot(t, euler(3, :), 'b-', t, yaw_ref, 'r--', 'LineWidth', 1.5);
    xlabel('Time (s)');
    ylabel('Yaw (rad)');
    legend('Actual', 'Reference');
    grid on;
end

% External functions that need to be defined in separate files:
% 1. smc_controller - Used in evaluate_controller function
% 2. dynamics - Used as the ODE function