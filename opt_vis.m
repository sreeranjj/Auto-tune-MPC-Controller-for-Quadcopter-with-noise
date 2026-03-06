%% SMC Controller Visualization Script
% This script compares the performance of SMC controller with initial and optimized gains
% It loads saved optimization results and visualizes the trajectory tracking performance

clear;
clc;
close all;

disp('==================================================');
disp('Quadrotor SMC Controller Visualization');
disp('==================================================');

% Add required paths
addpath('Common\');

%% Load optimization results
try
    disp('Loading optimization results...');
    load('smc_optimized_gains.mat');
    disp('Optimization results loaded successfully.');
catch e
    disp(['Error loading optimization file: ' e.message]);
    error('Cannot find smc_optimized_gains.mat file. Run optimization script first.');
end

% Define cost function weights (should match the ones used during optimization)
weights = struct();
weights.position = 150;     % Position tracking error weight
weights.control = 0.01;     % Control effort weight - increased from 0.01
weights.smoothness = 0.01;  % Control smoothness weight - increased from 0.1
weights.completion = 0.01;  % Simulation completion weight - increased from 1.0
weights.attitude = 1;    % Attitude tracking weight

% Define a common figure style
set(0,'DefaultAxesFontSize', 12);
set(0,'DefaultLineLineWidth', 1.5);
set(0,'DefaultAxesXGrid', 'on');
set(0,'DefaultAxesYGrid', 'on');

%% Run and compare initial and optimized controllers
disp('Running simulation with initial gains...');
[~, initial_results] = run_simulation(initial_gains, control_limits, false);

disp('Running simulation with optimized gains...');
[~, optimized_results] = run_simulation(optimal_gains, control_limits, false);

%% Create comparison plots
compare_results(initial_results, optimized_results);

%% Print performance metrics
print_performance_comparison(initial_results, optimized_results, control_limits);

%% Define helper functions
function [cost, results] = run_simulation(gains, control_limits, do_plot)
    % Function to run a simulation with the given gains
    
    if nargin < 3
        do_plot = false;
    end
    
    %% Simulation parameters
    t_final = 15;         % Simulation time (s)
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
    
    %% Generate reference trajectory
    ref_traj = generate_trajectory(t_vec);
    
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
    position_rmse = sqrt(position_mse);
    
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
    attitude_rmse = sqrt(attitude_mse);
    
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
    
    % 5. Completion ratio
    completion_ratio = completed_steps/(n_steps-1);
    completion_percentage = completion_ratio * 100;
    
    % Store all results
    results = struct();
    results.t = t_vec;
    results.X_history = X_history;
    results.u_history = u_history;
    results.ref_traj = ref_traj(:, 1:length(t_vec));
    results.euler = euler;
    results.position_error = position_error;
    results.position_mse = position_mse;
    results.position_rmse = position_rmse;
    results.attitude_mse = attitude_mse;
    results.attitude_rmse = attitude_rmse;
    results.control_effort = control_effort;
    results.control_limit_penalty = control_limit_penalty;
    results.control_smoothness = control_smoothness;
    results.completion_percentage = completion_percentage;
    
    % Combined cost function (can be adjusted to match the optimization)
    weights = struct();
    weights.position = 100;
    weights.attitude = 10;
    weights.control = 10.0;
    weights.smoothness = 20.0;
    weights.completion = 50.0;
    
    cost = weights.position * position_mse + ...
           weights.attitude * attitude_mse + ...
           weights.control * (control_effort + 5 * control_limit_penalty) + ...
           weights.smoothness * control_smoothness + ...
           weights.completion * (1 - completion_ratio)^2 * 1000;
    
    % Plot results if requested
    if do_plot
        % Create plots to visualize simulation results
        plot_single_results(results);
    end
end

function compare_results(initial_results, optimized_results)
    % Function to create comparison plots between initial and optimized results
    
    % 1. Position tracking comparison - X position
    figure('Name', 'Position Tracking Comparison - X', 'Position', [100, 100, 800, 600]);
    subplot(2, 1, 1);
    plot(initial_results.t, initial_results.X_history(1, :), 'b-', ...
         initial_results.t, initial_results.ref_traj(1, :), 'r--');
    ylabel('X Position (m)');
    title('Initial Gains');
    legend('Actual', 'Reference', 'Location', 'best');
    
    subplot(2, 1, 2);
    plot(optimized_results.t, optimized_results.X_history(1, :), 'b-', ...
         optimized_results.t, optimized_results.ref_traj(1, :), 'r--');
    xlabel('Time (s)');
    ylabel('X Position (m)');
    title('Optimized Gains');
    legend('Actual', 'Reference', 'Location', 'best');
    
    % 2. Position tracking comparison - Y position
    figure('Name', 'Position Tracking Comparison - Y', 'Position', [150, 150, 800, 600]);
    subplot(2, 1, 1);
    plot(initial_results.t, initial_results.X_history(2, :), 'b-', ...
         initial_results.t, initial_results.ref_traj(2, :), 'r--');
    ylabel('Y Position (m)');
    title('Initial Gains');
    legend('Actual', 'Reference', 'Location', 'best');
    
    subplot(2, 1, 2);
    plot(optimized_results.t, optimized_results.X_history(2, :), 'b-', ...
         optimized_results.t, optimized_results.ref_traj(2, :), 'r--');
    xlabel('Time (s)');
    ylabel('Y Position (m)');
    title('Optimized Gains');
    legend('Actual', 'Reference', 'Location', 'best');
    
    % 3. Position tracking comparison - Z position
    figure('Name', 'Position Tracking Comparison - Z', 'Position', [200, 200, 800, 600]);
    subplot(2, 1, 1);
    plot(initial_results.t, initial_results.X_history(3, :), 'b-', ...
         initial_results.t, initial_results.ref_traj(3, :), 'r--');
    ylabel('Z Position (m)');
    title('Initial Gains');
    legend('Actual', 'Reference', 'Location', 'best');
    
    subplot(2, 1, 2);
    plot(optimized_results.t, optimized_results.X_history(3, :), 'b-', ...
         optimized_results.t, optimized_results.ref_traj(3, :), 'r--');
    xlabel('Time (s)');
    ylabel('Z Position (m)');
    title('Optimized Gains');
    legend('Actual', 'Reference', 'Location', 'best');
    
    % 4. Position tracking error comparison
    figure('Name', 'Position Error Comparison', 'Position', [250, 250, 800, 600]);
    
    % Calculate position error norms
    initial_error_norm = sqrt(sum(initial_results.position_error.^2, 1));
    optimized_error_norm = sqrt(sum(optimized_results.position_error.^2, 1));
    
    subplot(2, 1, 1);
    plot(initial_results.t, initial_error_norm, 'r-');
    ylabel('Position Error Norm (m)');
    title('Initial Gains');
    
    subplot(2, 1, 2);
    plot(optimized_results.t, optimized_error_norm, 'g-');
    xlabel('Time (s)');
    ylabel('Position Error Norm (m)');
    title('Optimized Gains');
    
    % 5. Control input comparison - Thrust
    figure('Name', 'Control Input Comparison - Thrust', 'Position', [300, 300, 800, 600]);
    
    % Create time vectors for control inputs (one less than state vector)
    t_control_initial = initial_results.t(1:end-1);
    t_control_optimized = optimized_results.t(1:end-1);
    
    subplot(2, 1, 1);
    plot(t_control_initial, initial_results.u_history(1, :), 'r-');
    ylabel('Thrust (N)');
    title('Initial Gains');
    
    subplot(2, 1, 2);
    plot(t_control_optimized, optimized_results.u_history(1, :), 'g-');
    xlabel('Time (s)');
    ylabel('Thrust (N)');
    title('Optimized Gains');
    
    % 6. Control input comparison - Moments
    figure('Name', 'Control Input Comparison - Moments', 'Position', [350, 350, 800, 600]);
    
    % Roll moment
    subplot(3, 2, 1);
    plot(t_control_initial, initial_results.u_history(2, :), 'r-');
    ylabel('Roll Moment (Nm)');
    title('Initial Gains - Roll');
    
    subplot(3, 2, 2);
    plot(t_control_optimized, optimized_results.u_history(2, :), 'g-');
    ylabel('Roll Moment (Nm)');
    title('Optimized Gains - Roll');
    
    % Pitch moment
    subplot(3, 2, 3);
    plot(t_control_initial, initial_results.u_history(3, :), 'r-');
    ylabel('Pitch Moment (Nm)');
    title('Initial Gains - Pitch');
    
    subplot(3, 2, 4);
    plot(t_control_optimized, optimized_results.u_history(3, :), 'g-');
    ylabel('Pitch Moment (Nm)');
    title('Optimized Gains - Pitch');
    
    % Yaw moment
    subplot(3, 2, 5);
    plot(t_control_initial, initial_results.u_history(4, :), 'r-');
    xlabel('Time (s)');
    ylabel('Yaw Moment (Nm)');
    title('Initial Gains - Yaw');
    
    subplot(3, 2, 6);
    plot(t_control_optimized, optimized_results.u_history(4, :), 'g-');
    xlabel('Time (s)');
    ylabel('Yaw Moment (Nm)');
    title('Optimized Gains - Yaw');
    
    % 7. Yaw tracking comparison
    figure('Name', 'Yaw Tracking Comparison', 'Position', [400, 400, 800, 600]);
    
    subplot(2, 1, 1);
    plot(initial_results.t, initial_results.euler(3, :), 'b-', ...
         initial_results.t, initial_results.ref_traj(9, :), 'r--');
    ylabel('Yaw (rad)');
    title('Initial Gains');
    legend('Actual', 'Reference', 'Location', 'best');
    
    subplot(2, 1, 2);
    plot(optimized_results.t, optimized_results.euler(3, :), 'b-', ...
         optimized_results.t, optimized_results.ref_traj(9, :), 'r--');
    xlabel('Time (s)');
    ylabel('Yaw (rad)');
    title('Optimized Gains');
    legend('Actual', 'Reference', 'Location', 'best');
    
    % 8. 3D trajectory comparison
    figure('Name', '3D Trajectory Comparison', 'Position', [450, 450, 1000, 800]);
    
    subplot(1, 2, 1);
    plot3(initial_results.X_history(1, :), initial_results.X_history(2, :), initial_results.X_history(3, :), 'b-', 'LineWidth', 2);
    hold on;
    plot3(initial_results.ref_traj(1, :), initial_results.ref_traj(2, :), initial_results.ref_traj(3, :), 'r--', 'LineWidth', 2);
    grid on;
    xlabel('X (m)');
    ylabel('Y (m)');
    zlabel('Z (m)');
    title('Initial Gains');
    legend('Actual', 'Reference', 'Location', 'best');
    view(45, 30);
    
    subplot(1, 2, 2);
    plot3(optimized_results.X_history(1, :), optimized_results.X_history(2, :), optimized_results.X_history(3, :), 'b-', 'LineWidth', 2);
    hold on;
    plot3(optimized_results.ref_traj(1, :), optimized_results.ref_traj(2, :), optimized_results.ref_traj(3, :), 'r--', 'LineWidth', 2);
    grid on;
    xlabel('X (m)');
    ylabel('Y (m)');
    zlabel('Z (m)');
    title('Optimized Gains');
    legend('Actual', 'Reference', 'Location', 'best');
    view(45, 30);
end

function plot_single_results(results)
    % Function to create visualization plots for a single simulation
    
    % 1. Position tracking
    figure('Name', 'Position Tracking');
    subplot(3, 1, 1);
    plot(results.t, results.X_history(1, :), 'b-', results.t, results.ref_traj(1, :), 'r--');
    ylabel('X Position (m)');
    legend('Actual', 'Reference', 'Location', 'best');
    title('Position Tracking');
    
    subplot(3, 1, 2);
    plot(results.t, results.X_history(2, :), 'b-', results.t, results.ref_traj(2, :), 'r--');
    ylabel('Y Position (m)');
    
    subplot(3, 1, 3);
    plot(results.t, results.X_history(3, :), 'b-', results.t, results.ref_traj(3, :), 'r--');
    xlabel('Time (s)');
    ylabel('Z Position (m)');
    
    % 2. Control inputs
    figure('Name', 'Control Inputs');
    t_control = results.t(1:end-1);
    
    subplot(4, 1, 1);
    plot(t_control, results.u_history(1, :));
    ylabel('Thrust (N)');
    title('Control Inputs');
    
    subplot(4, 1, 2);
    plot(t_control, results.u_history(2, :));
    ylabel('Roll Moment (Nm)');
    
    subplot(4, 1, 3);
    plot(t_control, results.u_history(3, :));
    ylabel('Pitch Moment (Nm)');
    
    subplot(4, 1, 4);
    plot(t_control, results.u_history(4, :));
    xlabel('Time (s)');
    ylabel('Yaw Moment (Nm)');
    
    % 3. Attitude
    figure('Name', 'Attitude');
    subplot(3, 1, 1);
    plot(results.t, results.euler(1, :));
    ylabel('Roll (rad)');
    title('Attitude');
    
    subplot(3, 1, 2);
    plot(results.t, results.euler(2, :));
    ylabel('Pitch (rad)');
    
    subplot(3, 1, 3);
    plot(results.t, results.euler(3, :), 'b-', results.t, results.ref_traj(9, :), 'r--');
    xlabel('Time (s)');
    ylabel('Yaw (rad)');
    legend('Actual', 'Reference', 'Location', 'best');
    
    % 4. Position error
    figure('Name', 'Position Error');
    
    % Calculate position error norm
    error_norm = sqrt(sum(results.position_error.^2, 1));
    
    subplot(4, 1, 1);
    plot(results.t, error_norm);
    ylabel('Error Norm (m)');
    title('Position Error');
    
    subplot(4, 1, 2);
    plot(results.t, results.position_error(1, :));
    ylabel('X Error (m)');
    
    subplot(4, 1, 3);
    plot(results.t, results.position_error(2, :));
    ylabel('Y Error (m)');
    
    subplot(4, 1, 4);
    plot(results.t, results.position_error(3, :));
    xlabel('Time (s)');
    ylabel('Z Error (m)');
    
    % 5. 3D trajectory
    figure('Name', '3D Trajectory');
    plot3(results.X_history(1, :), results.X_history(2, :), results.X_history(3, :), 'b-', 'LineWidth', 2);
    hold on;
    plot3(results.ref_traj(1, :), results.ref_traj(2, :), results.ref_traj(3, :), 'r--', 'LineWidth', 2);
    grid on;
    xlabel('X (m)');
    ylabel('Y (m)');
    zlabel('Z (m)');
    title('Quadrotor Trajectory');
    legend('Actual', 'Reference', 'Location', 'best');
    view(45, 30);
end

function print_performance_comparison(initial_results, optimized_results, control_limits)
    % Function to print detailed performance metrics comparison
    
    % Calculate percentage improvements
    pos_rmse_improvement = (initial_results.position_rmse - optimized_results.position_rmse) / initial_results.position_rmse * 100;
    att_rmse_improvement = (initial_results.attitude_rmse - optimized_results.attitude_rmse) / initial_results.attitude_rmse * 100;
    control_effort_improvement = (initial_results.control_effort - optimized_results.control_effort) / initial_results.control_effort * 100;
    smoothness_improvement = (initial_results.control_smoothness - optimized_results.control_smoothness) / initial_results.control_smoothness * 100;
    
    % Print the comparison table
    disp('==================================================');
    disp('Performance Metrics Comparison');
    disp('==================================================');
    
    fprintf('%-25s %-15s %-15s %-15s\n', 'Metric', 'Initial', 'Optimized', 'Improvement (%)');
    fprintf('%-25s %-15s %-15s %-15s\n', '-------------------------', '---------------', '---------------', '---------------');
    
    fprintf('%-25s %-15.6f %-15.6f %+.2f%%\n', 'Position RMSE (m)', initial_results.position_rmse, optimized_results.position_rmse, pos_rmse_improvement);
    fprintf('%-25s %-15.6f %-15.6f %+.2f%%\n', 'Attitude RMSE (rad)', initial_results.attitude_rmse, optimized_results.attitude_rmse, att_rmse_improvement);
    fprintf('%-25s %-15.6f %-15.6f %+.2f%%\n', 'Control Effort', initial_results.control_effort, optimized_results.control_effort, control_effort_improvement);
    fprintf('%-25s %-15.6f %-15.6f %+.2f%%\n', 'Control Smoothness', initial_results.control_smoothness, optimized_results.control_smoothness, smoothness_improvement);
    fprintf('%-25s %-15.2f%% %-15.2f%% -\n', 'Simulation Completion', initial_results.completion_percentage, optimized_results.completion_percentage);
    
    disp('==================================================');
    
    % Calculate and print maximum errors
    max_initial_pos_error = max(sqrt(sum(initial_results.position_error.^2, 1)));
    max_optimized_pos_error = max(sqrt(sum(optimized_results.position_error.^2, 1)));
    
    disp('Maximum Position Errors:');
    fprintf('  Initial gains:    %.4f m\n', max_initial_pos_error);
    fprintf('  Optimized gains:  %.4f m\n', max_optimized_pos_error);
    fprintf('  Improvement:      %.2f%%\n', (max_initial_pos_error - max_optimized_pos_error)/max_initial_pos_error*100);
    
    % Check for control limit violations
    initial_violations = any(any(abs(initial_results.u_history) > repmat(control_limits, 1, size(initial_results.u_history, 2))));
    optimized_violations = any(any(abs(optimized_results.u_history) > repmat(control_limits, 1, size(optimized_results.u_history, 2))));
    
    disp('Control Limit Violations:');
    if initial_violations
        fprintf('  Initial gains:    Yes\n');
    else
        fprintf('  Initial gains:    No\n');
    end
    
    if optimized_violations
        fprintf('  Optimized gains:  Yes\n');
    else
        fprintf('  Optimized gains:  No\n');
    end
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

function commanded = generate_trajectory(t_vec)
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