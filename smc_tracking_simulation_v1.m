% Run Quadrotor Simulation with SMC Controller
clc;
clear;
close all;
addpath("Common\")

%% Simulation parameters
t_final = 20;      % Simulation end time (s)
Ts = 0.001;        % Sample time (s) - reduced for stability
t_vec = 0:Ts:t_final;  % Time vector
n_steps = length(t_vec);

%% Quadrotor parameters
param = struct();
param.m = 3.81;            % Mass (kg)
param.J = diag([0.1, 0.1, 0.1]);  % Inertia tensor
param.g = 9.81;    % Gravity vector

%% Initialize states
% State vector: [position(3); velocity(3); angular_velocity(3); rotation_matrix(9)]
x0 = zeros(3, 1);        % Initial position [m]
x0(3) = 0;             % Start at -10m altitude
v0 = zeros(3, 1);        % Initial velocity [m/s]
phi0 = 0;             % Initial roll [rad]
theta0 = 0;              % Initial pitch [rad]
psi0 = 0;                % Initial yaw [rad]

% Initial rotation matrix from Euler angles
R0 = euler_to_rotmat(phi0, theta0, psi0);

% Initial angular velocity
omega0 = zeros(3, 1);    % Initial angular velocity [rad/s]

% Combine into state vector
X0 = [x0; v0; omega0; reshape(R0, 9, 1)];

%% Initialize controller state
controller_state = [];

%% Generate reference trajectory
ref_traj = generate_reference_trajectory(t_vec);

%% Create storage for simulation results
X_history = zeros(18, n_steps);
X_history(:, 1) = X0;
u_history = zeros(4, n_steps);

%% Main simulation loop using ode45
X = X0;
nan_detected = false;

for i = 1:n_steps-1
    % Current time
    t_current = t_vec(i);
    t_next = t_vec(i+1);
    
    % Get current reference/commanded state
    commanded = ref_traj(:, i);
    
    % Call controller to get control inputs
    [u, controller_state] = smc_controller(commanded, X, controller_state, Ts);
    
    % Store control input for plotting
    u_history(:, i) = u;
    
    % Check for NaN values in control
    if any(isnan(u))
        disp(['NaN detected in control at time ' num2str(t_current)]);
        nan_detected = true;
        break;
    end
    
    % Define the ODE function with fixed control input
    odefun = @(t, X) dynamics_noise(t, X, u, param);
    
    % Set more conservative ode45 options for stability
    options = odeset('RelTol', 1e-3, 'AbsTol', 1e-5);
    
    % Use ode45 to integrate from t_current to t_next
    [t_ode, X_ode] = ode45(odefun, [t_current, t_next], X, options);
    
    % Extract the final state at t_next
    X = X_ode(end, :)';
    
    % Check for NaN values in state
    if any(isnan(X))
        disp(['NaN detected in state at time ' num2str(t_next)]);
        nan_detected = true;
        break;
    end
    
    % Check for unreasonably large values
    if any(abs(X) > 1e6)
        disp(['Unreasonably large values detected at time ' num2str(t_next)]);
        disp('Maximum absolute state value: ' + num2str(max(abs(X))));
        break;
    end
    
    % Normalize the rotation matrix part of the state
    R = reshape(X(10:18), 3, 3);
    [U, ~, V] = svd(R);
    R_normalized = U * V';
    X(10:18) = reshape(R_normalized, 9, 1);
    
    % Store the state for plotting
    X_history(:, i+1) = X;
end

% If simulation terminated early, trim the history arrays
if nan_detected || i < n_steps-1
    X_history = X_history(:, 1:i);
    u_history = u_history(:, 1:i);
    t_vec = t_vec(1:i);
end

%% Plot results
plot_results(t_vec, X_history, u_history, ref_traj(:, 1:length(t_vec)));

%% Helper Functions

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

function commanded = generate_reference_trajectory(t_vec)
    % Generate reference trajectory for simulation
    % This creates a circular trajectory in the x-y plane
    
    n_steps = length(t_vec);
    commanded = zeros(12, n_steps);
    
    % Trajectory parameters
    f = 0.01;  % Frequency (Hz) - reduced for stability
    
    for i = 1:n_steps
        t = t_vec(i);
        
        % X position (cosine for circular motion with smaller amplitude)
        %commanded(1, i) = 0.5 * cos(2*pi*f*t);
        commanded(1, i) = sin(2*t);
        
        % Y position (constant)
        commanded(2, i) = sin(4*t);
        
        % Z position (constant altitude)
        commanded(3, i) = sin(t);
        
        % Desired yaw (constant)
        commanded(9, i) = 0;
    end
end

function plot_results(t, X_history, u_history, ref_traj)
    % Create plots to visualize simulation results
    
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
    
    % Velocity plot
    figure('Name', 'Velocity');
    subplot(3, 1, 1);
    plot(t, X_history(4, :), 'LineWidth', 1.5);
    ylabel('X Velocity (m/s)');
    title('Velocity');
    grid on;
    
    subplot(3, 1, 2);
    plot(t, X_history(5, :), 'LineWidth', 1.5);
    ylabel('Y Velocity (m/s)');
    grid on;
    
    subplot(3, 1, 3);
    plot(t, X_history(6, :), 'LineWidth', 1.5);
    xlabel('Time (s)');
    ylabel('Z Velocity (m/s)');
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
    plot(t, euler(3, :), 'b-', t, ref_traj(9, 1:length(t)), 'r--', 'LineWidth', 1.5);
    xlabel('Time (s)');
    ylabel('Yaw (rad)');
    legend('Actual', 'Reference');
    grid on;
    
    % Control inputs plot
    figure('Name', 'Control Inputs');
    subplot(4, 1, 1);
    plot(t, u_history(1, :), 'LineWidth', 1.5);
    ylabel('Thrust (N)');
    title('Control Inputs');
    grid on;
    
    subplot(4, 1, 2);
    plot(t, u_history(2, :), 'LineWidth', 1.5);
    ylabel('Roll Moment (Nm)');
    grid on;
    
    subplot(4, 1, 3);
    plot(t, u_history(3, :), 'LineWidth', 1.5);
    ylabel('Pitch Moment (Nm)');
    grid on;
    
    subplot(4, 1, 4);
    plot(t, u_history(4, :), 'LineWidth', 1.5);
    xlabel('Time (s)');
    ylabel('Yaw Moment (Nm)');
    grid on;
    
    % 3D trajectory plot
    figure('Name', '3D Trajectory');
    plot3(X_history(1, :), X_history(2, :), X_history(3, :), 'b-', 'LineWidth', 2);
    hold on;
    plot3(ref_traj(1, 1:length(t)), ref_traj(2, 1:length(t)), ref_traj(3, 1:length(t)), 'r--', 'LineWidth', 1);
    grid on;
    xlabel('X Position (m)');
    ylabel('Y Position (m)');
    zlabel('Z Position (m)');
    title('3D Trajectory');
    legend('Actual', 'Reference');
    axis equal;
    view(30, 20);
end

% Helper function to convert rotation matrix to Euler angles
function [phi, theta, psi] = rotmat_to_euler(R)
    % Convert rotation matrix to Euler angles (ZYX convention)
    % This assumes R is a proper rotation matrix
    
    % Extract Euler angles from rotation matrix
    phi = atan2(R(3,2), R(3,3));        % Roll
    theta = -asin(R(3,1));              % Pitch
    psi = atan2(R(2,1), R(1,1));        % Yaw
end