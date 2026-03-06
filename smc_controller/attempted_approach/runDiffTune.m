% Use this script to run the simulation with DiffTune for the SMC Controller

close all;
clear all;

addpath('mex\');
import casadi.*

%% Define simulation parameters
dt = 0.01;  % Sample time
time = 0:dt:10;  % Simulation time vector
numSteps = length(time) - 1;

%% Physical parameters
m = 1.5;  % Quadrotor mass (kg)
J = diag([0.025, 0.025, 0.045]);  % Inertia matrix (kg.m^2)
g = 9.81;  % Gravity (m/s^2)

% Construct parameter struct for dynamics
param.m = m;
param.J = J;
param.g = g;  % Scalar gravity value for dynamics.m

%% Define the dimensions for sensitivity analysis
dim_state = 18;  % Extended state dimension [position(3); velocity(3); angular_velocity(3); rotation_matrix(9)]
dim_control = 4;  % Control inputs [thrust; moments(3)]
dim_ref = 3;  % Reference position [x; y; z]

% Define controller parameter dimensions
dim_K1 = 4;  % Inner loop proportional gains
dim_K2 = 2;  % Outer loop proportional gains
dim_Beta_OuterLoop = 2;  % Outer loop switching gains
dim_Beta_InnerLoop = 4;  % Inner loop switching gains
dim_controllerParameters = dim_K1 + dim_K2 + dim_Beta_OuterLoop + dim_Beta_InnerLoop;

%% Initialize controller gains
% Initial values for the controller gains (to be tuned)
K1 = [2; 5; 5; 1];  % Inner loop gains [z, phi, theta, psi]
K2 = [1; 1];      % Outer loop gains [x, y]
Beta_OuterLoop = [15; 15];  % Outer loop switching gains
Beta_InnerLoop = [11; 5; 5; 2];  % Inner loop switching gains [z, phi, theta, psi]

% Pack gains into a vector for DiffTune
theta = [K1; K2; Beta_OuterLoop; Beta_InnerLoop];
theta = 0.7*theta;
%% Define desired trajectory using the command generator functions
% Define reference trajectory
Xref_storage = zeros(3, length(time));
Vref_storage = zeros(3, length(time));
Aref_storage = zeros(3, length(time));

% Generate reference trajectory using your command files
for k = 1:length(time)
    t = time(k);
    desired = command(t);  % This calls your command function
    
    Xref_storage(:, k) = desired.x;     % Position
    Vref_storage(:, k) = desired.v;     % Velocity
    Aref_storage(:, k) = desired.x_2dot; % Acceleration
end

% Plot reference trajectory
figure;
plot3(Xref_storage(1, :), Xref_storage(2, :), Xref_storage(3, :), 'r--', 'LineWidth', 2);
title('Reference Trajectory');
xlabel('X (m)');
ylabel('Y (m)');
zlabel('Z (m)');
grid on;
axis equal;

%% Initialize DiffTune parameters
learningRate = 0.01;  % Smaller learning rate for stability
maxIterations = 20;   % Maximum number of iterations
itr = 0;              % Iteration counter
min_learning_rate = 1e-6;  % Minimum allowed learning rate

loss_hist = [];       % Storage of the loss value in each iteration
param_hist = [];      % Storage of the parameter value in each iteration
param_hist = [param_hist theta];  % Store initial parameters

% Initialize controller state
controller_state = [];
controller_state = initialize_controller_state(m, J, theta_to_struct(theta));

% Configuration for adaptive optimization
adaptive_options = struct();
adaptive_options.use_momentum = true;
adaptive_options.momentum = 0.9;
adaptive_options.random_exploration_scale = 0.01;

% Initialize momentum
momentum_buffer = zeros(size(theta));

% Initialize storage for plotting
X_storage_final = [];
position_errors = [];
velocity_errors = [];

%% DiffTune iterations
while (itr < maxIterations)
    itr = itr + 1;
    fprintf('Iteration %d/%d\n', itr, maxIterations);
    
    % Initialize state and control storage
    X_storage = zeros(dim_state, length(time));
    u_storage = zeros(dim_control, length(time));
    
    % Initialize state (hovering at the starting point of the trajectory)
    initial_desired = command(0);
    X0 = zeros(dim_state, 1);
    X0(1:3) = initial_desired.x;  % Initial position from reference
    X0(4:6) = initial_desired.v;  % Initial velocity from reference
    X0(10:18) = reshape(eye(3), 9, 1);  % Identity rotation matrix
    X_storage(:, 1) = X0;
    
    % Initialize sensitivity matrices
    dx_dtheta = zeros(dim_state, dim_controllerParameters);
    du_dtheta = zeros(dim_control, dim_controllerParameters);
    
    % Initialize gradient of loss
    theta_gradient = zeros(1, dim_controllerParameters);
    
    % Create controller gain structure
    struct_gain = theta_to_struct(theta);
    
    % Reset controller state for new iteration
    controller_state = initialize_controller_state(m, J, struct_gain);
    controller_state.u1_d1 = m * g;  % Initialize thrust to hover
    
    % Safety flag to check for simulation issues
    has_numerical_issues = false;
    
    %% Simulation loop
    for k = 1:numSteps
        % Get current state and reference
        X = X_storage(:, k);
        
        % Get reference values at current time
        t = time(k);
        desired = command(t);
        
        % Create command structure for controller
        commanded_struct = desired;  
        
        % Run controller
        try
            [u, controller_state] = controller(commanded_struct, X, controller_state, dt, m, J, struct_gain);
            u_storage(:, k) = u;
        catch ME
            warning('Controller error: %s', ME.message);
            % Use fallback control input
            u = [m*g; 0; 0; 0];  % Default control - hover
            u_storage(:, k) = u;
            has_numerical_issues = true;
            break;
        end
        
        % Compute sensitivity if not first time step
        if k > 1
            % Get previous sensitivity
            sensitivity = dx_dtheta;
            
            % Extract references and u1_prev for sensitivity computation
            u1_prev = controller_state.u1_d1;
            
            % For sensitivity computation, we only need the position reference
            ref = desired.x;
            
            try
                % Compute sensitivity
                [dx_dtheta, du_dtheta] = sensitivityComputation(sensitivity, X, ref, u1_prev, m, J, theta, dt);
                
                % Check for NaN values
                if any(any(isnan(dx_dtheta))) || any(any(isnan(du_dtheta)))
                    warning('NaN values detected in sensitivity matrices');
                    has_numerical_issues = true;
                    break;
                end
                
                % Compute gradient contribution - tracking error
                pos_error = X(1:3) - desired.x;
                dloss_dx = zeros(1, dim_state);
                dloss_dx(1:3) = 2 * pos_error';  % Derivative of squared error
                
                % Add velocity tracking error
                vel_error = X(4:6) - desired.v;
                dloss_dx(4:6) = 0.5 * 2 * vel_error';  % Weight for velocity error is smaller than position
                
                % Add control effort penalty
                dloss_du = 0.01 * 2 * u';  % Small penalty on control effort
                
                % Accumulate gradient
                theta_gradient = theta_gradient + dloss_dx * dx_dtheta + dloss_du * du_dtheta;
            catch ME
                warning('Error in sensitivity computation: %s', ME.message);
                has_numerical_issues = true;
                break;
            end
        end
        
        % Integrate dynamics using RK4 to get next state
        try
            [t_temp, X_temp] = ode45(@(t, X) dynamics(t, X, u, param), [time(k), time(k+1)], X);
            
            % Check for NaN values in the integrated state
            if any(isnan(X_temp(end, :)))
                warning('NaN values in state after integration');
                has_numerical_issues = true;
                break;
            end
            
            X_storage(:, k+1) = X_temp(end, :)';
        catch ME
            warning('Error in dynamics integration: %s', ME.message);
            has_numerical_issues = true;
            break;
        end
    end
    
    % Store final trajectory for plotting
    X_storage_final = X_storage;
    
    % Compute loss - weighted sum of squared position and velocity tracking errors
    position_errors = zeros(3, numSteps+1);
    velocity_errors = zeros(3, numSteps+1);
    
    for k = 1:numSteps+1
        if k <= length(time)
            t = time(k);
            desired = command(t);
            if k <= size(X_storage, 2)
                position_errors(:, k) = X_storage(1:3, k) - desired.x;
                velocity_errors(:, k) = X_storage(4:6, k) - desired.v;
            end
        end
    end
    
    pos_squared_errors = sum(position_errors.^2, 1);  % Sum across xyz for each timestep
    vel_squared_errors = sum(velocity_errors.^2, 1);  % Sum across xyz velocity for each timestep
    
    % Combine position and velocity errors with appropriate weights
    combined_error = pos_squared_errors + 0.5 * vel_squared_errors;
    loss = mean(combined_error);  % Mean combined error over time
    loss_hist = [loss_hist loss];
    
    fprintf('Loss: %f\n', loss);
    
    % Calculate gradient update
    gradientUpdate = -learningRate * theta_gradient;
    
    % Handle numerical issues with adaptive strategies
    if has_numerical_issues
        fprintf('Numerical issues detected. Switching to robust optimization.\n');
        
        % Reduce learning rate
        learningRate = learningRate * 0.5;
        fprintf('Reducing learning rate to %g\n', learningRate);
        
        % If learning rate is too small, use alternative strategies
        if learningRate < min_learning_rate
            fprintf('Learning rate very small. Using sign-based updates.\n');
            
            % Use sign of gradient with fixed step size (more robust)
            valid_indices = ~isnan(gradientUpdate);
            if any(valid_indices)
                % Use sign-based gradient descent for non-NaN components
                gradientUpdate(valid_indices) = -0.01 * sign(gradientUpdate(valid_indices));
            else
                % If all are NaN, use small random perturbation
                gradientUpdate = (rand(size(gradientUpdate))*2-1) * adaptive_options.random_exploration_scale;
                fprintf('Using random exploration for this iteration.\n');
            end
            
            % Reset learning rate since we're using fixed steps
            learningRate = 1.0;
        end
    end
    
    % Check for NaN in gradient and handle appropriately
    if any(isnan(gradientUpdate))
        fprintf('Gradient contains NaN values. Using robust updates.\n');
        
        % Replace NaN values with zeros
        gradientUpdate(isnan(gradientUpdate)) = 0;
    end
    
    % Clip large gradient values to prevent instability
    max_grad_magnitude = 0.5;  % Maximum allowed gradient magnitude
    gradientUpdate = min(max(gradientUpdate, -max_grad_magnitude), max_grad_magnitude);
    
    % Selectively freeze parameters that may be causing problems
    static_params = false(size(theta));
    
    % If we're having numerical issues, be more conservative with updates
    if has_numerical_issues
        % Identify which parameters might be causing issues based on their values
        if norm(theta(1:4)) > 10    % Inner loop gains
            static_params(1:4) = true;
            fprintf('Freezing inner loop gains (K1) for this iteration.\n');
        end
        if norm(theta(7:8)) > 30    % Outer loop switching gains
            static_params(7:8) = true;
            fprintf('Freezing outer loop switching gains (Beta_OuterLoop) for this iteration.\n');
        end
        if norm(theta(9:12)) > 20   % Inner loop switching gains
            static_params(9:12) = true;
            fprintf('Freezing inner loop switching gains (Beta_InnerLoop) for this iteration.\n');
        end
    end
    
    % Apply gradient update only to non-static parameters
    theta_update = zeros(size(theta));
    theta_update(~static_params) = gradientUpdate(~static_params)';
    theta = theta + theta_update;
    
    % Apply momentum if enabled
    if adaptive_options.use_momentum
        % Update momentum buffer
        momentum_buffer = adaptive_options.momentum * momentum_buffer + (1 - adaptive_options.momentum) * theta_update;
        
        % If we had issues, trust the momentum more
        if has_numerical_issues
            fprintf('Using momentum buffer to stabilize updates.\n');
            theta = theta + 0.5 * momentum_buffer;
        end
    end
    
    % Project parameters to feasible set (all gains must be positive)
    min_gain = 0.01;  % Minimum allowed gain value
    theta = max(theta, min_gain);
    
    % Apply parameter constraints to prevent excessive values
    max_K1 = [10; 15; 15; 5];  % Max inner loop proportional gains
    max_K2 = [5; 5];  % Max outer loop proportional gains
    max_Beta_OuterLoop = [30; 30];  % Max outer loop switching gains
    max_Beta_InnerLoop = [20; 15; 15; 10];  % Max inner loop switching gains
    
    % Apply constraints
    theta(1:4) = min(theta(1:4), max_K1);
    theta(5:6) = min(theta(5:6), max_K2);
    theta(7:8) = min(theta(7:8), max_Beta_OuterLoop);
    theta(9:12) = min(theta(9:12), max_Beta_InnerLoop);
    
    % Store updated parameters
    param_hist = [param_hist theta];
    
    % Display current parameter values
    fprintf('Updated parameters:\n');
    fprintf('K1: [%f, %f, %f, %f]\n', theta(1:4));
    fprintf('K2: [%f, %f]\n', theta(5:6));
    fprintf('Beta_OuterLoop: [%f, %f]\n', theta(7:8));
    fprintf('Beta_InnerLoop: [%f, %f, %f, %f]\n', theta(9:12));
    fprintf('\n');
    
    % Update controller state with new gains
    controller_state = initialize_controller_state(m, J, theta_to_struct(theta));
end

%% Plot results
figure;
subplot(2, 1, 1);
plot(1:length(loss_hist), loss_hist, 'b-o', 'LineWidth', 2);
title('Loss History');
xlabel('Iteration');
ylabel('Mean Squared Error');
grid on;

% Plot final trajectory with reference
figure;
subplot(2, 1, 1);

% Use the final stored trajectory
if ~isempty(X_storage_final)
    plot3(X_storage_final(1, :), X_storage_final(2, :), X_storage_final(3, :), 'b-', 'LineWidth', 2);
    hold on;
    plot3(Xref_storage(1, :), Xref_storage(2, :), Xref_storage(3, :), 'r--', 'LineWidth', 2);
    title('Final Trajectory');
    xlabel('X (m)');
    ylabel('Y (m)');
    zlabel('Z (m)');
    legend('Actual', 'Reference');
    grid on;
    axis equal;
else
    text(0.5, 0.5, 'No valid trajectory data', 'HorizontalAlignment', 'center');
    axis off;
end

% Plot position tracking errors over time
subplot(2, 1, 2);
if ~isempty(position_errors)
    valid_times = min(size(position_errors, 2), length(time));
    plot_time = time(1:valid_times);
    
    if valid_times > 0
        plot(plot_time, position_errors(1, 1:valid_times), 'r-', 'LineWidth', 1.5);
        hold on;
        plot(plot_time, position_errors(2, 1:valid_times), 'g-', 'LineWidth', 1.5);
        plot(plot_time, position_errors(3, 1:valid_times), 'b-', 'LineWidth', 1.5);
        title('Position Tracking Errors');
        xlabel('Time (s)');
        ylabel('Error (m)');
        legend('X Error', 'Y Error', 'Z Error');
        grid on;
    else
        text(0.5, 0.5, 'Insufficient data for error plot', 'HorizontalAlignment', 'center');
        axis off;
    end
else
    text(0.5, 0.5, 'No error data available', 'HorizontalAlignment', 'center');
    axis off;
end

% Plot parameter evolution
figure;
parameter_names = {'K1_1', 'K1_2', 'K1_3', 'K1_4', 'K2_1', 'K2_2', ...
                   'Beta_Outer_1', 'Beta_Outer_2', 'Beta_Inner_1', 'Beta_Inner_2', 'Beta_Inner_3', 'Beta_Inner_4'};
for i = 1:dim_controllerParameters
    subplot(4, 3, i);
    plot(0:itr, param_hist(i, :), 'b-o', 'LineWidth', 2);
    title(parameter_names{i});
    xlabel('Iteration');
    ylabel('Value');
    grid on;
end

%% Helper Functions
function struct_gain = theta_to_struct(theta)
    % Convert the parameter vector to a structure for the controller
    struct_gain = struct();
    struct_gain.K1 = diag(theta(1:4));
    struct_gain.K2 = diag(theta(5:6));
    struct_gain.Beta_OuterLoop = diag(theta(7:8));
    struct_gain.Beta_InnerLoop = diag(theta(9:12));
end

function controller_state = initialize_controller_state(m, J, struct_gain)
    % Initialize controller state structure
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