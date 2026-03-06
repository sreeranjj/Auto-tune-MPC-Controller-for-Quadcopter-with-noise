close all; clear all;
addpath('mex\');
import casadi.*;

%% Setup
param.m = 4.34;
param.g = 9.81;
param.dt = 0.0025;
param.J = diag([0.0820, 0.0845, 0.1377]);

dt = param.dt;
time = 0:dt:10;
N = length(time);

dim_state = 18;
dim_control = 4;
dim_theta = 18;  % 9 for position PID, 9 for attitude PID

% Initial PID gains
theta = [2; 2; 2;     % Kp_pos
         0.5; 0.5; 0.5;  % Kd_pos
         0.1; 0.1; 0.1;  % Ki_pos
         4; 4; 4;      % Kp_att
         0.5; 0.5; 0.5;  % Kd_att
         0.0; 0.0; 0.0]; % Ki_att (optional)

% theta = [2; 0.2;0.2;   % Kp_pos
%          0; 0;0; % Kd_pos
%          00; 00; 00; % Ki_pos
%          0.2; 0.2; 0.2; % Kp_att
%          0; 0; 0; % Kd_att
%          0; 0; 0];  % Ki_att (not used here, but included for completeness)

%% DiffTune settings
learningRate = 0.05;
maxIterations = 100;

loss_hist = [];
param_hist = [];
itr = 0;


while itr < maxIterations
    itr = itr + 1;

    %% Initialize state
    p0 = [0; 0; 0];
    v0 = [0.00; 0.00; 0.00];
    R0 = eye(3);
    W0 = [0; 0; 0.00];
    X = [p0; v0; W0; reshape(R0, 9, 1)];
    X_storage = X;

    dx_dtheta = zeros(dim_state, dim_theta);
    du_dtheta = zeros(dim_control, dim_theta);
    theta_gradient = zeros(1, dim_theta);
    integral_err = zeros(3, 1);
    loss = 0;
    desiredPosition_storage = [];
    for k = 1:N
        t_k = time(k);
        X_k = X_storage(:, end);
        desired = command(t_k);
        desiredPosition_storage = [desiredPosition_storage desired.x];
        % Controller output
        [f, M, err, integral_err] = controller(X_k, desired, theta, dt, integral_err, param);
        u = [f; M];

        % Sensitivity propagation
        [dx_dtheta, du_dtheta] = sensitivityComputation(dx_dtheta, X_k, u, desired, param, theta);

        % Compute loss gradient
        dloss_dx = [2 * err.x', zeros(1, 3), 2 * err.W', zeros(1, 9)];
        dloss_du = zeros(1, dim_control);  % not used here
        loss = loss + norm(err.x)^2;
        

        %theta_gradient = theta_gradient + dloss_dx * dx_dtheta + dloss_du * du_dtheta;

        % Integrate state
        [~, Xsol] = ode45(@(t, XR) dynamics(t, XR, u, param), param.dt*[k-1 k], X_k, odeset('RelTol', 1e-5, 'AbsTol', 1e-5));
        %X_k_next = X_k + dt * dynamics(0, X_k, u, param);
        % X_storage = [X_storage, X_k_next];
        X_storage = [X_storage, Xsol(end, :)'];
    end

    %% Compute total loss (position RMSE)
     RMSE = sqrt(1/N * loss);
    % true_pos = cell2mat(arrayfun(@(t) command(t).x, time, 'UniformOutput', false));
    % pos_err = X_storage(1:3,:) - true_pos;
    % rmse = sqrt(mean(vecnorm(pos_err).^2));
    loss_hist = [loss_hist; RMSE];
    fprintf('Iteration %d | RMSE: %.4f\n', itr, RMSE);

    theta = theta - learningRate * theta_gradient';

    % Clamp theta to reasonable range [0.01, 100]
    theta = max(min(theta, 100), 0.01);

    % Store
    param_hist = [param_hist, theta];


end

figure;
t = time;
subplot(3,1,1)
plot(t, X_storage(1,1:end-1), 'LineWidth', 1.5); hold on;
plot(t, desiredPosition_storage(1,:), '--', 'LineWidth', 1.5);
ylabel('x [m]'); legend('actual','desired'); grid on;

subplot(3,1,2)
plot(t, X_storage(2,1:end-1), 'LineWidth', 1.5); hold on;
plot(t, desiredPosition_storage(2,:), '--', 'LineWidth', 1.5);
ylabel('y [m]'); legend('actual','desired'); grid on;

subplot(3,1,3)
plot(t, X_storage(3,1:end-1), 'LineWidth', 1.5); hold on;
plot(t, desiredPosition_storage(3,:), '--', 'LineWidth', 1.5);
ylabel('z [m]'); xlabel('time [s]'); legend('actual','desired'); grid on;

% Plot RMSE history
figure;
plot(loss_hist, 'LineWidth', 2);
xlabel('Iteration'); ylabel('Position RMSE'); title('DiffTune PID Training');
grid on;
