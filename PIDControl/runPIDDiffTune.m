close all; clear all;
addpath('mex\');
import casadi.*;

%% Parameters
param.m = 4.34;
param.g = 9.81;
param.dt = 0.0025;
param.J = diag([0.0820, 0.0845, 0.1377]);

dt = param.dt;
time = 0:dt:10;
N = length(time);

dim_state = 18;
dim_control = 4;

%% PID Gains (structured like geometric controller)
k.x = [.2; .2; .2];      % Kp for position
k.v = [0; 0;0];% Kd for velocity
k.R = [0; 0; 0];      % Kp for orientation
k.W = [0; 0; 0];% Kd for angular velocity

learningRate = 0.0005;
maxIterations = 10;

loss_hist = [];
rmse_hist = [];
param_hist = [];

itr = 0;

while itr < maxIterations
    itr = itr + 1;

    % Initial state: [p; v; ω; reshape(R)]
    p0 = [0; 0; 0];
    v0 = [0; 0; 0];
    R0 = eye(3);
    W0 = [0; 0; 0.001];
    X = [p0; v0; W0; reshape(R0, 9, 1)];
    X_storage = X;
    desiredPosition_storage = [];

    % Initialize sensitivities
    dx_dtheta = zeros(dim_state, 12, N+1);
    du_dtheta = zeros(dim_control, 12, N);

    theta_gradient = zeros(1, 12);
    loss = 0;

    for i = 1:N
        X_k = X_storage(:,end);
        desired = command(time(i));
        desiredPosition_storage = [desiredPosition_storage desired.x];

        % Controller output
        [f, M, err] = pid_controller(X_k, desired, k, dt, param);
        u = [f; M];

        % Sensitivity propagation
        [dx_dtheta(:,:,i+1), du_dtheta(:,:,i)] = sensitivityComputationPID(dx_dtheta(:,:,i), X_k, u, desired, param, k);

        % Compute loss and accumulate gradient
        dloss_dx = [2 * err.x', zeros(1, 3), 2 * err.W', zeros(1, 9)];
        loss = loss + norm(err.x)^2;
        theta_gradient = theta_gradient + dloss_dx * dx_dtheta(:,:,i);

        % State integration
        [~, Xsol] = ode45(@(t, XR) dynamics(t, XR, u, param), dt*[i-1 i], X_k, odeset('RelTol',1e-2,'AbsTol',1e-2));
        X_storage = [X_storage, Xsol(end,:)'];
    end

    % RMSE and logging
    RMSE = sqrt(loss / N);
    fprintf('Iteration %d | RMSE: %.4f\n', itr, RMSE);
    loss_hist = [loss_hist; loss];
    rmse_hist = [rmse_hist; RMSE];

    % Gradient update
    grad_step = -learningRate * theta_gradient;
    k.x = k.x + grad_step(1:3)';
    k.v = k.v + grad_step(4:6)';
    k.R = k.R + grad_step(7:9)';
    k.W = k.W + grad_step(10:12)';

    % Clamp gains
    k.x = max(k.x, 0.5);
    k.v = max(k.v, 0.5);
    k.R = max(k.R, 0.5);
    k.W = max(k.W, 0.5);

    param_hist = [param_hist [k.x; k.v; k.R; k.W]];
end

%% RMSE Plot
figure;
plot(rmse_hist, 'LineWidth', 2);
xlabel('Iteration'); ylabel('Position RMSE'); title('PID DiffTune RMSE');
grid on;

figure;
t = time;

subplot(3,1,1)
plot(t, X_storage(1, 1:end-1), 'LineWidth', 1.5); hold on;
plot(t, desiredPosition_storage(1, :), '--', 'LineWidth', 1.5);
ylabel('x [m]'); legend('actual','desired'); grid on;

subplot(3,1,2)
plot(t, X_storage(2, 1:end-1), 'LineWidth', 1.5); hold on;
plot(t, desiredPosition_storage(2, :), '--', 'LineWidth', 1.5);
ylabel('y [m]'); legend('actual','desired'); grid on;

subplot(3,1,3)
plot(t, X_storage(3, 1:end-1), 'LineWidth', 1.5); hold on;
plot(t, desiredPosition_storage(3, :), '--', 'LineWidth', 1.5);
ylabel('z [m]'); xlabel('time [s]'); legend('actual','desired'); grid on;
