clear all;
close all;
addpath('Common\');

%% System parameters
param.m = 1.0;  % Mass (kg)
param.g = 9.81; % Gravity (m/s^2)
param.J = diag([0.01, 0.01, 0.02]); % Inertia matrix (kg.m^2)

% Controller gains (tune these values)
param.Kp_att = [5; 5; 2];      % Proportional gain for attitude
param.Kd_att = [2; 2; 1]; % Derivative gain for attitude

% Control gains
% Position control gains
% pitch, roll, yaw, thrust gains
param.Kp_pos = [1e-2; 5e-3; 1.5];     % Proportional gains
param.Kd_pos = [3e-2; 15e-3; 1];

%% Initial conditions
% Initial position and velocity
x0 = zeros(3,1);
v0 = zeros(3,1);

% Initial random Euler angles (roll, pitch, yaw)
max_angle = 5 * pi/180; % Maximum random angle (30 degrees)
euler0 = max_angle * (2*rand(3,1) - 1); % Random angles between -max_angle and max_angle
R0 = euler2rotm(euler0); % Convert to rotation matrix

% Initial random angular velocity
max_rate = 0.25; % Maximum random angular rate (rad/s)
W0 = max_rate * (2*rand(3,1) - 1); % Random rates

% Combine into state vector
X0 = [x0; v0; W0; reshape(R0, 9, 1)];

%% Simulation parameters
t_start = 0;
t_end = 60;
dt = 0.01;
times = t_start:dt:t_end;
N = length(times);

%% Data storage
X_history = zeros(18, N);
X_history(:,1) = X0;
u_history = zeros(4, N-1);
euler_history = zeros(3, N);
euler_history(:,1) = euler0;

%% Desired state (hovering with zero attitude)
x_des = zeros(3,1);
v_des = zeros(3,1);
R_des = eye(3); % Identity rotation matrix (level orientation)
W_des = zeros(3,1); % Zero angular velocity
X_des_hover = [x_des; v_des; W_des; reshape(R_des, 9, 1)];


%% Simulation loop
for i = 1:N-1
    t = times(i);
    X = X_history(:,i);
    
    desired = command_3dfigure8(t);
    % first try with hover
    %desired.x = [1;1;1];
    %desired.v = zeros(3,1);
    %desired.yaw = 0;

    [u,X_des_att]=trajectory_pid_controller(t,desired,X,param);
    f = u(1);
    %diff = X_des_att - X_des_hover;

    % Calculate control input
    u = attitude_pid_controller(X, X_des_att, param);
    
    M = u(2:4);
    u_final = [f;M];
    u_history(:,i) = u_final;
    % Simulate system dynamics
    [t_out, X_out] = ode45(@(t, X) dynamics(t, X, u_final, param), [t, t+dt], X, odeset('RelTol', 1e-3, 'AbsTol', 1e-3));
    X_history(:,i+1) = X_out(end,:)';
    
    % Store Euler angles for plotting
    [~, ~, R_new, ~] = split_to_states(X_history(:,i+1));
    euler_history(:,i+1) = rotm2euler(R_new);
end

loc = X_out(end,1:2);
height = -X_out(end,3);
coord = [loc,height]
%% Plotting results
figure(1);
subplot(3,1,1);
plot(times, euler_history(1,:)*180/pi);
ylabel('Roll (deg)');
title('Attitude Stabilization');
grid on;

subplot(3,1,2);
plot(times, euler_history(2,:)*180/pi);
ylabel('Pitch (deg)');
grid on;

subplot(3,1,3);
plot(times, euler_history(3,:)*180/pi);
ylabel('Yaw (deg)');
xlabel('Time (s)');
grid on;

figure(2);
subplot(2,1,1);
plot(times(1:end-1), u_history(1,:));
ylabel('Thrust (N)');
title('Control Inputs');
grid on;

subplot(2,1,2);
plot(times(1:end-1), u_history(2:4,:)');
ylabel('Moments (N⋅m)');
xlabel('Time (s)');
legend('Roll', 'Pitch', 'Yaw');
grid on;

figure()
plot(X_history(1,:))
figure()
plot(X_history(2,:))

%% Helper functions
function R = euler2rotm(euler)
    % Convert Euler angles to rotation matrix
    % Using ZYX convention (yaw-pitch-roll)
    roll = euler(1);
    pitch = euler(2);
    yaw = euler(3);
    
    % Individual rotation matrices
    R_x = [1 0 0; 0 cos(roll) -sin(roll); 0 sin(roll) cos(roll)];
    R_y = [cos(pitch) 0 sin(pitch); 0 1 0; -sin(pitch) 0 cos(pitch)];
    R_z = [cos(yaw) -sin(yaw) 0; sin(yaw) cos(yaw) 0; 0 0 1];
    
    % Combined rotation matrix (ZYX order)
    R = R_z * R_y * R_x;
end

function euler = rotm2euler(R)
    % Convert rotation matrix to Euler angles [roll, pitch, yaw]
    % Using ZYX convention (yaw-pitch-roll)
    
    % Extract Euler angles from rotation matrix
    pitch = asin(-R(3,1));
    roll = atan2(R(3,2), R(3,3));
    yaw = atan2(R(2,1), R(1,1));
    
    euler = [roll; pitch; yaw];
end