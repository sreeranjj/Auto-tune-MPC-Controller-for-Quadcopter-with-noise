% This script uses CasADi to autogenerate functions for online Jacobian
% evaluation with improved robustness for the SMC controller

import casadi.*
addpath('Common\');

% load constant physical parameters (these parameters come from a parameter generation function/struct)
m = MX.sym('m',1); 
J = MX.sym('J',3,3); 
dt = MX.sym('dt',1);
g = 9.8; % gravitational acceleration
e3 = [0 0 1]';

% SMC controller parameters - use a simplified flat gain vector
struct_gain = MX.sym('struct_gain', 12);
K1_gains = struct_gain(1:4);     % Inner loop dynamics gains
K2_gains = struct_gain(5:6);     % Outer loop dynamics gains
Beta_Outer = struct_gain(7:8);   % Outer loop switching gains
Beta_Inner = struct_gain(9:12);  % Inner loop switching gains

% casadi-lize all the variables in the computation
%% state
X = MX.sym('X',3+3+3+9);
% state X:
% position: p = X(1:3)
% velocity: v = X(4:6)
% angular velocity: omega = X(7:9)
% rotation matrix (column-vectorized): R = X(10:18);
p = X(1:3);
v = X(4:6);
omega = X(7:9);
R = reshape(X(10:18),3,3);

%% control input
u = MX.sym('u',4); 
thrust = u(1);
moment = u(2:4);

%% desired values
desired = MX.sym('desired', 6);
desired_p = desired(1:3);
desired_v = desired(4:6);

%% dynamics
dynamics = MX.sym('dynamics_excludingR',3+3+3+9);

% Position dynamics
dynamics(1:3) = X(1:3) + dt * v; % pdot = v;

% Velocity dynamics with numerical safeguards
thrust_term = if_else(thrust < 1e-6, 1e-6 / m, thrust / m);
dynamics(4:6) = X(4:6) + dt * (g * e3 - thrust_term * mtimes(R, e3));

% Angular velocity dynamics with cross product safeguards
cross_term = -mtimes(wedge(omega), mtimes(J, omega)) + moment;
dynamics(7:9) = X(7:9) + dt * mtimes(inv(J), cross_term);

% Rotation matrix dynamics with robust exponential approximation
omega_norm = norm_2(omega * dt);
omega_norm_safe = if_else(omega_norm < 1e-10, 1e-10, omega_norm);

sin_term = sin(omega_norm_safe) / omega_norm_safe;
cos_term = (1 - cos(omega_norm_safe)) / (omega_norm_safe * omega_norm_safe);

expm_omega_dt = MX.eye(3) + sin_term * wedge(omega * dt) + cos_term * mtimes(wedge(omega * dt), wedge(omega * dt));
dynamics(10:18) = reshape(mtimes(R, expm_omega_dt), 9, 1);

%% Simplified SMC-like controller model for Jacobian calculations with robustness
% Extract position and velocity errors
pos_error = p - desired_p;
vel_error = v - desired_v;

% Compute thrust based on altitude error and gain (with safeguards)
thrust_cmd = m * g + K1_gains(1) * pos_error(3) + K1_gains(3) * vel_error(3);
thrust_cmd = if_else(thrust_cmd < 0, 0, thrust_cmd); % Ensure non-negative thrust

% Compute roll and pitch commands based on position errors (with limits)
roll_cmd = K2_gains(1) * pos_error(1) + Beta_Outer(1) * vel_error(1);
pitch_cmd = K2_gains(2) * pos_error(2) + Beta_Outer(2) * vel_error(2);

% Limit commands to reasonable angles (±30 degrees)
max_angle = 30 * pi/180;
roll_cmd = if_else(roll_cmd > max_angle, max_angle, if_else(roll_cmd < -max_angle, -max_angle, roll_cmd));
pitch_cmd = if_else(pitch_cmd > max_angle, max_angle, if_else(pitch_cmd < -max_angle, -max_angle, pitch_cmd));

% Extract Euler angles with safer implementation
% Use symbolic expressions for the euler angle extraction to avoid issues
R11 = R(1,1); R12 = R(1,2); R13 = R(1,3);
R21 = R(2,1); R22 = R(2,2); R23 = R(2,3);
R31 = R(3,1); R32 = R(3,2); R33 = R(3,3);

% Calculate Euler angles safely
phi = atan2(R32, R33);
theta = -asin(if_else(R31 > 1, 1, if_else(R31 < -1, -1, R31)));
psi = atan2(R21, R11);

% Calculate angular error (with limits)
ang_error = MX.zeros(3, 1);
ang_error(1) = phi - roll_cmd;
ang_error(2) = theta - pitch_cmd;
ang_error(3) = psi - 0;

% Calculate moments based on angle errors and rates (with limits)
moments_cmd = MX.zeros(3, 1);
for i = 1:3
    moments_cmd(i) = -K1_gains(2) * ang_error(i) - Beta_Inner(i+1) * omega(i);
end

% Limit moments to reasonable values
max_moment = 1.0;
for i = 1:3
    moments_cmd(i) = if_else(moments_cmd(i) > max_moment, max_moment, if_else(moments_cmd(i) < -max_moment, -max_moment, moments_cmd(i)));
end

% Final control vector
h = vertcat(thrust_cmd, moments_cmd);

%% Generate jacobians with robustness checks
try
    grad_f_X = jacobian(dynamics, X);
    grad_f_u = jacobian(dynamics, u);
    grad_h_X = jacobian(h, X);
    grad_h_theta = jacobian(h, struct_gain);
    
    % function-lize the generated jacobians
    grad_f_X_fcn = Function('grad_f_X_fcn', {X, u, dt, m, J}, {grad_f_X});
    grad_f_u_fcn = Function('grad_f_u_fcn', {X, u, dt, m, J}, {grad_f_u});
    grad_h_X_fcn = Function('grad_h_X_fcn', {X, desired, struct_gain, m, J}, {grad_h_X});
    grad_h_theta_fcn = Function('grad_h_theta_fcn', {X, desired, struct_gain, m, J}, {grad_h_theta});
    
    % generate mex functions
    opts = struct('main', true,...
                  'mex', true);
    
    mkdir('mex');
    cd('./mex');
    grad_f_X_fcn.generate('grad_f_X_fcn.c', opts);
    grad_f_u_fcn.generate('grad_f_u_fcn.c', opts);
    grad_h_X_fcn.generate('grad_h_X_fcn.c', opts);
    grad_h_theta_fcn.generate('grad_h_theta_fcn.c', opts);
    
    mex grad_f_X_fcn.c -largeArrayDims
    mex grad_f_u_fcn.c -largeArrayDims
    mex grad_h_X_fcn.c -largeArrayDims
    mex grad_h_theta_fcn.c -largeArrayDims
    cd('..\')
catch ME
    error('Error in Jacobian generation: %s\nStack trace: %s', ME.message, getReport(ME, 'basic'));
end

disp('Jacobian generation completed successfully!');