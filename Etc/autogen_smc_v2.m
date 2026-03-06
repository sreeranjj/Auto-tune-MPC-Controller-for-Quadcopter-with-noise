% This script creates a more accurate symbolic model of the SMC controller
% for better Jacobian generation

import casadi.*
addpath('Common\');

% Physical parameters
m = MX.sym('m',1); 
J = MX.sym('J',3,3); 
dt = MX.sym('dt',1);
g = 9.8; % gravitational acceleration
e3 = [0 0 1]';

% Controller gain parameters - flatten to vector
struct_gain = MX.sym('struct_gain', 12);
K1_diag = struct_gain(1:4);         % Inner loop dynamics gains
K2_diag = struct_gain(5:6);         % Outer loop dynamics gains
Beta_Outer_diag = struct_gain(7:8); % Outer loop switching gains
Beta_Inner_diag = struct_gain(9:12); % Inner loop switching gains

% Create diagonal gain matrices
K1 = diag(K1_diag);
K2 = diag(K2_diag);
Beta_OuterLoop = diag(Beta_Outer_diag);
Beta_InnerLoop = diag(Beta_Inner_diag);

% System state
X = MX.sym('X',3+3+3+9);
% position: p = X(1:3)
% velocity: v = X(4:6)
% angular velocity: omega = X(7:9)
% rotation matrix (column-vectorized): R = X(10:18);
p = X(1:3);
v = X(4:6);
omega = X(7:9);
R = reshape(X(10:18),3,3);

% Control input
u = MX.sym('u',4); 
thrust = u(1);
moment = u(2:4);

% Desired values
desired = MX.sym('desired', 6);
desired_p = desired(1:3);
desired_v = desired(4:6);

% System dynamics
dynamics = MX.sym('dynamics_excludingR',3+3+3+9);

% Position dynamics
dynamics(1:3) = X(1:3) + dt * v;

% Velocity dynamics with safety for small thrust
thrust_safe = if_else(thrust < 1e-6, 1e-6, thrust);
dynamics(4:6) = X(4:6) + dt * (g * e3 - thrust_safe / m * mtimes(R, e3));

% Angular velocity dynamics
omega_cross = mtimes(skew(omega), mtimes(J, omega));
dynamics(7:9) = X(7:9) + dt * mtimes(inv(J), -omega_cross + moment);

% Rotation matrix dynamics using Rodriguez formula for small angles
omega_norm = norm_2(omega * dt);
omega_norm_safe = if_else(omega_norm < 1e-10, 1e-10, omega_norm);
sin_term = sin(omega_norm_safe) / omega_norm_safe;
cos_term = (1 - cos(omega_norm_safe)) / (omega_norm_safe * omega_norm_safe);
expm_omega_dt = MX.eye(3) + sin_term * skew(omega * dt) + cos_term * mtimes(skew(omega * dt), skew(omega * dt));
dynamics(10:18) = reshape(mtimes(R, expm_omega_dt), 9, 1);

% ======== BEGIN: SMC CONTROLLER MODEL ========
% This is a more accurate representation of the SMC controller
% It implements both the inner and outer control loops and sliding surfaces

% Extract Euler angles from rotation matrix
phi = atan2(R(3,2), R(3,3));
theta = -asin(if_else(R(3,1) > 1, 1, if_else(R(3,1) < -1, -1, R(3,1))));
psi = atan2(R(2,1), R(1,1));

% === OUTER LOOP (Position Control) ===
% Position error
xy_pos = p(1:2);
xy_vel = v(1:2);
xy_ref = desired_p(1:2);
xy_vel_ref = desired_v(1:2);

% Get previous total thrust (estimate)
u1_prev = m * g;  % Use hover thrust as initial estimate

% Outer loop sliding surface
sliding_surface_outer = (xy_vel - xy_vel_ref) + mtimes(K2, (xy_pos - xy_ref));

% Rotation matrix for psi
R_psi = MX.zeros(2,2);
R_psi(1,1) = cos(psi); R_psi(1,2) = sin(psi);
R_psi(2,1) = -sin(psi); R_psi(2,2) = cos(psi);

% Inverse control effectiveness matrix
E_inv_outer = mtimes(transpose(R_psi), diag(vertcat(-1.0/u1_prev, 1.0/u1_prev)));

% Continuous control 
continuous_control_outer = -mtimes(E_inv_outer, mtimes(m * MX.eye(2), mtimes(K2, (xy_pos - xy_ref + (xy_vel - xy_vel_ref)))));

% Switching control with saturation for reduced chattering
saturation_outer = tanh(1000 * sliding_surface_outer);
switching_control_outer = -mtimes(Beta_OuterLoop, saturation_outer);

% Final outer loop control (desired roll and pitch)
outer_control = continuous_control_outer + mtimes(E_inv_outer, switching_control_outer);

% === INNER LOOP (Attitude and Altitude Control) ===
% Extract state components for inner loop
z = p(3);
vz = v(3);

% Create inner loop state variables
eta_inner = vertcat(z, phi, theta, psi);
xi_inner = vertcat(vz, omega);

% Desired values for inner loop
z_ref = desired_p(3);
vz_ref = desired_v(3);
phi_ref = outer_control(2);  % Roll command from outer loop
theta_ref = outer_control(1); % Pitch command from outer loop
psi_ref = 0;  % Yaw reference (typically zero)

% Limit attitude commands for safety
max_angle = 30 * pi/180;
phi_ref = if_else(phi_ref > max_angle, max_angle, if_else(phi_ref < -max_angle, -max_angle, phi_ref));
theta_ref = if_else(theta_ref > max_angle, max_angle, if_else(theta_ref < -max_angle, -max_angle, theta_ref));

% Inner loop reference vector
y_inner = vertcat(z_ref, phi_ref, theta_ref, psi_ref);
ydot_inner = vertcat(vz_ref, 0, 0, 0);  % Velocity references (angular velocities assumed zero)

% Inner loop sliding surface
sliding_surface_inner = (xi_inner - ydot_inner) + mtimes(K1, (eta_inner - y_inner));

% Attitude control matrices
E_inv_inner = diag(vertcat(-1, 1, 1, 1));

% Build the L(x) = inv(G(x)) matrix with safe division
cos_phi = cos(phi);
cos_theta = cos(theta);
denominator = if_else(abs(cos_phi * cos_theta) < 1e-6, 1e-6, cos_phi * cos_theta);
L_inner = MX.eye(4);
L_inner(1,1) = m / denominator;
L_inner(2:4,2:4) = J;

% External forces vector (gravity for z-axis)
fb_inner = MX.zeros(4, 1);
fb_inner(1) = g;

% Continuous control
continuous_control_inner = -mtimes(E_inv_inner, mtimes(L_inner, mtimes(K1, (eta_inner - y_inner + (xi_inner - ydot_inner)))));

% Switching control with saturation
saturation_inner = tanh(1000 * sliding_surface_inner);
switching_control_inner = -mtimes(Beta_InnerLoop, saturation_inner);

% Final inner loop control
inner_control = continuous_control_inner + mtimes(E_inv_inner, switching_control_inner);

% Limit thrust to positive values
thrust_cmd = if_else(inner_control(1) < 0, 0, inner_control(1));

% Limit moments to reasonable values
max_moment = 1.0;
moment_cmd = MX.zeros(3, 1);
for i = 1:3
    moment_cmd(i) = if_else(inner_control(i+1) > max_moment, max_moment, if_else(inner_control(i+1) < -max_moment, -max_moment, inner_control(i+1)));
end

% Final control output
h = vertcat(thrust_cmd, moment_cmd);
% ======== END: SMC CONTROLLER MODEL ========

% Generate Jacobians
try
    disp('Generating Jacobians...');
    grad_f_X = jacobian(dynamics, X);
    grad_f_u = jacobian(dynamics, u);
    grad_h_X = jacobian(h, X);
    grad_h_theta = jacobian(h, struct_gain);
    
    % Create functions
    disp('Creating function handles...');
    grad_f_X_fcn = Function('grad_f_X_fcn', {X, u, dt, m, J}, {grad_f_X});
    grad_f_u_fcn = Function('grad_f_u_fcn', {X, u, dt, m, J}, {grad_f_u});
    grad_h_X_fcn = Function('grad_h_X_fcn', {X, desired, struct_gain, m, J}, {grad_h_X});
    grad_h_theta_fcn = Function('grad_h_theta_fcn', {X, desired, struct_gain, m, J}, {grad_h_theta});
    
    % Generate C code
    disp('Generating C code...');
    opts = struct('main', true, 'mex', true);
    
    if ~exist('mex', 'dir')
        mkdir('mex');
    end
    cd('./mex');
    
    disp('Generating grad_f_X_fcn...');
    grad_f_X_fcn.generate('grad_f_X_fcn.c', opts);
    
    disp('Generating grad_f_u_fcn...');
    grad_f_u_fcn.generate('grad_f_u_fcn.c', opts);
    
    disp('Generating grad_h_X_fcn...');
    grad_h_X_fcn.generate('grad_h_X_fcn.c', opts);
    
    disp('Generating grad_h_theta_fcn...');
    grad_h_theta_fcn.generate('grad_h_theta_fcn.c', opts);
    
    % Compile MEX functions
    disp('Compiling MEX functions...');
    mex grad_f_X_fcn.c -largeArrayDims
    mex grad_f_u_fcn.c -largeArrayDims
    mex grad_h_X_fcn.c -largeArrayDims
    mex grad_h_theta_fcn.c -largeArrayDims
    cd('..');
    
    disp('Jacobian generation completed successfully!');
catch ME
    error('Error in Jacobian generation: %s\nStack trace: %s', ME.message, getReport(ME, 'basic'));
end

function S = skew(v)
    % Create a skew-symmetric matrix from a 3-vector
    % Used for cross product as matrix multiplication
    S = [0, -v(3), v(2); 
         v(3), 0, -v(1); 
         -v(2), v(1), 0];
end