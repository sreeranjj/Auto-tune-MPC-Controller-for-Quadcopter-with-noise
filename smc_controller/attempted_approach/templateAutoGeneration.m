% This script uses CasADi to autogenerate functions for online Jacobian
% evaluation of the sliding mode controller

clear all
import casadi.*

%% Define the dimensions
dim_state = 12;          % position(3), velocity(3), euler angles(3), angular velocity(3)
dim_extended_state = 18; % position(3), velocity(3), angular velocity(3), rotation matrix(9)
dim_control = 4;         % thrust and 3 moments
dim_ref = 3;             % reference position [x, y, z]
dim_gains = 12;          % K1(4), K2(2), Beta_OuterLoop(2), Beta_InnerLoop(4)

%% Load constant physical parameters
m = MX.sym('m', 1);              % mass
g = 9.81;                        % gravity
Ts = MX.sym('Ts', 1);            % sample time

% Inertia matrix
J = MX.sym('J', 3, 3);

%% Define the controller state and gains
% Controller gains - make them symbolic
K1 = MX.sym('K1', 4);            % Inner loop proportional gains [z, phi, theta, psi]
K2 = MX.sym('K2', 2);            % Outer loop proportional gains [x, y]
Beta_OuterLoop = MX.sym('Beta_OuterLoop', 2); % Outer loop switching gains
Beta_InnerLoop = MX.sym('Beta_InnerLoop', 4); % Inner loop switching gains

% Pack gains into a vector for easier handling in sensitivity analysis
gains = vertcat(K1, K2, Beta_OuterLoop, Beta_InnerLoop);

%% Define filter states for dirty derivatives (simplified for symbolic implementation)
% Create symbolic variables for filter states
ydot_inner = MX.sym('ydot_inner', 4); % For inner loop reference derivatives
yddot_inner = MX.sym('yddot_inner', 4); % For inner loop reference second derivatives
ydot_outer = MX.sym('ydot_outer', 2); % For outer loop reference derivatives
yddot_outer = MX.sym('yddot_outer', 2); % For outer loop reference second derivatives

%% Define the system states and reference
% Extended state vector [position; velocity; angular_velocity; rotation_matrix(flattened)]
X_ext = MX.sym('X_ext', dim_extended_state);
% Split the extended state
x_pos = X_ext(1:3);              % Position
v = X_ext(4:6);                  % Velocity
omega = X_ext(7:9);              % Angular velocity
R_flat = X_ext(10:18);           % Flattened rotation matrix
R = reshape(R_flat, 3, 3);       % Reshape to matrix form

% Reference states
ref = MX.sym('ref', dim_ref);    % Reference position [x, y, z]

% Previous thrust (needed for outer loop)
u1_prev = MX.sym('u1_prev', 1);

%% Euler angle extraction (simplified for symbolic manipulation)
% Extract Euler angles from rotation matrix
R11 = R(1,1); R21 = R(2,1); R31 = R(3,1);
R32 = R(3,2); R33 = R(3,3);

phi = atan2(R32, R33);               % Roll
theta = -asin(if_else(R31 > 1, 1, if_else(R31 < -1, -1, R31))); % Pitch with safety
psi = atan2(R21, R11);               % Yaw

% Controller state vector [position; velocity; euler_angles; angular_velocity]
X = vertcat(x_pos, v, phi, theta, psi, omega);

%% Outer loop controller (position control)
% Create the reference signal vector for outer loop
y_outer = ref(1:2);  % x, y reference

% Sliding surface components for outer loop
eta_outer = X(1:2);  % x, y position
xi_outer = X(4:5);   % x, y velocity

% Rotation matrix for outer loop (in xy-plane)
R_outer = MX(2, 2);
R_outer(1, 1) = cos(psi); R_outer(1, 2) = sin(psi);
R_outer(2, 1) = -sin(psi); R_outer(2, 2) = cos(psi);

% Einv for outer loop
Einv_outer = mtimes(transpose(R_outer), diag(MX([-1.0/u1_prev, 1.0/u1_prev])));

% L matrix for outer loop
L_outer = m * MX.eye(2);

% Sliding surface for outer loop (using ydot_outer instead of zero derivatives)
SS_outer = (xi_outer - ydot_outer) + diag(K2) * (eta_outer - y_outer);

% Switching control with saturation
gamma_outer = -diag(Beta_OuterLoop) * tanh(1000 * SS_outer);

% Continuous control to cancel known terms
ueq_outer = -Einv_outer * (L_outer * ((zeros(2,1) - yddot_outer) + diag(K2) * (eta_outer - y_outer + xi_outer - ydot_outer)));

% Final outer loop control
u_outer = ueq_outer + mtimes(Einv_outer, gamma_outer);

% Apply angle limits
max_angle = 80 * pi/180;  % 30 degrees in radians
u_outer = if_else(u_outer > max_angle, max_angle, if_else(u_outer < -max_angle, -max_angle, u_outer));

%% Inner loop controller (attitude control)
% Reference for inner loop
y_inner = vertcat(ref(3), u_outer, MX(0));  % z, phi, theta, psi reference

% Sliding surface components for inner loop
eta_inner = vertcat(X(3), X(7:9));  % z, phi, theta, psi
xi_inner = vertcat(X(6), X(10:12)); % vz, p, q, r

% Einv for inner loop
Einv_inner = diag(MX([-1, 1, 1, 1]));

% L matrix for inner loop
L_inner = MX.eye(4);
cos_phi = cos(phi);
cos_theta = cos(theta);
% Protection against division by zero
cos_phi_safe = if_else(abs(cos_phi) < 1e-6, 1e-6, cos_phi);
cos_theta_safe = if_else(abs(cos_theta) < 1e-6, 1e-6, cos_theta);
L_inner(1,1) = m / (cos_phi_safe * cos_theta_safe);

% Create block diagonal with inertia matrix in bottom-right corner
L_inner(2:4, 2:4) = J;

% Known dynamics term for inner loop
fb_inner = MX.zeros(4, 1);
fb_inner(1) = g;

% Calculate cross product
omega_cross_I_omega = cross(omega, mtimes(J, omega));
temp_result = -mtimes(inv(J), omega_cross_I_omega);

% Assign to the bottom 3 elements - note: MATLAB uses 1-based indexing
for i = 1:3
    fb_inner(i+1) = temp_result(i);
end

% Sliding surface for inner loop (using ydot_inner)
SS_inner = (xi_inner - ydot_inner) + diag(K1) * (eta_inner - y_inner);

% Continuous control to cancel known terms
ueq_inner = -Einv_inner * (L_inner * ((fb_inner - yddot_inner) + diag(K1) * (eta_inner - y_inner + xi_inner - ydot_inner)));

% Switching control with saturation
gamma_inner = -diag(Beta_InnerLoop) * tanh(1000 * SS_inner);

% Inner loop control (continuous + switching)
u_inner = ueq_inner + mtimes(Einv_inner, gamma_inner);

% Limit control inputs
max_thrust = 100 * m * g;
max_torque = 100;

% Apply limits to each control input - using 1-based indexing
u_inner(1) = if_else(u_inner(1) < 0, 0, if_else(u_inner(1) > max_thrust, max_thrust, u_inner(1)));
u_inner(2) = if_else(u_inner(2) < -max_torque, -max_torque, if_else(u_inner(2) > max_torque, max_torque, u_inner(2)));
u_inner(3) = if_else(u_inner(3) < -max_torque, -max_torque, if_else(u_inner(3) > max_torque, max_torque, u_inner(3)));
u_inner(4) = if_else(u_inner(4) < -max_torque, -max_torque, if_else(u_inner(4) > max_torque, max_torque, u_inner(4)));

% Final control input
u = u_inner;

%% Generate Jacobians
% Jacobian of control input with respect to extended state
grad_u_X_ext = jacobian(u, X_ext);

% Jacobian of control input with respect to reference
grad_u_ref = jacobian(u, ref);

% Jacobian of control input with respect to gains
grad_u_gains = jacobian(u, gains);

% Jacobian of control input with respect to previous thrust
grad_u_u1_prev = jacobian(u, u1_prev);

% Jacobian of control input with respect to mass
grad_u_m = jacobian(u, m);

% Jacobian of control input with respect to inertia
grad_u_J = jacobian(u, J);

% Jacobian of control input with respect to filter states
grad_u_ydot_inner = jacobian(u, ydot_inner);
grad_u_yddot_inner = jacobian(u, yddot_inner);
grad_u_ydot_outer = jacobian(u, ydot_outer);
grad_u_yddot_outer = jacobian(u, yddot_outer);

%% Function-lize the generated Jacobians
% Include filter states in controller inputs
controller_inputs = {X_ext, ref, u1_prev, m, J, gains, ydot_inner, yddot_inner, ydot_outer, yddot_outer};

% Main controller function
controller_fcn = Function('controller', controller_inputs, {u});

% Jacobian functions
grad_u_X_ext_fcn = Function('grad_u_X_ext_fcn', controller_inputs, {grad_u_X_ext});
grad_u_ref_fcn = Function('grad_u_ref_fcn', controller_inputs, {grad_u_ref});
grad_u_gains_fcn = Function('grad_u_gains_fcn', controller_inputs, {grad_u_gains});
grad_u_u1_prev_fcn = Function('grad_u_u1_prev_fcn', controller_inputs, {grad_u_u1_prev});
grad_u_m_fcn = Function('grad_u_m_fcn', controller_inputs, {grad_u_m});
grad_u_J_fcn = Function('grad_u_J_fcn', controller_inputs, {grad_u_J});
grad_u_ydot_inner_fcn = Function('grad_u_ydot_inner_fcn', controller_inputs, {grad_u_ydot_inner});
grad_u_yddot_inner_fcn = Function('grad_u_yddot_inner_fcn', controller_inputs, {grad_u_yddot_inner});
grad_u_ydot_outer_fcn = Function('grad_u_ydot_outer_fcn', controller_inputs, {grad_u_ydot_outer});
grad_u_yddot_outer_fcn = Function('grad_u_yddot_outer_fcn', controller_inputs, {grad_u_yddot_outer});

%% Generate mex functions
opts = struct('main', true,...
              'mex', true);

mkdir('mex');
cd('./mex');

% Generate C code for all functions
controller_fcn.generate('controller_casadi.c', opts);
grad_u_X_ext_fcn.generate('grad_u_X_ext_fcn.c', opts);
grad_u_ref_fcn.generate('grad_u_ref_fcn.c', opts);
grad_u_gains_fcn.generate('grad_u_gains_fcn.c', opts);
grad_u_u1_prev_fcn.generate('grad_u_u1_prev_fcn.c', opts);
grad_u_m_fcn.generate('grad_u_m_fcn.c', opts);
grad_u_J_fcn.generate('grad_u_J_fcn.c', opts);
grad_u_ydot_inner_fcn.generate('grad_u_ydot_inner_fcn.c', opts);
grad_u_yddot_inner_fcn.generate('grad_u_yddot_inner_fcn.c', opts);
grad_u_ydot_outer_fcn.generate('grad_u_ydot_outer_fcn.c', opts);
grad_u_yddot_outer_fcn.generate('grad_u_yddot_outer_fcn.c', opts);

% Compile mex files
mex controller_casadi.c -largeArrayDims
mex grad_u_X_ext_fcn.c -largeArrayDims
mex grad_u_ref_fcn.c -largeArrayDims
mex grad_u_gains_fcn.c -largeArrayDims
mex grad_u_u1_prev_fcn.c -largeArrayDims
mex grad_u_m_fcn.c -largeArrayDims
mex grad_u_J_fcn.c -largeArrayDims
mex grad_u_ydot_inner_fcn.c -largeArrayDims
mex grad_u_yddot_inner_fcn.c -largeArrayDims
mex grad_u_ydot_outer_fcn.c -largeArrayDims
mex grad_u_yddot_outer_fcn.c -largeArrayDims

cd('..')

fprintf('Successfully generated CasADi functions for the sliding mode controller\n');