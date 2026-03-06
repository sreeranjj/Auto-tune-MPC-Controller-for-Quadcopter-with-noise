clear all;
import casadi.*

%% Dimensions
dim_state = 18;
dim_control = 4;
dim_theta = 18;

% Parameters
m = MX.sym('m',1);
dt = MX.sym('dt',1);
J = MX.sym('J',3,3);

% System state and control
X = MX.sym('X',dim_state);
u = MX.sym('u',dim_control);
theta = MX.sym('theta',dim_theta);

%% -------- DYNAMICS (NO FREE VARIABLES) --------
x = X(1:3);
v = X(4:6);
W = X(7:9);
R = reshape(X(10:18), 3, 3);

f = u(1);
M = u(2:4);

xdot = v;
vdot = 9.81*[0;0;1] - f/m * R*[0;0;1];
Wdot = J \ (-wedge(W) * J * W + M);
Rdot = R * wedge(W);
f_dyn = X + dt * [xdot; vdot; Wdot; reshape(Rdot,9,1)];

%% -------- CONTROLLER --------
% Inputs: X, desired trajectory, theta
x_des = MX.sym('x_des',3);
v_des = MX.sym('v_des',3);
x2dot_des = MX.sym('x2dot_des',3);
b1_des = MX.sym('b1_des',3);
desired = [x_des; v_des; x2dot_des; b1_des];

% Position PID
Kp_pos = theta(1:3);
Kd_pos = theta(4:6);
Ki_pos = theta(7:9);
Kp_att = theta(10:12);
Kd_att = theta(13:15);

err_pos = x - x_des;
err_vel = v - v_des;
err_int = err_pos * dt;

A = -Kp_pos .* err_pos - Kd_pos .* err_vel - Ki_pos .* err_int ...
    + m * x2dot_des - m * 9.81 * [0;0;1];
b3c = A / sqrt(dot(A,A));
b2c = cross(b3c, b1_des); b2c = b2c / sqrt(dot(b2c,b2c));
b1c = cross(b2c, b3c);
Rc = [b1c, b2c, b3c];

Wc = zeros(3,1);
eR = 0.5 * vee(Rc' * R - R' * Rc);
eW = W - R' * Rc * Wc;

% Outputs
f_pid = m * dot(-A, R * [0; 0; 1]);
M_pid = -Kp_att .* eR - Kd_att .* eW + wedge(W) * J * W;
h = [f_pid; M_pid];

%% -------- Jacobians --------
grad_f_X = jacobian(f_dyn, X);
grad_f_u = jacobian(f_dyn, u);
grad_h_X = jacobian(h, X);
grad_h_theta = jacobian(h, theta);

%% -------- Function Wrapping --------
inputs_f = {X, u, dt, m, J};
inputs_h = {X, desired, theta, dt, m, J};

grad_f_X_fcn = Function('grad_f_X_fcn', inputs_f, {grad_f_X});
grad_f_u_fcn = Function('grad_f_u_fcn', inputs_f, {grad_f_u});
grad_h_X_fcn = Function('grad_h_X_fcn', inputs_h, {grad_h_X});
grad_h_theta_fcn = Function('grad_h_theta_fcn', inputs_h, {grad_h_theta});

%% -------- Codegen + Compilation --------
mkdir('mex'); cd('mex');
opts = struct('main', true, 'mex', true);
grad_f_X_fcn.generate('grad_f_X_fcn.c', opts);
grad_f_u_fcn.generate('grad_f_u_fcn.c', opts);
grad_h_X_fcn.generate('grad_h_X_fcn.c', opts);
grad_h_theta_fcn.generate('grad_h_theta_fcn.c', opts);
mex grad_f_X_fcn.c -largeArrayDims
mex grad_f_u_fcn.c -largeArrayDims
mex grad_h_X_fcn.c -largeArrayDims
mex grad_h_theta_fcn.c -largeArrayDims
cd('..');
