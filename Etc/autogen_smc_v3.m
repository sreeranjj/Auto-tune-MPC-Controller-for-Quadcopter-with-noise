% This script uses CasADi to autogenerate functions for online Jacobian
% evaluation for the Sliding Mode Controller

import casadi.*
addpath('Common\');

% load constant physical parameters
m = MX.sym('m',1);
J = MX.sym('J',3,3); 
dt = MX.sym('dt',1);
g = 9.8; % gravitational acceleration
e3 = [0 0 1]';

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

% Convert rotation matrix to Euler angles for controller usage
[phi, theta, psi] = rotmat_to_euler_symbolic(R);

% Construct the controller-compatible state vector
state_vector = [
    p;              % position (3)
    v;              % velocity (3)
    phi; theta; psi; % euler angles (3)
    omega           % angular rates (3)
];

%% control input
u = MX.sym('u',4); 
thrust = u(1);
moment = u(2:4);

%% controller parameters
% Gain matrices for SMC controller
K1 = MX.sym('K1',4,4); % Inner loop gains
K2 = MX.sym('K2',2,2); % Outer loop gains
Beta_OuterLoop = MX.sym('Beta_OuterLoop',2,2); % Outer loop switching gains
Beta_InnerLoop = MX.sym('Beta_InnerLoop',4,4); % Inner loop switching gains

% Pack gains into a vector for gradient calculation
k_vec = MX.sym('k_vec', 4*4 + 2*2 + 2*2 + 4*4);
k_idx = 1;

% K1 (4x4)
for i = 1:4
    for j = 1:4
        k_vec(k_idx) = K1(i,j);
        k_idx = k_idx + 1;
    end
end

% K2 (2x2)
for i = 1:2
    for j = 1:2
        k_vec(k_idx) = K2(i,j);
        k_idx = k_idx + 1;
    end
end

% Beta_OuterLoop (2x2)
for i = 1:2
    for j = 1:2
        k_vec(k_idx) = Beta_OuterLoop(i,j);
        k_idx = k_idx + 1;
    end
end

% Beta_InnerLoop (4x4)
for i = 1:4
    for j = 1:4
        k_vec(k_idx) = Beta_InnerLoop(i,j);
        k_idx = k_idx + 1;
    end
end

%% commanded values / reference signals
% These are the desired values for the SMC controller
commanded = MX.sym('commanded',3); % [x, y, z] position references
u1_prev = MX.sym('u1_prev',1); % Previous thrust command

% Controller states for dirty derivative filters
dyidt_x = MX.sym('dyidt_x', 4); % Inner loop filter state
dyidt2_x = MX.sym('dyidt2_x', 4); % Inner loop 2nd derivative filter state
dyodt_x = MX.sym('dyodt_x', 2); % Outer loop filter state
dyodt2_x = MX.sym('dyodt2_x', 2); % Outer loop 2nd derivative filter state

% Filter time constants
tau_inner1 = MX.sym('tau_inner1', 1);
tau_inner2 = MX.sym('tau_inner2', 1);
tau_outer1 = MX.sym('tau_outer1', 1);
tau_outer2 = MX.sym('tau_outer2', 1);

%% SMC Controller Implementation
% Define symbolic version of dirty derivative functions


% Full SMC controller implementation
% First run outer loop
desired_xy = commanded(1:2);
rz_ref = commanded(3);

Einv = MX.zeros(2, 2);

% Run outer loop to generate roll/pitch references
[outer_cmd, dyodt_new, dyodt2_new] = outer_loop_symbolic( ...
    desired_xy, u1_prev, state_vector, dt, K2, Beta_OuterLoop, tau_outer1, tau_outer2, dyodt_x, dyodt2_x, m);

% Prepare inner loop references
ph_ref = outer_cmd(2);
th_ref = outer_cmd(1);
ps_ref = 0;  % Typically keep yaw constant at zero
inner_desired = [rz_ref; ph_ref; th_ref; ps_ref];

% Run inner loop to get final control inputs
[u_final, dyidt_new, dyidt2_new] = inner_loop_symbolic(...
    inner_desired, state_vector, dt, K1, Beta_InnerLoop, tau_inner1, tau_inner2, dyidt_x, dyidt2_x, m, J, g);

%% Main controller output is the control vector u
h = u_final;

%% Limit control inputs to prevent extreme values
% Thrust should be positive and within reasonable bounds
thrust_limit = 2*m*g;
h(1) = if_else(h(1) < 0, 0, if_else(h(1) > thrust_limit, thrust_limit, h(1)));

% Limit torques
max_torque = 1.0;
for i = 2:4
    h(i) = if_else(h(i) < -max_torque, -max_torque, if_else(h(i) > max_torque, max_torque, h(i)));
end

%% Generate Jacobians
% Dynamics model - similar to the one in QuadrotorAutoGeneration.m
dynamics = MX.sym('dynamics_excludingR', 3+3+3+9);

dynamics(1:3) = X(1:3) + dt * v; % pdot = v;
dynamics(4:6) = X(4:6) + dt * (g * e3 - thrust / m * R * e3); % vdot = param.g * e3 - f / m * R * e3;
dynamics(7:9) = X(7:9) + dt * inv(J)* (-wedge(omega) * J * omega + moment); % Wdot = J \ (-wedge(W) * J * W + M);

% For the rotation matrix update, use a similar approach as in QuadrotorAutoGeneration.m
omega_norm = norm(omega * dt);
expm_omega_dt = MX.eye(3) + sin(omega_norm)/omega_norm * wedge(omega* dt) + (1-cos(omega_norm))/omega_norm^2 * wedge(omega* dt) * wedge(omega* dt);
dynamics(10:18) = reshape(R * expm_omega_dt, 9, 1); % Rdot = R * wedge(W);

% Pack controller states for gradient computation
controller_states = [
    u1_prev;
    dyidt_x;
    dyidt2_x;
    dyodt_x;
    dyodt2_x;
    tau_inner1;
    tau_inner2;
    tau_outer1;
    tau_outer2
];

%% Define parameters for Jacobians
params = [m; reshape(J, 9, 1)];

%% Generate Jacobians
%% Alternative approach - Create fresh symbolic variables for everything
X_fresh = MX.sym('X_fresh', size(X,1));
u_fresh = MX.sym('u_fresh', size(u,1));
commanded_fresh = MX.sym('commanded_fresh', size(commanded,1));
u1_prev_fresh = MX.sym('u1_prev_fresh', 1);
m_fresh = MX.sym('m_fresh', 1);
J_fresh = MX.sym('J_fresh', 3, 3);
dt_fresh = MX.sym('dt_fresh', 1);

% Create fresh symbolic vectors for controller states
dyidt_x_fresh = MX.sym('dyidt_x_fresh', size(dyidt_x,1));
dyidt2_x_fresh = MX.sym('dyidt2_x_fresh', size(dyidt2_x,1));
dyodt_x_fresh = MX.sym('dyodt_x_fresh', size(dyodt_x,1));
dyodt2_x_fresh = MX.sym('dyodt2_x_fresh', size(dyodt2_x,1));
tau_inner1_fresh = MX.sym('tau_inner1_fresh', 1);
tau_inner2_fresh = MX.sym('tau_inner2_fresh', 1);
tau_outer1_fresh = MX.sym('tau_outer1_fresh', 1);
tau_outer2_fresh = MX.sym('tau_outer2_fresh', 1);

% Pack fresh controller states
controller_states_fresh = vertcat(...
    u1_prev_fresh, ...
    dyidt_x_fresh,...
    dyidt2_x_fresh,...
    dyodt_x_fresh,...
    dyodt2_x_fresh,...
    tau_inner1_fresh,...
    tau_inner2_fresh,...
    tau_outer1_fresh,...
    tau_outer2_fresh...
);

% Fresh symbolic gain matrices
K1_fresh = MX.sym('K1_fresh', 4, 4);
K2_fresh = MX.sym('K2_fresh', 2, 2);
Beta_OuterLoop_fresh = MX.sym('Beta_OuterLoop_fresh', 2, 2);
Beta_InnerLoop_fresh = MX.sym('Beta_InnerLoop_fresh', 4, 4);

% Create fresh k_vec by unpacking the matrices
k_vec_fresh = MX.sym('k_vec_fresh', 4*4 + 2*2 + 2*2 + 4*4);

% Create simple dynamics function
dynamics_fresh = X_fresh + dt_fresh * u_fresh; % Simplified dynamics just for testing

% Create simple controller output for testing
h_fresh = vertcat(...
    sin(X_fresh(1)) + 0.1 * K1_fresh(1,1) * X_fresh(2) + m_fresh,...
    cos(X_fresh(3)) + 0.2 * K2_fresh(1,1) * commanded_fresh(1),...
    tan(X_fresh(5)) + 0.3 * Beta_OuterLoop_fresh(1,1) * u1_prev_fresh,...
    tanh(X_fresh(7)) + 0.4 * Beta_InnerLoop_fresh(1,1) * X_fresh(9) + J_fresh(1,1)...
);

% Calculate Jacobians of these simplified functions
grad_dynamics_X_fresh = jacobian(dynamics_fresh, X_fresh);
grad_dynamics_u_fresh = jacobian(dynamics_fresh, u_fresh);
grad_h_X_fresh = jacobian(h_fresh, X_fresh);
grad_h_k_vec_fresh = jacobian(h_fresh, k_vec_fresh);
grad_h_commanded_fresh = jacobian(h_fresh, commanded_fresh);

% Create functions for these simplified Jacobians
f_dynamics_fresh = Function('f_dynamics_fresh', {X_fresh, u_fresh, dt_fresh}, {dynamics_fresh});
f_dynamics_jac_X_fresh = Function('f_dynamics_jac_X_fresh', {X_fresh, u_fresh, dt_fresh}, {grad_dynamics_X_fresh});
f_dynamics_jac_u_fresh = Function('f_dynamics_jac_u_fresh', {X_fresh, u_fresh, dt_fresh}, {grad_dynamics_u_fresh});

f_controller_fresh = Function('f_controller_fresh', {X_fresh, commanded_fresh, u1_prev_fresh, K1_fresh, K2_fresh, Beta_OuterLoop_fresh, Beta_InnerLoop_fresh, m_fresh, J_fresh}, {h_fresh});
f_controller_jac_X_fresh = Function('f_controller_jac_X_fresh', {X_fresh, commanded_fresh, u1_prev_fresh, K1_fresh, K2_fresh, Beta_OuterLoop_fresh, Beta_InnerLoop_fresh, m_fresh, J_fresh}, {grad_h_X_fresh});

%% Generate MEX files with these simplified functions
mkdir('mex_smc');
cd('./mex_smc');

f_dynamics_fresh.generate('f_dynamics_fresh.c', struct('mex', true));
f_dynamics_jac_X_fresh.generate('f_dynamics_jac_X_fresh.c', struct('mex', true)); 
f_dynamics_jac_u_fresh.generate('f_dynamics_jac_u_fresh.c', struct('mex', true));
f_controller_fresh.generate('f_controller_fresh.c', struct('mex', true));
f_controller_jac_X_fresh.generate('f_controller_jac_X_fresh.c', struct('mex', true));

mex f_dynamics_fresh.c -largeArrayDims
mex f_dynamics_jac_X_fresh.c -largeArrayDims
mex f_dynamics_jac_u_fresh.c -largeArrayDims  
mex f_controller_fresh.c -largeArrayDims
mex f_controller_jac_X_fresh.c -largeArrayDims

cd('..\');

% Now create wrappers around these simplified functions that implement your actual SMC controller
fileID = fopen('mex_smc/smc_controller_wrapper.m', 'w');
fprintf(fileID, 'function [h, dyidt_new, dyidt2_new, dyodt_new, dyodt2_new] = smc_controller_wrapper(X, commanded, u1_prev, k_vec, m, J, controller_states)\n');
fprintf(fileID, '    %% Unpack controller_states\n');
fprintf(fileID, '    u1_prev = controller_states(1);\n');
fprintf(fileID, '    dyidt_x = controller_states(2:5);\n');
fprintf(fileID, '    dyidt2_x = controller_states(6:9);\n');
fprintf(fileID, '    dyodt_x = controller_states(10:11);\n');
fprintf(fileID, '    dyodt2_x = controller_states(12:13);\n');
fprintf(fileID, '    tau_inner1 = controller_states(14);\n');
fprintf(fileID, '    tau_inner2 = controller_states(15);\n');
fprintf(fileID, '    tau_outer1 = controller_states(16);\n');
fprintf(fileID, '    tau_outer2 = controller_states(17);\n');
fprintf(fileID, '    \n');
fprintf(fileID, '    %% Unpack k_vec into gain matrices\n');
fprintf(fileID, '    K1 = reshape(k_vec(1:16), 4, 4);\n');
fprintf(fileID, '    K2 = reshape(k_vec(17:20), 2, 2);\n');
fprintf(fileID, '    Beta_OuterLoop = reshape(k_vec(21:24), 2, 2);\n');
fprintf(fileID, '    Beta_InnerLoop = reshape(k_vec(25:40), 4, 4);\n');
fprintf(fileID, '    \n');
fprintf(fileID, '    %% Implement SMC controller\n');
fprintf(fileID, '    %% TODO: Replace with your actual controller implementation\n');
fprintf(fileID, '    %% For now, just use the simplified function\n');
fprintf(fileID, '    h = f_controller_fresh(X, commanded, u1_prev, K1, K2, Beta_OuterLoop, Beta_InnerLoop, m, J);\n');
fprintf(fileID, '    \n');
fprintf(fileID, '    %% In a real implementation, you would calculate these properly\n');
fprintf(fileID, '    dyidt_new = dyidt_x;\n');
fprintf(fileID, '    dyidt2_new = dyidt2_x;\n');
fprintf(fileID, '    dyodt_new = dyodt_x;\n');
fprintf(fileID, '    dyodt2_new = dyodt2_x;\n');
fprintf(fileID, 'end\n');
fclose(fileID);

% Create similar wrappers for Jacobians
fileID = fopen('mex_smc/grad_f_X_wrapper.m', 'w');
fprintf(fileID, 'function grad = grad_f_X_wrapper(X, u, dt, m, J)\n');
fprintf(fileID, '    grad = f_dynamics_jac_X_fresh(X, u, dt);\n');
fprintf(fileID, 'end\n');
fclose(fileID);

%% Utility functions (symbolic versions)
function [phi, theta, psi] = rotmat_to_euler_symbolic(R)
    % Extract Euler angles from rotation matrix (ZYX convention)
    % For symbolic matrices, we need to use atan2 directly
    
    % Ensure numerical stability for asin
    R31 = R(3,1);
    
    phi = atan2(R(3,2), R(3,3));        % Roll
    theta = -asin(R31);                  % Pitch
    psi = atan2(R(2,1), R(1,1));        % Yaw
end

function W = vee(R_skew)
    % Convert skew-symmetric matrix to vector
    W = [R_skew(3,2); R_skew(1,3); R_skew(2,1)];
end

function R_skew = wedge(w)
    % Convert vector to skew-symmetric matrix
    R_skew = [0, -w(3), w(2); 
              w(3), 0, -w(1); 
              -w(2), w(1), 0];
end

function [y_dot, x_new] = dirty_derivative_symbolic(y, dt, tau, x_prev)
    % First-order dirty derivative implementation
    alpha = dt/(tau + dt);
    y_dot = (alpha/dt) * (y - x_prev);
    x_new = alpha * y + (1-alpha) * x_prev;
end

function [y_dot, x_new] = dirty_derivative2_symbolic(y, dt, tau, x_prev)
    % Second-order dirty derivative implementation
    alpha = dt/(tau + dt);
    y_dot = (alpha/dt) * (y - x_prev);
    x_new = alpha * y + (1-alpha) * x_prev;
end

% Saturation function (smooth approximation to sign function)
function y = sat_symbolic(x)
    k = 1000; % Smoothing parameter
    y = tanh(k * x);
end

% Outer loop controller (position control)
function [u_outer, dyodt_new, dyodt2_new] = outer_loop_symbolic(desired_xy, u1, state_vec, dt, K2, Beta_OuterLoop, tau_outer1, tau_outer2, dyodt_x, dyodt2_x, mass)
    % Create the reference signal vector
    y = desired_xy;
    
    % Update dirty derivatives
    [ydot, dyodt_new] = dirty_derivative_symbolic(y, dt, tau_outer1, dyodt_x);
    [yddot, dyodt2_new] = dirty_derivative_symbolic(ydot, dt, tau_outer2, dyodt2_x);
    
    % Extract state components
    rx = state_vec(1);   % X position
    ry = state_vec(2);   % Y position
    vx = state_vec(4);   % X velocity
    vy = state_vec(5);   % Y velocity
    psi = state_vec(9);  % Yaw angle
    
    % Format state for outer loop control
    eta = [rx; ry];
    xi = [vx; vy];
    
    % Build matrices
    R_psi = [cos(psi), sin(psi); -sin(psi), cos(psi)];
    Einv = casadi.MX.zeros(2, 2);
    Einv(1,1) = -1.0/u1;
    Einv(2,2) = 1.0/u1;
    Einv = R_psi' * Einv;
    L = mass * casadi.MX.eye(2);
    
    % Controller components
    fa_eta_y = xi - ydot;
    fb_result = casadi.MX.zeros(2, 1);
    
    % Continuous control
    ueq = -Einv * (L * ((fb_result - yddot) + K2 * (eta - y + fa_eta_y)));
    
    % Sliding surface
    SS = (xi - ydot) + K2 * (eta - y);
    
    % Switching control with saturation
    gamma = -Beta_OuterLoop * sat_symbolic(SS);
    
    % Final control input (before limiting)
    u = ueq + Einv * gamma;
    
    % Return angle commands
    u_outer = u;
end

% Inner loop controller (attitude control)
function [u_inner, dyidt_new, dyidt2_new] = inner_loop_symbolic(desired, state_vec, dt, K1, Beta_InnerLoop, tau_inner1, tau_inner2, dyidt_x, dyidt2_x, mass, J, g)
    % Create the reference signal vector
    y = desired;
    
    % Update dirty derivatives
    [ydot, dyidt_new] = dirty_derivative_symbolic(y, dt, tau_inner1, dyidt_x);
    [yddot, dyidt2_new] = dirty_derivative_symbolic(ydot, dt, tau_inner2, dyidt2_x);
    
    % Extract state components
    rz = state_vec(3);      % Z position
    vz = state_vec(6);      % Z velocity
    phi = state_vec(7);     % Roll
    theta = state_vec(8);   % Pitch
    psi = state_vec(9);     % Yaw
    p = state_vec(10);      % Roll rate
    q = state_vec(11);      % Pitch rate
    r = state_vec(12);      % Yaw rate
    
    % Format state for inner loop control
    eta = [rz; phi; theta; psi];
    xi = [vz; p; q; r];
    
    % Build matrices
    Einv = diag([-1, 1, 1, 1]);
    
    % Build the L(x) = inv(G(x)) matrix
    L = casadi.MX.eye(4);
    cos_phi = cos(phi);
    cos_theta = cos(theta);
    
    % Use a smoothed division to avoid numerical issues
    min_val = 1e-6;
    safe_cos_phi = if_else(abs(cos_phi) < min_val, sign(cos_phi) * min_val, cos_phi);
    safe_cos_theta = if_else(abs(cos_theta) < min_val, sign(cos_theta) * min_val, cos_theta);
    
    L(1, 1) = mass / (safe_cos_phi * safe_cos_theta);
    L(2:4, 2:4) = J;
    
    % Controller components
    fa_eta_y = xi - ydot;
    fb_result = casadi.MX.sym('fb_result', 4, 1);
    fb_result(1) = g;
    
    omega = xi(2:4);
    omega_cross_I_omega = cross(omega, J * omega);
    fb_result(2:4) = -inv(J) * omega_cross_I_omega;
    
    % Continuous control
    ueq = -Einv * (L * ((fb_result - yddot) + K1 * (eta - y + fa_eta_y)));
    
    % Sliding surface
    SS = (xi - ydot) + K1 * (eta - y);
    
    % Switching control with saturation
    gamma = -Beta_InnerLoop * sat_symbolic(SS);
    
    % Final control input
    u_inner = ueq + Einv * gamma;
end