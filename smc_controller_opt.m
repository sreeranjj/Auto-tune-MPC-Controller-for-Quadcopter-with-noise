function [u, controller_state] = smc_controller_opt(commanded, state, controller_state, Ts)
% SMC_CONTROLLER Sliding Mode Controller for quadrotor control
%
% This version is modified to support optimization of controller gains.
% The Beta gains have been extracted from the inner_loop and outer_loop
% functions and moved to the controller_state structure for optimization.
%
% Inputs:
%   commanded      - Reference/commanded state vector in structure
%   state          - Current state from dynamics [position(3); velocity(3); angular_velocity(3); rotation_matrix(9)]
%   controller_state - Structure containing controller states
%   Ts            - Sampling time
%
% Outputs:
%   u              - Control inputs [thrust; moments]
%   controller_state - Updated controller state structure

    % Initialize controller state if not provided
    if nargin < 3 || isempty(controller_state)
        controller_state = initialize_controller_state();
    end
    
    % Split the state vector to match expected format for controller
    [x, v, R, omega] = split_to_states(state);
    
    % Convert rotation matrix to Euler angles for controller usage
    [phi, theta, psi] = rotmat_to_euler(R);
    
    % Construct the controller-compatible state vector
    % Format: [x; y; z; vx; vy; vz; phi; theta; psi; p; q; r]
    controller_state_vector = [
        x;              % position (3)
        v;              % velocity (3)
        phi; theta; psi; % euler angles (3)
        omega           % angular rates (3)
    ];
    
    % Run outer loop controller
    ref = outer_loop(commanded(1:2), controller_state.u1_d1, controller_state_vector, Ts, controller_state);
    
    % Update controller state with new filter states
    controller_state.dyodt = ref.dyodt;
    controller_state.dyodt2 = ref.dyodt2;
    
    % Build reference signal for inner loop
    rz_ref = commanded(3);
    ph_ref = ref.u(2);
    th_ref = ref.u(1);
    ps_ref = commanded(9);
    desired = [rz_ref; ph_ref; th_ref; ps_ref];
    
    % Run inner loop controller
    inner_result = inner_loop(desired, controller_state_vector, Ts, controller_state);
    
    % Update controller state with new filter states
    controller_state.dyidt = inner_result.dyidt;
    controller_state.dyidt2 = inner_result.dyidt2;
    
    % Save total thrust for the next iteration
    controller_state.u1_d1 = inner_result.u(1);
    
    % Return control input
    u = inner_result.u;
    u_max = [200; 10; 10; 10]; % Example max values for [thrust; roll_moment; pitch_moment; yaw_moment]
    u = min(max(u, -u_max), u_max); % Apply saturation element-wise
end

function controller_state = initialize_controller_state()
    % Initialize controller state structure with default gains
    % These default gains will be used if no optimization parameters are provided
    
    % Create default gains vector - same values as used in original controller
    default_gains = [
        2.0;   % K1_z (altitude)
        5.0;   % K1_phi (roll)
        5.0;   % K1_theta (pitch)
        1.0;   % K1_psi (yaw)
        1.0;   % K2_x (x position)
        1.0;   % K2_y (y position)
        11.0;  % Beta_z (altitude switching)
        5.0;   % Beta_phi (roll switching)
        5.0;   % Beta_theta (pitch switching)
        2.0;   % Beta_psi (yaw switching)
        15.0;  % Beta_x (x position switching)
        15.0   % Beta_y (y position switching)
    ];
    
    % Use the initialize_controller_state_with_gains function to ensure consistent initialization
    controller_state = initialize_controller_state_with_gains(default_gains);
end

function result = inner_loop(desired, state, Ts, controller_state)
    % Inner loop controller (attitude control)
    
    % Create the reference signal vector
    y = desired(:);
    
    % Update dirty derivatives using the CasADi-compatible implementation
    [ydot, dyidt_new] = dirtyDerivative_casadi(y, Ts, controller_state.dyidt);
    [yddot, dyidt2_new] = dirtyDerivative_casadi(ydot, Ts, controller_state.dyidt2);
    
    % Extract state components for inner loop control
    % We need rz, phi, theta, psi, vz, p, q, r
    rz = state(3);       % Z position
    vz = state(6);       % Z velocity
    phi = state(7);      % Roll
    theta = state(8);    % Pitch
    psi = state(9);      % Yaw
    p = state(10);       % Roll rate
    q = state(11);       % Pitch rate
    r = state(12);       % Yaw rate
    
    % Format state for inner loop control
    eta = [rz; phi; theta; psi];
    xi = [vz; p; q; r];
    
    % Build the inv(E(x)) matrix
    Einv = diag([-1, 1, 1, 1]);
    
    % Build the L(x) = inv(G(x)) matrix
    L = eye(4);
    L(1, 1) = controller_state.mass / (cos(phi) * cos(theta));
    L(2:4, 2:4) = controller_state.I;
    
    % fa function (returns xi)
    fa_eta_y = xi - ydot;
    
    % fb function
    omega = xi(2:4);
    fb_result = zeros(4, 1);
    fb_result(1) = controller_state.g;
    
    % Calculate cross product and matrix multiplication
    omega_cross_I_omega = cross(omega, controller_state.I * omega);
    fb_result(2:4) = -inv(controller_state.I) * omega_cross_I_omega;
    
    % continuous control to cancel known terms
    ueq = -Einv * (L * ((fb_result - yddot) + controller_state.K1 * (eta - y + fa_eta_y)));
    
    % Build the matrix of sliding surfaces
    SS = (xi - ydot) + controller_state.K1 * (eta - y);
    
    % Use the Beta gains from controller_state (for optimization)
    Beta = controller_state.Beta_inner;
    
    % Switching control with saturation to reduce chattering
    gamma = -Beta * sat(SS / 1);
    
    % Final control input
    u = ueq + Einv * gamma;
    
    % Return results
    result = struct('u', u, 'dyidt', dyidt_new, 'dyidt2', dyidt2_new);
end

function result = outer_loop(desired, u1, state, Ts, controller_state)
    % Outer loop controller (position control)
    
    % Check if thrust is zero
    if u1 == 0
        result = struct('u', [0; 0], 'dyodt', controller_state.dyodt, 'dyodt2', controller_state.dyodt2);
        return;
    end
    
    % Create the reference signal vector
    y = desired(:);
    
    % Update dirty derivatives using the CasADi-compatible implementation
    [ydot, dyodt_new] = dirtyDerivative_casadi(y, Ts, controller_state.dyodt);
    [yddot, dyodt2_new] = dirtyDerivative_casadi(ydot, Ts, controller_state.dyodt2);
    
    % Extract state components for outer loop control
    % We need rx, ry, vx, vy, psi
    rx = state(1);   % X position
    ry = state(2);   % Y position
    vx = state(4);   % X velocity
    vy = state(5);   % Y velocity
    psi = state(9);  % Yaw angle
    
    % Format state for outer loop control
    eta = [rx; ry];
    xi = [vx; vy];
    
    % Build the inv(E(x)) matrix
    R = [cos(psi), sin(psi); -sin(psi), cos(psi)];
    Einv = R' * diag([-1.0/u1, 1.0/u1]);
    
    % Build the L(x) = inv(G(x)) matrix
    L = controller_state.mass * eye(2);
    
    % fa function (returns xi)
    fa_eta_y = xi - ydot;
    
    % fb function (returns zeros for this loop)
    fb_result = zeros(2, 1);
    
    % continuous control to cancel known terms
    ueq = -Einv * (L * ((fb_result - yddot) + controller_state.K2 * (eta - y + fa_eta_y)));
    
    % Build the matrix of sliding surfaces
    SS = (xi - ydot) + controller_state.K2 * (eta - y);
    
    % Use the Beta gains from controller_state (for optimization)
    Beta = controller_state.Beta_outer;
    
    % Switching control with saturation to reduce chattering
    gamma = -Beta * sat(SS / 1);
    
    % Final control input
    u = ueq + Einv * gamma;
    
    % Return results
    result = struct('u', u, 'dyodt', dyodt_new, 'dyodt2', dyodt2_new);
end

function y = sat(x)
    % Smooth saturation function using tanh to replace the signum function
    % and reduce control chattering
    
    % Smoothing parameter (higher values make the transition sharper)
    k = 1000;
    
    % Apply tanh smooth approximation of sign function
    y = tanh(k * x);
    
    % Note: tanh(k*x) smoothly transitions from -1 to 1 as x goes from
    % negative to positive. The parameter k controls the sharpness of
    % the transition - larger values approach the sign function.
end

% Helper function to split state vector into components
function [x, v, R, omega] = split_to_states(X)
    % Split state vector into components
    x = X(1:3);          % Position
    v = X(4:6);          % Velocity
    omega = X(7:9);      % Angular velocity
    R = reshape(X(10:18), 3, 3);  % Rotation matrix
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

function [dy, filter_state] = dirtyDerivative_casadi(y, Ts, filter_state)
    % Implementation of the dirty derivative filter compatible with optimization
    % This is a replacement for your original dirtyDerivative function
    
    % Get filter parameters
    tau = filter_state.tau;
    
    % Initialize filter state if first call
    if isempty(filter_state.x_d1)
        filter_state.x_d1 = y;
        filter_state.dxdt = zeros(size(y));
    end
    
    % First-order filter for derivative calculation
    alpha = Ts/(tau + Ts);
    
    % Raw derivative
    dxdt_raw = (y - filter_state.x_d1)/Ts;
    
    % Filtered derivative
    dxdt = (1-alpha) * filter_state.dxdt + alpha * dxdt_raw;
    
    % Update filter state
    filter_state.x_d1 = y;
    filter_state.dxdt = dxdt;
    
    % Return filtered derivative and updated filter state
    dy = dxdt;
end

function [dX] = dynamics(t, X, u, param)
    % Quadrotor dynamics function for ODE integration
    % X = [position(3); velocity(3); angular_velocity(3); rotation_matrix(9)]
    % u = [thrust; moment_x; moment_y; moment_z]
    
    % Extract parameters
    m = param.m;  % Mass
    J = param.J;  % Inertia tensor
    g = param.g;  % Gravity
    
    % Extract states
    position = X(1:3);
    velocity = X(4:6);
    omega = X(7:9);
    R = reshape(X(10:18), 3, 3);
    
    % Extract control inputs
    thrust = u(1);
    moment = u(2:4);
    
    % Compute forces in world frame
    gravity = [0; 0; -g];
    
    % Thrust force in body frame is along the z-axis
    thrust_body = [0; 0; thrust];
    
    % Convert thrust to world frame
    thrust_world = R * thrust_body;
    
    % Total acceleration
    acceleration = gravity + thrust_world / m;
    
    % Rotational dynamics
    % omega_dot = J^(-1) * (moment - omega × (J * omega))
    omega_dot = J \ (moment - cross(omega, J * omega));
    
    % Rotation matrix kinematics
    % R_dot = R * skew(omega)
    skew_omega = [0, -omega(3), omega(2); 
                 omega(3), 0, -omega(1); 
                 -omega(2), omega(1), 0];
    R_dot = R * skew_omega;
    
    % Construct state derivative vector
    dX = zeros(18, 1);
    dX(1:3) = velocity;
    dX(4:6) = acceleration;
    dX(7:9) = omega_dot;
    dX(10:18) = reshape(R_dot, 9, 1);
end