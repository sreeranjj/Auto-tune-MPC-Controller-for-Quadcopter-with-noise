function [u, controller_state] = smc_controller_modified(commanded_struct, state, controller_state,Ts,m, J, struct_gain)
% SMC_CONTROLLER Sliding Mode Controller for quadrotor control
%
% This implementation of SMC includes the ability to track reference signals
% and utilizes a saturation function instead of the naive signum function
% for the switching component of the controller.
%
% Inputs:
%   commanded      - Reference/commanded state vector
%   state          - Current state from dynamics [position(3); velocity(3); angular_velocity(3); rotation_matrix(9)]
%   controller_state - Structure containing controller states
%                    - this can be empty
%   Ts            - Sampling time
%
% Outputs:
%   u              - Control inputs [thrust; moments]
%   controller_state - Updated controller state structure
    

    % Initialize controller state if not provided
    if nargin < 3 || isempty(controller_state)
        controller_state = initialize_controller_state(m,J,struct_gain);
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

    % unpack commanded_struct
    %commanded = [];
    %commanded(1:3) = commanded_struct.x;
    %commanded(4:6) = commanded_struct.v;
    % hard coded this :)
    % first two angles doesn't really matter
    % set yaw to 0 - from the commanded file
    %commanded(7:9) = [0,0,0];

    % Run outer loop controller
    ref = outer_loop(commanded_struct.x(1:2), controller_state.u1_d1, controller_state_vector, Ts, controller_state);
    
    % Update controller state with new filter states
    controller_state.dyodt = ref.dyodt;
    controller_state.dyodt2 = ref.dyodt2;
    
    % Build reference signal for inner loop
    %rz_ref = commanded(3);
    rz_ref = commanded_struct.x(3);
    ph_ref = ref.u(2);
    th_ref = ref.u(1);
    %ps_ref = commanded(9);
    ps_ref = 0;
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
end

function controller_state = initialize_controller_state(m,J,struct_gain)
    % Initialize controller state structure
    controller_state = struct();
    
    % Dirty derivative filters
    controller_state.dyidt = struct('tau', 0.0125, 'order', 1, 'x_d1', [], 'dxdt', []);
    controller_state.dyidt2 = struct('tau', 0.025, 'order', 2, 'x_d1', [], 'dxdt', []);
    controller_state.dyodt = struct('tau', 0.025, 'order', 1, 'x_d1', [], 'dxdt', []);
    controller_state.dyodt2 = struct('tau', 0.05, 'order', 2, 'x_d1', [], 'dxdt', []);
    
    % Previous thrust
    controller_state.u1_d1 = 0;
    
    % Physical parameters
    controller_state.g = 9.81;
    controller_state.mass = m;
    controller_state.I = J;
    
    % Control gains
    %controller_state.K1 = diag([2, 5, 5, 1]);
    %controller_state.K2 = diag([1, 1]);
    controller_state.K1 = struct_gain.K1;
    controller_state.K2 = struct_gain.K2;
    controller_state.Beta_OuterLoop = struct_gain.Beta_OuterLoop;
    controller_state.Beta_InnerLoop = struct_gain.Beta_InnerLoop;
    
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
    phi = state(7)      % Roll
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
    L(1, 1) = controller_state.mass / ( cos(phi) *  cos(theta));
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
    
    % Gains
    %Beta = diag([11, 5, 5, 2]);
    Beta = controller_state.Beta_InnerLoop;
    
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
    R = [ cos(psi),  sin(psi); - sin(psi),  cos(psi)];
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
    
    % Gains
    %Beta = diag([15, 15]);
    Beta = controller_state.Beta_OuterLoop;
    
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
    k = 1000; % fix this value for now
    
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
    phi =  atan2(R(3,2), R(3,3));        % Roll
    theta = - asin(R(3,1));              % Pitch
    psi =  atan2(R(2,1), R(1,1));        % Yaw
end