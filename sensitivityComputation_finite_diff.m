function [dxdtheta_next, dhdtheta_current] = sensitivityComputation_finite_diff(dxdtheta_current, X, u, desired, param, k_vec)
% This function computes the sensitivity of quadrotor dynamics wrt SMC
% controller parameters using finite differences for better accuracy
%
% Inputs:
%   dxdtheta_current - Current state sensitivity matrix
%   X                - Current state
%   u                - Current control input
%   desired          - Desired state
%   param            - System parameters
%   k_vec            - Controller gain vector
%
% Outputs:
%   dxdtheta_next    - Next state sensitivity matrix
%   dhdtheta_current - Control input sensitivity matrix

% Ensure desired is a 6x1 vector [position(3); velocity(3)]
if ~isnumeric(desired)
    desired_vec = [desired.x; desired.v];
else
    desired_vec = desired;
end

% Check for NaN or Inf values
if any(isnan(X)) || any(isnan(u)) || any(isnan(desired_vec)) || any(isnan(dxdtheta_current(:))) || ...
   any(isinf(X)) || any(isinf(u)) || any(isinf(desired_vec)) || any(isinf(dxdtheta_current(:)))
    warning('NaN or Inf detected in sensitivity computation inputs. Using zeros for gradients.');
    dxdtheta_next = zeros(size(dxdtheta_current));
    dhdtheta_current = zeros(length(u), size(dxdtheta_current, 2));
    return;
end

try
    % Step 1: Compute df/dX and df/du using CasADi Jacobians or finite differences
    % These are the dynamics Jacobians which should be more reliable
    
    % Get Jacobians from the auto-generated functions
    dfdX = full(grad_f_X_fcn(X, u, param.dt, param.m, param.J));
    dfdu = full(grad_f_u_fcn(X, u, param.dt, param.m, param.J));
    
    % Step 2: Compute dh/dtheta using finite differences
    % This directly approximates how controller parameters affect control outputs
    
    % Define small perturbation size
    eps = 1e-5;
    
    % Initialize matrices
    dhdtheta = zeros(length(u), length(k_vec));
    
    % Initialize controller state
    controller_state = initialize_controller_state(param.m, param.J, vector_to_struct_gain(k_vec));
    
    % Loop through each parameter
    for i = 1:length(k_vec)
        % Create perturbed parameter vector
        k_vec_perturbed = k_vec;
        k_vec_perturbed(i) = k_vec(i) + eps;
        
        % Convert vector to struct for controller
        struct_gain = vector_to_struct_gain(k_vec_perturbed);
        
        % Compute perturbed control input
        [u_perturbed, ~] = smc_controller_casadi(desired, X, controller_state, param.dt, param.m, param.J, struct_gain);
        
        % Compute approximate partial derivative
        dhdtheta(:, i) = (u_perturbed - u) / eps;
    end
    
    % Step 3: Compute dh/dX using finite differences
    dhdX = zeros(length(u), length(X));
    
    % Get original struct_gain
    struct_gain = vector_to_struct_gain(k_vec);
    
    % Loop through each state variable
    for i = 1:length(X)
        % Create perturbed state vector
        X_perturbed = X;
        X_perturbed(i) = X(i) + eps;
        
        % Compute perturbed control input
        [u_perturbed, ~] = smc_controller_casadi(desired, X_perturbed, controller_state, param.dt, param.m, param.J, struct_gain);
        
        % Compute approximate partial derivative
        dhdX(:, i) = (u_perturbed - u) / eps;
    end
    
    % Step 4: Compute next state sensitivity
    dxdtheta_next = (dfdX + dfdu * dhdX) * dxdtheta_current + dfdu * dhdtheta;
    dhdtheta_current = dhdX * dxdtheta_current + dhdtheta;
    
    % Step 5: Ensure results are valid
    if any(isnan(dxdtheta_next(:))) || any(isnan(dhdtheta_current(:))) || ...
       any(isinf(dxdtheta_next(:))) || any(isinf(dhdtheta_current(:)))
        warning('NaN or Inf detected in sensitivity results. Using zeros for gradients.');
        dxdtheta_next = zeros(size(dxdtheta_current));
        dhdtheta_current = zeros(length(u), size(dxdtheta_current, 2));
    end
catch ME
    % Handle any errors
    warning('Error in sensitivity computation: %s\nUsing zeros for gradients.', ME.message);
    dxdtheta_next = zeros(size(dxdtheta_current));
    dhdtheta_current = zeros(length(u), size(dxdtheta_current, 2));
end

% Clip extreme values for numerical stability
max_sensitivity = 1e5;
dxdtheta_next(abs(dxdtheta_next) > max_sensitivity) = ...
    sign(dxdtheta_next(abs(dxdtheta_next) > max_sensitivity)) * max_sensitivity;
dhdtheta_current(abs(dhdtheta_current) > max_sensitivity) = ...
    sign(dhdtheta_current(abs(dhdtheta_current) > max_sensitivity)) * max_sensitivity;
end

function struct_gain = vector_to_struct_gain(k_vec)
% Convert gain vector to gain structure
struct_gain = struct();
struct_gain.K1 = diag(k_vec(1:4));
struct_gain.K2 = diag(k_vec(5:6));
struct_gain.Beta_OuterLoop = diag(k_vec(7:8));
struct_gain.Beta_InnerLoop = diag(k_vec(9:12));
end