function [dXdphi, dudphi] = sensitivityComputation(sensitivity, X_ext, ref, u1_prev, m, J, gains, Ts)
% SENSITIVITYCOMPUTATION Computes state and control sensitivity for SMC controller
%
% This function propagates the sensitivity of the system state and control input
% with respect to the controller parameters (gains) at each sample time.
%
% Inputs:
%   sensitivity - Current sensitivity matrix (dX/dphi from previous time step)
%   X_ext       - Extended state vector [position(3); velocity(3); angular_velocity(3); rotation_matrix(9)]
%   ref         - Reference position [x; y; z]
%   u1_prev     - Previous thrust value
%   m           - Quadrotor mass
%   J           - Inertia matrix
%   gains       - Controller gains [K1; K2; Beta_OuterLoop; Beta_InnerLoop]
%   Ts          - Sample time
%
% Outputs:
%   dXdphi     - Sensitivity of state with respect to parameters (updated)
%   dudphi     - Sensitivity of control input with respect to parameters

%% Preprocess inputs for numerical stability
try
    % Ensure u1_prev is not too small (avoid division by near-zero)
    u1_prev = max(u1_prev, 1e-3);
    
    % Check dimensions to avoid index errors
    if length(X_ext) < 18
        warning('X_ext has insufficient elements. Expected 18, got %d', length(X_ext));
        dXdphi = zeros(size(sensitivity));
        dudphi = zeros(4, size(sensitivity, 2));
        return;
    end
    
    if length(ref) < 3
        warning('ref has insufficient elements. Expected 3, got %d', length(ref));
        dXdphi = zeros(size(sensitivity));
        dudphi = zeros(4, size(sensitivity, 2));
        return;
    end
    
    if size(J, 1) < 3 || size(J, 2) < 3
        warning('J has incorrect dimensions. Expected 3x3, got %dx%d', size(J, 1), size(J, 2));
        dXdphi = zeros(size(sensitivity));
        dudphi = zeros(4, size(sensitivity, 2));
        return;
    end
    
    % Ensure the rotation matrix is valid
    R_original = reshape(X_ext(10:18), 3, 3);
    if any(isnan(R_original(:))) || det(R_original) < 0.1 || norm(R_original) < 0.5
        % Fix the rotation matrix using SVD
        try
            [U, ~, V] = svd(R_original);
            R_fixed = U * V';
            X_ext(10:18) = reshape(R_fixed, 9, 1);
        catch
            % If SVD fails, use identity matrix
            X_ext(10:18) = reshape(eye(3), 9, 1);
        end
    end
    
    % Clip extreme velocity and angular velocity values
    max_vel = 10; % m/s
    max_ang_vel = 5; % rad/s
    X_ext(4:6) = min(max(X_ext(4:6), -max_vel), max_vel);
    X_ext(7:9) = min(max(X_ext(7:9), -max_ang_vel), max_ang_vel);
    
    % Ensure reference is within reasonable bounds
    max_ref = 10; % m
    ref = min(max(ref, -max_ref), max_ref);
    
    % Make sure gains are positive
    gains = max(gains, 0.001);
    
    %% Collect controller inputs
    controller_inputs = {X_ext, ref, u1_prev, m, J, gains};
    
    %% Evaluate the Jacobians
    try
        % Jacobian of control w.r.t. extended state
        dhdX = grad_u_X_ext_fcn(controller_inputs{:});
        dhdX = full(dhdX);
        
        % Replace NaN values in dhdX with zeros to avoid propagating NaNs
        if any(any(isnan(dhdX)))
            fprintf('Replacing %d NaN values in dhdX with zeros\n', sum(sum(isnan(dhdX))));
            dhdX(isnan(dhdX)) = 0;
        end
        
        % Jacobian of control w.r.t. gains
        dhdtheta = grad_u_gains_fcn(controller_inputs{:});
        dhdtheta = full(dhdtheta);
        
        % Replace NaN values in dhdtheta with zeros
        if any(any(isnan(dhdtheta)))
            fprintf('Replacing %d NaN values in dhdtheta with zeros\n', sum(sum(isnan(dhdtheta))));
            dhdtheta(isnan(dhdtheta)) = 0;
        end
        
        % Calculate the current control input
        u = controller(controller_inputs{:});
        u = full(u);
        
        % Ensure control input is within reasonable bounds
        max_thrust = 2 * m * 9.81;
        max_torque = 1.0;
        u(1) = min(max(u(1), 0), max_thrust);
        for i = 2:4
            u(i) = min(max(u(i), -max_torque), max_torque);
        end
        
        % Evaluate the Jacobian of the dynamics w.r.t. state and control
        [dfdX, dfdu] = dynamics_jacobians(X_ext, u, m, J, Ts);
        
        %% Assemble the Jacobians to compute the sensitivity with safety checks
        % Check for any remaining NaN values
        if any(any(isnan(dfdX))) || any(any(isnan(dfdu))) || any(any(isnan(dhdX))) || any(any(isnan(dhdtheta)))
            warning('NaN values detected in Jacobians:');
            fprintf('dfdX has %d NaN values\n', sum(sum(isnan(dfdX))));
            fprintf('dfdu has %d NaN values\n', sum(sum(isnan(dfdu))));
            fprintf('dhdX has %d NaN values\n', sum(sum(isnan(dhdX))));
            fprintf('dhdtheta has %d NaN values\n', sum(sum(isnan(dhdtheta))));
            
            % Final attempt to clean any remaining NaNs
            dfdX(isnan(dfdX)) = 0;
            dfdu(isnan(dfdu)) = 0;
            dhdX(isnan(dhdX)) = 0;
            dhdtheta(isnan(dhdtheta)) = 0;
        end
        
        % Check for extreme values that could cause numerical issues
        max_jac_value = 1e3;
        dfdX = min(max(dfdX, -max_jac_value), max_jac_value);
        dfdu = min(max(dfdu, -max_jac_value), max_jac_value);
        dhdX = min(max(dhdX, -max_jac_value), max_jac_value);
        dhdtheta = min(max(dhdtheta, -max_jac_value), max_jac_value);
        
        % Chain rule: Total derivative of state w.r.t. parameters
        % This is the key equation from the original template:
        % dXdphi = (dfdX + dfdu * dhdX) * sensitivity + dfdu * dhdtheta;
        dXdphi = (dfdX + dfdu * dhdX) * sensitivity + dfdu * dhdtheta;
        
        % Control sensitivity
        dudphi = dhdX * sensitivity + dhdtheta;
        
        % Final checks for NaN or Inf in sensitivities
        if any(any(isnan(dXdphi))) || any(any(isnan(dudphi))) || any(any(isinf(dXdphi))) || any(any(isinf(dudphi)))
            fprintf('NaN or Inf detected in final sensitivities. Setting to zero.\n');
            dXdphi(isnan(dXdphi) | isinf(dXdphi)) = 0;
            dudphi(isnan(dudphi) | isinf(dudphi)) = 0;
        end
        
    catch ME
        warning('Error in sensitivity computation: %s', ME.message);
        dXdphi = zeros(size(sensitivity));
        dudphi = zeros(4, size(sensitivity, 2));
    end
catch ME
    warning('Error in preprocessing: %s', ME.message);
    dXdphi = zeros(size(sensitivity));
    dudphi = zeros(4, size(sensitivity, 2));
end
end

function [dfdX, dfdu] = dynamics_jacobians(X, u, m, J, Ts)
% This function computes the Jacobians of the quadrotor dynamics
% using finite differences based on dynamics.m
    
    % Set up parameters structure
    param.m = m;
    param.J = J;
    param.g = 9.81;  % Scalar gravity value
    
    % Small perturbation value for finite differences
    h = 1e-5;
    
    % Initialize Jacobian matrices
    dim_X = length(X);
    dim_u = length(u);
    dfdX = zeros(dim_X, dim_X);
    dfdu = zeros(dim_X, dim_u);
    
    % Base state evaluation - using forward Euler to approximate next state
    try
        Xdot_base = dynamics(0, X, u, param);
        X_base_next = X + Ts * Xdot_base;
        
        % Check for NaN values in the integrated state
        if any(isnan(X_base_next))
            warning('NaN values in base state after integration');
            % Return identity matrix for state transition - neutral effect
            dfdX = eye(dim_X);
            dfdu = zeros(dim_X, dim_u);
            return;
        end
        
        % Compute Jacobian w.r.t. X using finite differences with error handling
        for i = 1:dim_X
            X_perturbed = X;
            X_perturbed(i) = X_perturbed(i) + h;
            
            try
                Xdot_perturbed = dynamics(0, X_perturbed, u, param);
                X_perturbed_next = X_perturbed + Ts * Xdot_perturbed;
                
                % Check for NaN values
                if any(isnan(X_perturbed_next))
                    % Use forward difference only for this column
                    if any(isnan(Xdot_perturbed))
                        % If even the derivative has NaNs, set this column to zero
                        dfdX(:, i) = 0;
                        dfdX(i, i) = 1.0;  % Identity in the diagonal
                    else
                        dfdX(:, i) = (Xdot_perturbed - Xdot_base) * Ts / h;
                    end
                else
                    dfdX(:, i) = (X_perturbed_next - X_base_next) / h;
                end
            catch
                % If dynamics fails for this perturbation, set column to identity term
                dfdX(:, i) = zeros(dim_X, 1);
                dfdX(i, i) = 1.0;  % Identity in the diagonal
            end
        end
        
        % Compute Jacobian w.r.t. u using finite differences with error handling
        for i = 1:dim_u
            u_perturbed = u;
            u_perturbed(i) = u_perturbed(i) + h;
            
            try
                Xdot_perturbed = dynamics(0, X, u_perturbed, param);
                X_perturbed_next = X + Ts * Xdot_perturbed;
                
                % Check for NaN values
                if any(isnan(X_perturbed_next))
                    % Use forward difference only for this column
                    if any(isnan(Xdot_perturbed))
                        % If even the derivative has NaNs, set this column to zero
                        dfdu(:, i) = 0;
                    else
                        dfdu(:, i) = (Xdot_perturbed - Xdot_base) * Ts / h;
                    end
                else
                    dfdu(:, i) = (X_perturbed_next - X_base_next) / h;
                end
            catch
                % If dynamics fails for this perturbation, set column to zero
                dfdu(:, i) = zeros(dim_X, 1);
            end
        end
        
        % Final check for NaN values
        dfdX(isnan(dfdX)) = 0;
        dfdu(isnan(dfdu)) = 0;
        
    catch ME
        warning('Error in dynamics Jacobian computation: %s', ME.message);
        % Return identity matrix for state transition - neutral effect
        dfdX = eye(dim_X);
        dfdu = zeros(dim_X, dim_u);
    end
end