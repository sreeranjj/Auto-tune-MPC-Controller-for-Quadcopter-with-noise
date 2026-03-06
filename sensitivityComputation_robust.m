% This function computes the sensitivity of quadrotor dynamics wrt SMC
% controller parameters using CasAdi's precomputed Jacobians with robustness features
function [dxdtheta_next, dhdtheta_current] = sensitivityComputation_robust(dxdtheta_current, X, u, desired, param, k_vec)
% Note: k_vec is a flat vector containing all SMC gains:
% [K1_gains(4); K2_gains(2); Beta_Outer(2); Beta_Inner(4)]

% Make sure desired is a 6x1 vector [position(3); velocity(3)]
if size(desired, 1) ~= 6
    desired_vec = [desired.x; desired.v];
else
    desired_vec = desired;
end

% Check inputs for NaN or Inf values
if any(isnan(X)) || any(isnan(u)) || any(isnan(desired_vec)) || any(isnan(dxdtheta_current(:))) || ...
   any(isinf(X)) || any(isinf(u)) || any(isinf(desired_vec)) || any(isinf(dxdtheta_current(:)))
    warning('NaN or Inf detected in sensitivity computation inputs. Using zeros for gradients.');
    dxdtheta_next = zeros(size(dxdtheta_current));
    dhdtheta_current = zeros(length(u), size(dxdtheta_current, 2));
    return;
end

try
    % Evaluate the Jacobians
    dfdX = grad_f_X_fcn(X, u, param.dt, param.m, param.J);
    dfdX = full(dfdX);

    dfdu = grad_f_u_fcn(X, u, param.dt, param.m, param.J);
    dfdu = full(dfdu);

    dhdX = grad_h_X_fcn(X, desired_vec, k_vec, param.m, param.J);
    dhdX = full(dhdX);

    dhdtheta = grad_h_theta_fcn(X, desired_vec, k_vec, param.m, param.J);
    dhdtheta = full(dhdtheta);
    
    % Check Jacobians for NaN or Inf values
    if any(isnan(dfdX(:))) || any(isnan(dfdu(:))) || any(isnan(dhdX(:))) || any(isnan(dhdtheta(:))) || ...
       any(isinf(dfdX(:))) || any(isinf(dfdu(:))) || any(isinf(dhdX(:))) || any(isinf(dhdtheta(:)))
        warning('NaN or Inf detected in Jacobian matrices. Using zeros for gradients.');
        dxdtheta_next = zeros(size(dxdtheta_current));
        dhdtheta_current = zeros(length(u), size(dxdtheta_current, 2));
        return;
    end
    
    % Check for extremely large values in Jacobians (potential numerical instability)
    max_jacobian_value = 1e6;
    if max(abs(dfdX(:))) > max_jacobian_value || max(abs(dfdu(:))) > max_jacobian_value || ...
       max(abs(dhdX(:))) > max_jacobian_value || max(abs(dhdtheta(:))) > max_jacobian_value
        warning('Extremely large values detected in Jacobian matrices. Clipping to improve stability.');
        
        % Clip values to prevent numerical issues
        dfdX(abs(dfdX) > max_jacobian_value) = sign(dfdX(abs(dfdX) > max_jacobian_value)) * max_jacobian_value;
        dfdu(abs(dfdu) > max_jacobian_value) = sign(dfdu(abs(dfdu) > max_jacobian_value)) * max_jacobian_value;
        dhdX(abs(dhdX) > max_jacobian_value) = sign(dhdX(abs(dhdX) > max_jacobian_value)) * max_jacobian_value;
        dhdtheta(abs(dhdtheta) > max_jacobian_value) = sign(dhdtheta(abs(dhdtheta) > max_jacobian_value)) * max_jacobian_value;
    end

    % Assemble the Jacobians to compute the sensitivity
    dxdtheta_next = (dfdX + dfdu * dhdX) * dxdtheta_current + dfdu * dhdtheta;
    dhdtheta_current = dhdX * dxdtheta_current + dhdtheta;
    
    % Final check for NaN or Inf in results
    if any(isnan(dxdtheta_next(:))) || any(isnan(dhdtheta_current(:))) || ...
       any(isinf(dxdtheta_next(:))) || any(isinf(dhdtheta_current(:)))
        warning('NaN or Inf detected in sensitivity results. Using previous sensitivity values.');
        dxdtheta_next = dxdtheta_current;
        dhdtheta_current = zeros(length(u), size(dxdtheta_current, 2));
    end
    
catch ME
    % Handle any errors during Jacobian computation
    warning('Error in sensitivity computation: %s\nUsing zeros for gradients.', ME.message);
    dxdtheta_next = zeros(size(dxdtheta_current));
    dhdtheta_current = zeros(length(u), size(dxdtheta_current, 2));
end

% Apply gradient clipping if values are too large
max_sensitivity_value = 1e6;
if max(abs(dxdtheta_next(:))) > max_sensitivity_value
    warning('Clipping sensitivity values to prevent numerical issues.');
    dxdtheta_next(abs(dxdtheta_next) > max_sensitivity_value) = ...
        sign(dxdtheta_next(abs(dxdtheta_next) > max_sensitivity_value)) * max_sensitivity_value;
end
if max(abs(dhdtheta_current(:))) > max_sensitivity_value
    dhdtheta_current(abs(dhdtheta_current) > max_sensitivity_value) = ...
        sign(dhdtheta_current(abs(dhdtheta_current) > max_sensitivity_value)) * max_sensitivity_value;
end

end