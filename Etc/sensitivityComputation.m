% This function computes the sensitivity of quadrotor dynamics wrt SMC
% controller parameters using CasAdi's precomputed Jacobians
function [dxdtheta_next, dhdtheta_current] = sensitivityComputation(dxdtheta_current, X, u, desired, param, k_vec)
% Note: k_vec is a flat vector containing all SMC gains:
% [K1_gains(4); K2_gains(2); Beta_Outer(2); Beta_Inner(4)]

% Make sure desired is a 6x1 vector [position(3); velocity(3)]
if size(desired, 1) ~= 6
    desired_vec = [desired.x; desired.v];
else
    desired_vec = desired;
end

% evaluate the Jacobians
dfdX = grad_f_X_fcn(X, u, param.dt, param.m, param.J);
dfdX = full(dfdX);

dfdu = grad_f_u_fcn(X, u, param.dt, param.m, param.J);
dfdu = full(dfdu);

dhdX = grad_h_X_fcn(X, desired_vec, k_vec, param.m, param.J);
dhdX = full(dhdX);

dhdtheta = grad_h_theta_fcn(X, desired_vec, k_vec, param.m, param.J);
dhdtheta = full(dhdtheta);

% assemble the Jacobians to compute the sensitivity
dxdtheta_next = (dfdX + dfdu * dhdX) * dxdtheta_current + dfdu * dhdtheta;
dhdtheta_current = dhdX * dxdtheta_current + dhdtheta;

end