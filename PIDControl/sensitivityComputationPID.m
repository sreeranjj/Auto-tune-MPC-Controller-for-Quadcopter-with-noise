function [dXdtheta, dudtheta] = sensitivityComputationPID(dXdtheta_prev, X, u, desired, param, k)
    dt = param.dt;
    m = param.m;
    J = param.J;

    % Convert structured gains into flat theta vector (12×1)
    theta = [k.x; k.v; k.R; k.W];

    % Format desired inputs
    x_des = desired.x;
    v_des = desired.v;
    x2dot_des = desired.x_2dot;
    b1_des = desired.b1;
    desired_vec = [x_des; v_des; x2dot_des; b1_des];

    % Evaluate Jacobians (generated via CasADi beforehand)
    dfdX = grad_f_X_fcn(X, u, dt, m, J);        % ∂f/∂X
    dfdu = grad_f_u_fcn(X, u, dt, m, J);        % ∂f/∂u
    dhdX = grad_h_X_fcn(X, desired_vec, theta, dt, m, J);      % ∂u/∂X
    dhdtheta = grad_h_theta_fcn(X, desired_vec, theta, dt, m, J);  % ∂u/∂θ

    % Convert CasADi symbolic matrices to numeric (if needed)
    dfdX = full(dfdX);
    dfdu = full(dfdu);
    dhdX = full(dhdX);
    dhdtheta = full(dhdtheta);

    % Sensitivity update (forward propagation)
    dXdtheta = (dfdX + dfdu * dhdX) * dXdtheta_prev + dfdu * dhdtheta;
    dudtheta = dhdX * dXdtheta_prev + dhdtheta;
end
