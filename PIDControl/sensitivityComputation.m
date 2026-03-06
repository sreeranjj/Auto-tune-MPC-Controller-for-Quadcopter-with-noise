function [dXdtheta, dudtheta] = sensitivityComputation(dXdtheta_prev, X, u, desired, param, theta)
    dt = param.dt;
    m = param.m;
    J = param.J;

    % Format inputs to match Jacobian generation
    x_des = desired.x;
    v_des = desired.v;
    x2dot_des = desired.x_2dot;
    b1_des = desired.b1;
    desired_vec = [x_des; v_des; x2dot_des; b1_des];

    % Evaluate Jacobians
    dfdX = grad_f_X_fcn(X, u, dt, m, J);
    dfdu = grad_f_u_fcn(X, u, dt, m, J);
    dhdX = grad_h_X_fcn(X, desired_vec, theta, dt, m, J);
    dhdtheta = grad_h_theta_fcn(X, desired_vec, theta, dt, m, J);

    % Convert CasADi output to numeric
    dfdX = full(dfdX);
    dfdu = full(dfdu);
    dhdX = full(dhdX);
    dhdtheta = full(dhdtheta);

    % Sensitivity propagation
    dXdtheta = (dfdX + dfdu * dhdX) * dXdtheta_prev + dfdu * dhdtheta;
    dudtheta = dhdX * dXdtheta_prev + dhdtheta;
end
