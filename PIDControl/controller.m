function [f, M, err, integral_err] = controller(X, desired, theta, dt, integral_err, param)
    % State decomposition
    [x, v, R, W] = split_to_states(X);  % position, velocity, rotation matrix, angular velocity

    % Controller gains unpacked from theta (18x1)
    Kp_pos = theta(1:3);
    Kd_pos = theta(4:6);
    Ki_pos = theta(7:9);

    Kp_att = theta(10:12);
    Kd_att = theta(13:15);
    Ki_att = theta(16:18); 

    %% ───────────── Outer Loop: Position PID ─────────────
 
    err_pos = x - desired.x;
    err_vel = v - desired.v;
    integral_err = integral_err + err_pos * dt;

    A = -Kp_pos .* err_pos - Kd_pos .* err_vel - Ki_pos .* integral_err ...
        + param.m * desired.x_2dot - param.m * param.g * [0; 0; 1];

    % Desired third body axis
    b3c = A / norm(A);
    
    % Use desired.b1 as heading reference (from command.m)
    b1d = desired.b1;

    % Compute full desired orientation Rc from b1d and b3c
    b2c = cross(b3c, b1d); b2c = b2c / norm(b2c);
    b1c = cross(b2c, b3c);
    Rc = [b1c, b2c, b3c];

    % Desired angular velocity = 0 (assume hover) for now
    Wc = zeros(3,1);

    % Compute actual thrust magnitude (project A onto body z-axis)
    f = param.m * dot(-A, R * [0; 0; 1]);

    %% ───────────── Inner Loop: Attitude PID ─────────────
    % Attitude control computes moments to track Rc
    eR = 0.5 * vee(Rc' * R - R' * Rc);  % SO(3) attitude error
    eW = W - R' * Rc * Wc;              % angular velocity error

    M = -Kp_att .* eR - Kd_att .* eW ...
        + cross(W, param.J * W);  % feedforward gyro term

    % Package errors
    err.x = err_pos;
    err.v = err_vel;
    err.R = eR;
    err.W = eW;
end
