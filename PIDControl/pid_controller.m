function [f, M, err] = pid_controller(X, desired, k, dt, param)
    % State decomposition
    [x, v, R, W] = split_to_states(X);  % position, velocity, rotation matrix, angular velocity

    %% ───────────── Outer Loop: Position PD ─────────────
    err_pos = x - desired.x;
    err_vel = v - desired.v;

    A = -k.x .* err_pos - k.v .* err_vel ...
        + param.m * desired.x_2dot - param.m * param.g * [0; 0; 1];

    % Desired third body axis
    b3c = A / norm(A);

    % Heading direction (from command.m)
    b1d = desired.b1;
    b2c = cross(b3c, b1d); b2c = b2c / norm(b2c);
    b1c = cross(b2c, b3c);
    Rc = [b1c, b2c, b3c];

    % Desired angular velocity = 0
    Wc = zeros(3,1);

    % Total thrust (in body z-axis direction)
    f = param.m * dot(-A, R * [0; 0; 1]);

    %% ───────────── Inner Loop: Attitude PD ─────────────
    eR = 0.5 * vee(Rc' * R - R' * Rc);
    eW = W - R' * Rc * Wc;

    M = -k.R .* eR - k.W .* eW ...
        + cross(W, param.J * W);

    % Return errors for loss computation
    err.x = err_pos;
    err.v = err_vel;
    err.R = eR;
    err.W = eW;
end
