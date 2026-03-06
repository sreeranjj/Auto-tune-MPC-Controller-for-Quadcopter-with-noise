function Xdot = dynamics(t, X, u, param)
    % Unpack state
    p = X(1:3);                     % position
    v = X(4:6);                     % linear velocity
    W = X(7:9);                     % angular velocity
    R = reshape(X(10:18), 3, 3);    % rotation matrix

    % Unpack inputs
    f = u(1);                       % total thrust
    M = u(2:4);                     % moments

    % Parameters
    e3 = [0; 0; 1];
    m = param.m;
    J = param.J;

    % Dynamics
    p_dot = v;
    v_dot = param.g * e3 ...
        - f / m * R * e3;
    W_dot = J \ (-wedge(W) * J * W + M);
    R_dot = R * wedge(W);

    % Compose state derivative
    Xdot = [p_dot; v_dot; W_dot; reshape(R_dot, 9, 1)];
end

function S = wedge(w)
    S = [   0   -w(3)  w(2);
          w(3)   0   -w(1);
         -w(2) w(1)    0 ];
end
