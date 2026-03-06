% quadrotor dynamics
function Xdot = dynamics_with_noise(t, X, u, param)

% noise weight
thrust_noise_mean = 50;
moment_noise_mean = 1;
thrust_noise_std = 0.1;
monent_noise_std = 0.8;
f_noise_bias = 0;
moment_noise_bias = [0;0;0];

e3 = [0, 0, 1]';
m = param.m;
J = param.J;

[~, v, R, W] = split_to_states(X);

f = u(1);
M = u(2:4);

f_noise = thrust_noise_mean*random('Normal',0,thrust_noise_std);
M1_noise = moment_noise_mean*random('Normal',0,monent_noise_std);
M2_noise = moment_noise_mean*random('Normal',0,monent_noise_std);
M3_noise = moment_noise_mean*random('Normal',0,monent_noise_std);
M_noise = [M1_noise;M2_noise;M3_noise];
f = f + f_noise + f_noise_bias;
M = M + M_noise + moment_noise_bias;

xdot = v;
vdot = param.g * e3 ...
    - f / m * R * e3;
Wdot = J \ (-wedge(W) * J * W + M);
Rdot = R * wedge(W);

Xdot=[xdot; vdot; Wdot; reshape(Rdot,9,1)];
end