function u = attitude_pid_controller(X, X_des, param)
% PID attitude controller for quadrotor
% Inputs:
%   X     - current state vector
%   X_des - desired state (containing desired attitude)
%   param - system parameters including PID gains
% Outputs:
%   u     - control inputs [f; M], where f is thrust and M is moment vector

% Extract states from state vector
[~, v, R, W] = split_to_states(X);
[~, v_des, R_des, W_des] = split_to_states(X_des);

% Convert rotation matrix to Euler angles for easier control
euler = rotm2euler(R);       % Current Euler angles [roll, pitch, yaw]
euler_des = rotm2euler(R_des); % Desired Euler angles

% Calculate attitude errors
e_R = euler_des - euler;     % Euler angle error
e_W = W_des - W;             % Angular velocity error

% PID control for attitude
% Proportional term
M_p = param.Kp_att .* e_R;

% Derivative term
M_d = param.Kd_att .* e_W;

% Integral term (assuming error integral is updated externally)
%M_i = param.Ki_att .* param.e_R_integral;

% Total moment
%M = M_p + M_d + M_i;z
M = M_p + M_d;

% Add feed-forward term for better tracking
J = param.J;
M_ff = wedge(W) * J * W;  % Cancels gyroscopic effects
M = M + M_ff;

% Calculate thrust (can be based on desired altitude or vertical velocity)
% Here we'll use a simple approach to calculate thrust to counteract gravity
% and achieve desired vertical acceleration
e3 = [0, 0, 1]';
f_gravity = param.m * param.g;  % Force to counteract gravity

% Get desired acceleration in body frame
z_body = R * e3;
%f = f_gravity / dot(z_body, e3);  % Adjust thrust based on attitude
f = 0;
% Return control inputs
u = [f; M];
end

function euler = rotm2euler(R)
% Convert rotation matrix to Euler angles [roll, pitch, yaw]
% Using ZYX convention (yaw-pitch-roll)

% Extract Euler angles from rotation matrix
pitch = asin(-R(3,1));
roll = atan2(R(3,2), R(3,3));
yaw = atan2(R(2,1), R(1,1));

euler = [roll; pitch; yaw];
end