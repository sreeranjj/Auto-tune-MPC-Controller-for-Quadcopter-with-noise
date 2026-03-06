function [u, X_des_att] = trajectory_pid_controller(t, desired, X, param)
% Simple PID controller for trajectory tracking of a quadrotor
% Maps position errors directly to attitude commands:
% - x position error -> pitch command
% - y position error -> roll command
% - z position error -> thrust command
% - yaw position error -> yaw rate command
%
% Inputs:
%   t     - current time
%   X     - current state vector
%   param - system parameters including PID gains
% Outputs:
%   u     - control inputs [f; M], where f is thrust and M is moment vector
%   X_des - desired state vector (for visualization/debugging)

% Get current states
[x, v, R, W] = split_to_states(X);

% Extract desired position and velocity
x_des = desired.x;
v_des = desired.v;
yaw_des = desired.yaw;

% Get current yaw angle
euler = rotm2euler(R);
current_yaw = euler(3);

% Calculate position and velocity errors
e_x = x_des - x
e_x(3) = x_des(3) + x(3);
e_v = v_des - v;
e_v(3) = v_des(3) + v(3);

% Transform position errors from world frame to body frame
% This allows us to map errors directly to roll and pitch
% Rotation matrix for yaw only (around z-axis)
R_yaw = [cos(current_yaw), -sin(current_yaw), 0;
         sin(current_yaw), cos(current_yaw), 0;
         0, 0, 1];
     
% Transform errors to body frame (considering only yaw rotation)
e_body = R_yaw' * e_x
e_v_body = R_yaw' * e_v;

%pitch_cmd = euler(2) - param.Kp_pos(1)*e_body(1);
pitch_cmd = -param.Kp_pos(1)*e_x(1) - param.Kd_pos(1)*e_v(1);
pitch_cmd = clip(pitch_cmd,-0.5*pi,0.5*pi)
%roll_cmd  = euler(1) + param.Kp_pos(2)*e_body(2);
roll_cmd  = param.Kp_pos(2)*e_x(2) - param.Kd_pos(2)*e_v(2);
roll_cmd = clip(roll_cmd,-0.5*pi,0.5*pi)

% create roll_cmd, pitch_cmd, aw_desired
thrust_cmd = param.m*param.g + param.Kp_pos(3)*e_body(3) + param.Kd_pos(3)*e_v_body(3);

% Assemble control vector
u = [thrust_cmd; 0; 0; 0];

% Create desired state vector (for visualization)
% We need to construct a desired rotation matrix based on desired roll, pitch, yaw
R_des = euler2rotm([roll_cmd; pitch_cmd; yaw_des]);

% For desired angular velocity, we use a simple approximation
W_des = [0; 0; 0];

% Assemble desired state vector
X_des_att = [x_des; v_des; W_des; reshape(R_des,9,1)];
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

function R = euler2rotm(euler)
% Convert Euler angles [roll, pitch, yaw] to rotation matrix
% Using ZYX convention (yaw-pitch-roll)
roll = euler(1);
pitch = euler(2);
yaw = euler(3);

% Roll (X-axis rotation)
Rx = [1, 0, 0;
      0, cos(roll), -sin(roll);
      0, sin(roll), cos(roll)];

% Pitch (Y-axis rotation)
Ry = [cos(pitch), 0, sin(pitch);
      0, 1, 0;
      -sin(pitch), 0, cos(pitch)];

% Yaw (Z-axis rotation)
Rz = [cos(yaw), -sin(yaw), 0;
      sin(yaw), cos(yaw), 0;
      0, 0, 1];

% Combined rotation matrix (ZYX order)
R = Rz * Ry * Rx;
end