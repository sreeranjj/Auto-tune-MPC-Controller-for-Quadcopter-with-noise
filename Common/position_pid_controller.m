function [f, Rc, desired_euler, error] = position_pid_controller(x, v, R, W, desired, k, m, dt, pos_integral_error)
% POSITION_PID_CONTROLLER High-level PID controller for position control
%
% Inputs:
%   x                 - Current position (3x1)
%   v                 - Current velocity (3x1)
%   R                 - Current rotation matrix (3x3)
%   W                 - Current angular velocity (3x1)
%   desired           - Structure with desired trajectory info
%   k                 - PID gains structure with fields:
%                        k.P_pos - Position proportional gains [x,y,z]
%                        k.I_pos - Position integral gains [x,y,z]
%                        k.D_pos - Position derivative gains [x,y,z]
%   m                 - Mass of the quadrotor
%   dt                - Time step for integral calculation
%   pos_integral_error - Accumulated position integral error (3x1)
%
% Outputs:
%   f            - Thrust magnitude
%   Rc           - Desired rotation matrix
%   desired_euler - Desired euler angles [roll; pitch; yaw]
%   error        - Structure with error information

% Constants
e3 = [0, 0, 1]';
g = 9.8;

% Calculate position and velocity errors
error.x = x - desired.x;
error.v = v - desired.v;

% Update position integral error with anti-windup
pos_integral_error = pos_integral_error + error.x * dt;
pos_integral_error = min(max(pos_integral_error, -10), 10); % Anti-windup limit

% PID control for acceleration command
P_term = k.P_pos .* error.x;
I_term = k.I_pos .* pos_integral_error;
D_term = k.D_pos .* error.v;

% Total acceleration command (PID output)
a_cmd = -P_term - I_term - D_term + desired.x_2dot;

% Add gravity compensation
A = m * a_cmd + m * g * e3;

% Current orientation of the thrust axis
b3 = R * e3;

% Calculate thrust magnitude (projection of desired force onto current thrust axis)
f = dot(A, b3);

% Desired thrust direction (normalized)
b3c = A / norm(A);

% Yaw control - incorporate desired yaw
% Define desired heading vector based on desired yaw
c1 = cos(desired.yaw);
s1 = sin(desired.yaw);
b1d = [c1; s1; 0]; % Desired heading direction in world frame

% Construct desired b2 (right) direction perpendicular to b3c and b1d
b2c = cross(b3c, b1d) / norm(cross(b3c, b1d));

% Reconstruct b1c to ensure orthogonality
b1c = cross(b2c, b3c);

% Form the desired rotation matrix
Rc = [b1c, b2c, b3c];

% Convert to desired Euler angles for the low-level controller
desired_euler = rotation_to_euler(Rc);

% Store other errors for monitoring
error.pos_integral = pos_integral_error;
end

function euler = rotation_to_euler(R)
% Convert rotation matrix to Euler angles (ZYX convention)
% Returns [roll; pitch; yaw]

% Handle singularity (gimbal lock) when pitch is ±90°
if abs(R(1,3)) > 0.99999
    % Gimbal lock case
    yaw = 0;  % Set yaw to zero (arbitrary choice)
    
    if R(1,3) > 0
        % Pitch is +90 degrees
        pitch = pi/2;
        roll = yaw + atan2(R(3,2), R(2,2));
    else
        % Pitch is -90 degrees
        pitch = -pi/2;
        roll = -yaw + atan2(-R(3,2), -R(2,2));
    end
else
    % Regular case
    pitch = -asin(R(1,3));
    roll = atan2(R(2,3) / cos(pitch), R(3,3) / cos(pitch));
    yaw = atan2(R(1,2) / cos(pitch), R(1,1) / cos(pitch));
end

euler = [roll; pitch; yaw];
end