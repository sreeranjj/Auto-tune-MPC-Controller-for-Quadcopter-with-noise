function desired = command(t)
    % desired.x = [sin(2*t), sin(4*t), sin(t)]';
    % desired.v = [2*cos(2*t), 4*cos(4*t), cos(t)]';
    % desired.x_2dot = [-4*sin(2*t), -16*sin(4*t), -sin(t)]';
    % desired.x_3dot = [-8*cos(2*t), -64*cos(4*t), -cos(t)]';
    % desired.x_4dot = [16*sin(2*t), 256*sin(4*t), sin(t)]'; 
    % 
    % desired.yaw = 0;
    % desired.b1 = [1, 0, 0]';
    % desired.b1_dot = [0, 0, 0]';
    % desired.b1_2dot = [0, 0, 0]';

    hover_pos = 10*[0.1; 0.1; 0.1];

    desired.x = hover_pos;          % Desired position
    desired.v = [0; 0; 0];          % Desired velocity
    desired.x_2dot = [0; 0; 0];     % Desired acceleration
    desired.x_3dot = [0; 0; 0];     % Jerk
    desired.x_4dot = [0; 0; 0];     % Snap

    desired.yaw = 0;                % Desired yaw angle
    desired.b1 = [1; 0; 0];         % Desired heading direction
    desired.b1_dot = [0; 0; 0];
    desired.b1_2dot = [0; 0; 0];

end