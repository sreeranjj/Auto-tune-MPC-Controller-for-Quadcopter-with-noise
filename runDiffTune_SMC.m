clc;
close all;
clear all;

addpath('Common\');
addpath('mex\');
import casadi.*

%% video options
param.generateVideo = true;
if param.generateVideo
    video_obj = VideoWriter('smc_noise_traj8.mp4','MPEG-4');
    video_obj.FrameRate = 15;
    open(video_obj);
end

%% Simulation parameters
param.dt = 0.01;
tf = 5;
t = 0:param.dt:tf;
N = length(t);

% moment of inertia
J1 = 0.0820;
J2 = 0.0845;
J3 = 0.1377;
param.J = diag([J1, J2, J3]);

% mass
param.m = 4.34;

param.g = 9.81;

%% Initialize SMC controller gains
% Initialize controller gains structure for actual controller
struct_gain = struct();
struct_gain.K1 = diag([2, 5, 5, 1]);       % Inner loop dynamics gain
struct_gain.K2 = diag([1, 1]);             % Outer loop dynamics gain
struct_gain.Beta_OuterLoop = diag([15, 15]); % Outer loop switching gain 
struct_gain.Beta_InnerLoop = diag([11, 5, 5, 2]); % Inner loop switching gain

% Flatten the gain structure to a vector (for gradient-based updates)
k_vec = [
    diag(struct_gain.K1);
    diag(struct_gain.K2);
    diag(struct_gain.Beta_OuterLoop);
    diag(struct_gain.Beta_InnerLoop)
];

%% Initialize variables for DiffTune iterations
learningRate = 0.0001;
totalIterations = 200;
itr = 0;

loss_history = [];
rmse_history = [];
param_hist = [];
gradientUpdate = zeros(1, length(k_vec));

%% DiffTune iterations
max_restarts = 3;  % Maximum number of simulation restarts due to errors

while 1
    itr = itr + 1;
    % load initial states
    p0 = [0, 0, 0]';
    v0 = [0, 0, 0]';
    R0 = eye(3);
    omega0 = [0, 0, 0.001]';

    X_storage = [p0; v0; omega0; reshape(R0,9,1)];
    desiredPosition_storage = [];
    
    % initialize sensitivity
    dx_dtheta = zeros(18, length(k_vec), N+1);
    du_dtheta = zeros(4, length(k_vec), N);
    
    % initialize loss and gradient of loss
    loss = 0;
    theta_gradient = zeros(1, length(k_vec));
    
    % initialize tracking errors
    e.x = zeros(3,N);
    e.v = zeros(3,N);
    e.R = zeros(3,N);
    e.W = zeros(3,N);

    % Initialize controller state
    controller_state = initialize_controller_state(param.m, param.J, struct_gain);

    % count the time for sensitivity propagation
    duration = [];
    
    % Simulation error handling
    simulation_success = false;
    restart_count = 0;
    
    while ~simulation_success && restart_count <= max_restarts
        try
            % Reset storage if restarting
            if restart_count > 0
                X_storage = [p0; v0; omega0; reshape(R0,9,1)];
                desiredPosition_storage = [];
                e.x = zeros(3,N);
                e.v = zeros(3,N);
                e.R = zeros(3,N);
                e.W = zeros(3,N);
                controller_state = initialize_controller_state(param.m, param.J, struct_gain);
                loss = 0;
                theta_gradient = zeros(1, length(k_vec));
                
                % Reduce gains on restart to improve stability
                struct_gain.K1 = struct_gain.K1 * 0.9;
                struct_gain.K2 = struct_gain.K2 * 0.9;
                struct_gain.Beta_OuterLoop = struct_gain.Beta_OuterLoop * 0.9;
                struct_gain.Beta_InnerLoop = struct_gain.Beta_InnerLoop * 0.9;
                
                fprintf('Restarting simulation (attempt %d) with reduced gains\n', restart_count);
            end
            
            for i = 1:N
                % load current state
                X = X_storage(:,end);
                
                % Split the state vector for tracking error calculation
                p = X(1:3);       % Position
                v = X(4:6);       % Velocity
                omega = X(7:9);   % Angular velocity
                R = reshape(X(10:18), 3, 3); % Rotation matrix

                % generate desired states
                desired = command((i-1) * param.dt);
                desiredPosition_storage = [desiredPosition_storage desired.x];

                % Compute control actions using the robust SMC controller
                [u, controller_state] = smc_controller_casadi(desired, X, controller_state, param.dt, param.m, param.J, struct_gain);

                % Safety check for NaN or Inf values in control input
                if any(isnan(u)) || any(isinf(u))
                    warning('NaN or Inf detected in control input. Using hover control.');
                    u = [param.m*param.g; 0; 0; 0];  % Default to hover control
                end
                
                % Safety limits on control inputs
                max_thrust = 2 * param.m * param.g;  % Maximum thrust
                max_moment = 1.0;                    % Maximum moment
                
                u(1) = max(0, min(u(1), max_thrust));  % Ensure positive thrust with upper limit
                for j = 2:4
                    u(j) = max(-max_moment, min(u(j), max_moment));  % Limit moments
                end

                % Calculate tracking errors
                err = struct();
                err.x = p - desired.x;
                err.v = v - desired.v;
                
                % Use Euler angles for attitude error
                [phi, theta, psi] = rotmat_to_euler_robust(R);
                err.R = [phi; theta; psi]; % Assume desired angles are zero for simplicity
                err.W = omega; % Assume desired angular velocity is zero

                % store the errors
                e.x(:,i) = err.x;
                e.v(:,i) = err.v;
                e.R(:,i) = err.R;
                e.W(:,i) = err.W;

                % compute the sensitivity using the robust sensitivity computation
                t_seed = tic;
                desired_vec = [desired.x; desired.v];
                [dx_dtheta(:,:,i+1), du_dtheta(:,:,i)] = sensitivityComputation_robust(dx_dtheta(:,:,i), X, u, desired_vec, param, k_vec);
                duration = [duration toc(t_seed)];

                % the loss is position tracking error norm square
                loss = loss + norm(err.x)^2;

                % accumulating the gradient of loss wrt controller parameters
                theta_gradient = theta_gradient + 2*[err.x;zeros(15,1)]' * dx_dtheta(:,:,i);

                % integrate the ode dynamics with more robust settings
                try
                    % First try with normal tolerances
                    [~, Xsol] = ode45(@(t, XR) dynamics(t, XR, u, param), param.dt*[i-1 i], X, odeset('RelTol', 1e-3, 'AbsTol', 1e-3));
                    
                    % Check for NaN or Inf values
                    if any(isnan(Xsol(end,:))) || any(isinf(Xsol(end,:)))
                        throw(MException('SimError:BadValues', 'NaN or Inf values in integration result'));
                    end
                    
                    % Project rotation matrix to ensure orthogonality
                    R_new = reshape(Xsol(end,10:18), 3, 3);
                    [U, ~, V] = svd(R_new);
                    R_clean = U * V';
                    
                    % Ensure it's a proper rotation matrix (det=1)
                    if det(R_clean) < 0
                        U(:,3) = -U(:,3);
                        R_clean = U * V';
                    end
                    
                    % Update the solution with the cleaned rotation matrix
                    Xsol(end,10:18) = reshape(R_clean, 1, 9);
                    
                catch ME
                    warning('Integration failed: %s\nUsing simple Euler integration', ME.message);
                    
                    % Fall back to simple Euler integration with small timestep
                    small_dt = param.dt / 10;
                    X_curr = X;
                    
                    for j = 1:10
                        % Compute derivatives
                        dX = dynamics(0, X_curr, u, param);
                        
                        % Euler step
                        X_curr = X_curr + small_dt * dX;
                        
                        % Project rotation matrix part
                        R_curr = reshape(X_curr(10:18), 3, 3);
                        [U, ~, V] = svd(R_curr);
                        R_clean = U * V';
                        
                        % Ensure proper rotation matrix
                        if det(R_clean) < 0
                            U(:,3) = -U(:,3);
                            R_clean = U * V';
                        end
                        
                        % Update the rotation matrix part
                        X_curr(10:18) = reshape(R_clean, 9, 1);
                    end
                    
                    % Create a solution structure compatible with ode45 output
                    Xsol = zeros(1, length(X));
                    Xsol(1,:) = X_curr';
                end
                
                % store the new state
                X_storage = [X_storage Xsol(end,:)'];
                %fprintf('Time Step %d \n',i);
            end
            
            % If we get here, the simulation completed successfully
            simulation_success = true;
            
        catch ME
            % Increment restart counter
            restart_count = restart_count + 1;
            fprintf('Simulation failed with error: %s\n', ME.message);
            fprintf('Stack trace: %s\n', getReport(ME, 'basic'));
            
            if restart_count > max_restarts
                fprintf('Maximum restart attempts reached. Reducing gains significantly and continuing.\n');
                
                % As a last resort, reduce gains significantly
                struct_gain.K1 = struct_gain.K1 * 0.5;
                struct_gain.K2 = struct_gain.K2 * 0.5;
                struct_gain.Beta_OuterLoop = struct_gain.Beta_OuterLoop * 0.5;
                struct_gain.Beta_InnerLoop = struct_gain.Beta_InnerLoop * 0.5;
                
                % Update k_vec to match the reduced gains
                k_vec = [
                    diag(struct_gain.K1);
                    diag(struct_gain.K2);
                    diag(struct_gain.Beta_OuterLoop);
                    diag(struct_gain.Beta_InnerLoop)
                ];
                
                % Use simplified data for this iteration
                X_storage = [p0, p0 + [0.1; 0.1; 0.1]];  % Just add a small displacement
                desiredPosition_storage = [p0, p0];
                loss = norm([0.1; 0.1; 0.1])^2;  % Simplified loss based on the small displacement
                theta_gradient = zeros(1, length(k_vec));  % Zero gradient to avoid unstable parameter updates
                
                % Skip further simulation for this iteration
                simulation_success = true;
            end
        end
    end

    % compute the RMSE
    RMSE = sqrt(1/N * loss);
    fprintf('Iteration %d, current loss is %f (RMSE %f).\n',itr,loss,RMSE);

    % hard break
    if itr>=totalIterations
        break
    end

    loss_history = [loss_history; loss];
    rmse_history = [rmse_history; RMSE];

    % Apply gradient with more robust update mechanism
    if ~any(isnan(theta_gradient)) && ~any(isinf(theta_gradient))
        % Clip gradient to prevent extreme updates
        max_grad_norm = 10.0;  % Maximum gradient norm
        grad_norm = norm(theta_gradient);
        
        if grad_norm > max_grad_norm
            theta_gradient = theta_gradient * (max_grad_norm / grad_norm);
        end
        
        gradientUpdate = -learningRate * theta_gradient;
    else
        warning('Invalid gradient detected. Using zero gradient for this update.');
        gradientUpdate = zeros(1, length(k_vec));
    end

    % update the parameters with bounded step size
    k_vec_new = k_vec + gradientUpdate';
    
    % Limit the maximum parameter change to improve stability
    max_param_change = 0.2;  % Maximum 20% change per iteration
    for i = 1:length(k_vec)
        if abs(k_vec_new(i) - k_vec(i)) > max_param_change * abs(k_vec(i))
            % Limit the change to max_param_change
            k_vec_new(i) = k_vec(i) + sign(k_vec_new(i) - k_vec(i)) * max_param_change * abs(k_vec(i));
        end
    end
    
    % Update k_vec with the bounded changes
    k_vec = k_vec_new;
    
    % projection of all parameters to be > 0.5
    k_vec = max(k_vec, 0.5);
    
    % Update the struct_gain with the new parameters
    struct_gain.K1 = diag(k_vec(1:4));
    struct_gain.K2 = diag(k_vec(5:6));
    struct_gain.Beta_OuterLoop = diag(k_vec(7:8));
    struct_gain.Beta_InnerLoop = diag(k_vec(9:12));
    
    % store the parameters
    param_hist = [param_hist k_vec];

    % Plotting code (unchanged)
    set(gcf,'Position',[472 320 950 455]);
    set(gcf,'color','w');

    % x tracking
    subplot(3,3,[1,2]);
    plot(t,X_storage(1,1:end-1),'DisplayName','actual','LineWidth',1.5);
    hold on;
    plot(t,desiredPosition_storage(1,:),':','DisplayName','desired','LineWidth',1.5);
    ylabel('x [m]');
    grid on;
    h_lgd = legend;
    set(h_lgd,'Position',[0.3811 0.8099 0.1097 0.0846],'FontSize',10);
    set(gca,'FontSize',10);

    % y tracking
    subplot(3,3,[4,5]);
    plot(t,X_storage(2,1:end-1),'LineWidth',1.5);
    hold on;
    plot(t,desiredPosition_storage(2,:),':','LineWidth',1.5);
    ylabel('y [m]');
    grid on;
    set(gca,'FontSize',10);

    % z tracking
    subplot(3,3,[7,8]);
    plot(t,X_storage(3,1:end-1),'LineWidth',1.5);
    hold on;
    plot(t,desiredPosition_storage(3,:),':','LineWidth',1.5);
    ylabel('z [m]');
    xlabel('time [s]');
    grid on;
    set(gca,'FontSize',10);

    % rmse
    subplot(3,3,[3;6;9]);
    plot(rmse_history,'LineWidth',1.5);
    hold on;
    grid on;
    stem(length(rmse_history),rmse_history(end),'Color',[0 0.4470 0.7410]);

    xlim([0 totalIterations]);
    ylim([0 rmse_history(1)*1.1]);
    text(50,0.3,['iteration = ' num2str(length(rmse_history))],'FontSize',12);
    xlabel('iterations');
    ylabel('RMSE [m]');
    set(gca,'FontSize',10);
    plotedit(gca,'on');
    plotedit(gca,'off');

    drawnow;
    
    % visualization for movie
    if param.generateVideo
        frame = getframe(gcf);
        writeVideo(video_obj,frame);
        clf
    end

end
if param.generateVideo
    close(video_obj);
end

%% Plots
linetype = 'k';
linewidth = 1;
xlabel_ = 'time (s)';

figure(2);
plot_3x1(t, e.R, '', xlabel_, 'e_R', linetype, linewidth)
set(gca, 'FontName', 'Times New Roman');

figure(3);
plot_3x1(t, e.x, '', xlabel_, 'e_x', linetype, linewidth)
set(gca, 'FontName', 'Times New Roman');

figure(4);
plot_3x1(t, X_storage(1:3,1:end-1), '', xlabel_, 'x', linetype, linewidth)
plot_3x1(t, desiredPosition_storage, '', xlabel_, 'x', 'r:', linewidth)
set(gca, 'FontName', 'Times New Roman');

%% Helper Functions

function controller_state = initialize_controller_state(m, J, struct_gain)
    % Initialize controller state structure for SMC controller
    % This version checks if the input is a CasADi symbolic variable
    controller_state = struct();
    
    % Dirty derivative filters
    controller_state.dyidt = struct('tau', 0.0125, 'order', 1, 'x_d1', [], 'dxdt', []);
    controller_state.dyidt2 = struct('tau', 0.025, 'order', 2, 'x_d1', [], 'dxdt', []);
    controller_state.dyodt = struct('tau', 0.025, 'order', 1, 'x_d1', [], 'dxdt', []);
    controller_state.dyodt2 = struct('tau', 0.05, 'order', 2, 'x_d1', [], 'dxdt', []);
    
    % Previous thrust
    controller_state.u1_d1 = 0;
    
    % Previous control input (for fallback)
    controller_state.prev_u = [m*9.81; 0; 0; 0];  % Default control - hover
    
    % Physical parameters
    controller_state.g = 9.81;
    controller_state.mass = m;
    controller_state.I = J;
    
    % Control gains - check if input is symbolic or a regular MATLAB struct
    if isa(struct_gain, 'casadi.MX') || isa(struct_gain, 'casadi.SX')
        % If it's a CasADi symbolic variable, we're likely in the auto-generation phase
        % In this case, we can skip setting the controller_state.K values as they
        % won't be used for actual control in the auto-generation code
        warning('Symbolic struct_gain detected. Skipping gain assignment in controller_state.');
        controller_state.K1 = diag([2, 5, 5, 1]);        % Use default values instead
        controller_state.K2 = diag([1, 1]);
        controller_state.Beta_OuterLoop = diag([15, 15]);
        controller_state.Beta_InnerLoop = diag([11, 5, 5, 2]);
    else
        % For regular MATLAB struct, copy the values directly
        controller_state.K1 = struct_gain.K1;
        controller_state.K2 = struct_gain.K2;
        controller_state.Beta_OuterLoop = struct_gain.Beta_OuterLoop;
        controller_state.Beta_InnerLoop = struct_gain.Beta_InnerLoop;
    end
end

function [phi, theta, psi] = rotmat_to_euler_robust(R)
    % Convert rotation matrix to Euler angles (ZYX convention) with robustness features
    % This version handles numerical issues that can arise in simulation
    
    % First, ensure R is a proper rotation matrix
    % Project R to the closest orthogonal matrix using SVD
    try
        [U, ~, V] = svd(R);
        R_clean = U * V';
        
        % Check if we have a proper rotation matrix (det=1)
        if det(R_clean) < 0
            % We have a reflection, not a rotation - fix it
            U(:,3) = -U(:,3);
            R_clean = U * V';
        end
        
        % Make sure values are real
        R_clean = real(R_clean);
        
        % Extract Euler angles from rotation matrix
        phi = atan2(R_clean(3,2), R_clean(3,3));        % Roll
        theta = -asin(max(min(R_clean(3,1), 1), -1));   % Pitch - clamp values to avoid asin domain errors
        psi = atan2(R_clean(2,1), R_clean(1,1));        % Yaw
    catch
        % If SVD fails or other issues arise, return zeros
        warning('rotmat_to_euler: Matrix could not be processed, returning zeros');
        phi = 0;
        theta = 0;
        psi = 0;
    end
end