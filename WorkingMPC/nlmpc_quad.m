getQuadDynamicsAndJacobian;

nx = 12;
ny = 12;
nu = 4;
nlmpcobj = nlmpc(nx, ny, nu);

nlmpcobj.Model.StateFcn = "QuadrotorStateFcn";

nlmpcobj.Jacobian.StateFcn = @QuadrotorStateJacobianFcn;

rng(0)

validateFcns(nlmpcobj,rand(nx,1),rand(nu,1));

Ts = 0.1;
p = 18;
m = 2;
nlmpcobj.Ts = Ts;
nlmpcobj.PredictionHorizon = p;
nlmpcobj.ControlHorizon = m;

nlmpcobj.MV = struct( ...
    Min={0;0;0;0}, ...
    Max={10;10;10;10}, ...
    RateMin={-2;-2;-2;-2}, ...
    RateMax={2;2;2;2} ...
    );


nlmpcobj.Weights.OutputVariables = [1 1 1 1 1 1 0 0 0 0 0 0];


nlmpcobj.Weights.ManipulatedVariables = [0.1 0.1 0.1 0.1];

nlmpcobj.Weights.ManipulatedVariablesRate = [0.1 0.1 0.1 0.1];

% Specify the initial conditions
x = [7;-10;0;0;0;0;0;0;0;0;0;0];

% Nominal control target (average to keep quadrotor floating)
nloptions = nlmpcmoveopt;
nloptions.MVTarget = [4.9 4.9 4.9 4.9]; 
mv = nloptions.MVTarget;


% Simulation duration in seconds
Duration = 20;


% MV last value is part of the controller state
lastMV = mv;

% Store states for plotting purposes
xHistory = x';
uHistory = lastMV;

% Simulation loop
for k = 1:(Duration/Ts)

    % Set references for previewing
    t = linspace(k*Ts, (k+p-1)*Ts,p);
    yref = QuadReferenceTrajectory(t);

    % Compute control move with reference previewing
    xk = xHistory(k,:);
    [uk,nloptions,info] = nlmpcmove(nlmpcobj,xk,lastMV,yref',[],nloptions);

    % Store control move
    uHistory(k+1,:) = uk';
    lastMV = uk;

    % Simulate quadrotor for the next control interval (MVs = uk)
    ODEFUN = @(t,xk) QuadrotorStateFcn(xk,uk);
    [TOUT,XOUT] = ode45(ODEFUN,[0 Ts], xHistory(k,:)');

    noise_std = 0.051;  % Adjust as needed
    process_noise = noise_std * randn(1, length(XOUT(end,:)));

    xHistory(k+1,:) = XOUT(end,:) + process_noise;

end

% Generate reference trajectory for the full simulation duration
Tsteps = 0:Ts:Duration;
yref_all = zeros(length(Tsteps), nx);

for k = 1:length(Tsteps)
    t_ref = Tsteps(k);
    yref_k = QuadReferenceTrajectory(t_ref);
    yref_all(k,:) = yref_k(:)';  % ensure row vector
end

% Compute RMSE over time for selected states (e.g., positions 1:3 or all 1:6)
error = xHistory(:,1:3) - yref_all(:,1:3);  % track only positions & angles
rmse_per_state = sqrt(mean(error.^2));     % per state
rmse_total = sqrt(mean(vecnorm(error, 2, 2).^2));  % scalar RMSE over time

% Plot RMSE over time
figure;
plot(Tsteps, vecnorm(error,2,2), 'LineWidth', 2);
xlabel('Time (s)');
ylabel('Tracking Error (Euclidean norm)');
title(sprintf('Tracking RMSE (Total): %.4f', rmse_total));
grid on;

%plotquad;