function rmse_total = evaluateMPCWithTheta(theta)

Ts = 0.1;
Duration = 20;
p = 18;
m = 2;

nx = 12; ny = 12; nu = 4;

% Build NMPC controller with current weights
nlmpcobj = nlmpc(nx, ny, nu);
nlmpcobj.Model.StateFcn = "QuadrotorStateFcn";
nlmpcobj.Jacobian.StateFcn = @QuadrotorStateJacobianFcn;
nlmpcobj.Ts = Ts;
nlmpcobj.PredictionHorizon = p;
nlmpcobj.ControlHorizon = m;

nlmpcobj.MV = struct( ...
    Min={0;0;0;0}, ...
    Max={10;10;10;10}, ...
    RateMin={-2;-2;-2;-2}, ...
    RateMax={2;2;2;2} ...
    );

% Use theta as NMPC weights
nlmpcobj.Weights.OutputVariables = [theta(1:6)' zeros(1,6)];
nlmpcobj.Weights.ManipulatedVariables = theta(7:10)';
nlmpcobj.Weights.ManipulatedVariablesRate = [0.1 0.1 0.1 0.1];


validateFcns(nlmpcobj, rand(nx,1), rand(nu,1));

% Initial state
x = [7;-10;0;0;0;0;0;0;0;0;0;0];
lastMV = [4.9 4.9 4.9 4.9];
nloptions = nlmpcmoveopt;
nloptions.MVTarget = lastMV;

xHistory = x';

% Sim loop
for k = 1:(Duration/Ts)
    t = linspace(k*Ts, (k+p-1)*Ts, p);
    yref = QuadReferenceTrajectory(t);
    xk = xHistory(k,:);
    [uk, nloptions, ~] = nlmpcmove(nlmpcobj, xk, lastMV, yref', [], nloptions);

    ODEFUN = @(t,xk) QuadrotorStateFcn(xk,uk);
    [~, XOUT] = ode45(ODEFUN,[0 Ts], xHistory(k,:)');
    
    noise = 0.05 * randn(1, 12);
    xHistory(k+1,:) = XOUT(end,:) + noise;
    lastMV = uk;
end

% Generate reference trajectory
Tsteps = 0:Ts:Duration;
yref_all = zeros(length(Tsteps), nx);
for k = 1:length(Tsteps)
    yref_k = QuadReferenceTrajectory(Tsteps(k));
    yref_all(k,:) = yref_k(:)';
end

% Compute RMSE for position tracking
error = xHistory(:,1:3) - yref_all(:,1:3);
rmse_total = sqrt(mean(vecnorm(error,2,2).^2));
end
