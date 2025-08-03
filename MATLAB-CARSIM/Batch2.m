% Define parameters
L = 2.5;                % Wheelbase of the vehicle (m)
dt = 0.1;               % Time step (s)
t_max = 2000;             % Simulation time (s)
n_samples = t_max / dt; % Number of time steps
g = 9.81;               % Acceleration due to gravity (m/s^2)

% External conditions (random slope and friction values for each sample)
slope_range = [0, 0.1]; % Slope range (rad)
friction_range = [0.6, 1.0]; % Friction coefficient range

% Allocate arrays
x = zeros(n_samples, 5); % States: [x, y, psi, v, yaw_rate]
u = zeros(n_samples, 2); % Inputs: [steering angle delta, acceleration a]
theta = zeros(n_samples, 2); % External factors: [slope, friction]
y = zeros(n_samples, 5); % Outputs: [x_dot, y_dot, psi_dot, v_dot, yaw_rate_dot]

% Initial conditions
x(1, :) = [0, 0, 0, 10, 0]; % [x, y, psi, v, yaw_rate] with initial velocity of 10 m/s

% Generate data
for i = 1:n_samples - 1
    % Random inputs
    delta = deg2rad(-30 + 60 * rand()); % Steering angle (-30° to 30°)
    a = -2 + 4 * rand();                % Acceleration (-2 to 2 m/s^2)
    slope = slope_range(1) + diff(slope_range) * rand(); % Slope (affects gravity component)
    friction = friction_range(1) + diff(friction_range) * rand(); % Friction
    
    % Store inputs and external factors
    u(i, :) = [delta, a];
    theta(i, :) = [slope, friction];
    
    % Current state
    xi = x(i, :);
    v = xi(4); psi = xi(3);
    
    % Compute the longitudinal force due to gravity, considering slope
    gravity_force = g * sin(slope);  % Component of gravity along the slope
    
    % Compute frictional force (affects acceleration)
    friction_force = friction * g;   % Frictional force (proportional to normal force)

    % Compute derivatives
    x_dot = v * cos(psi);
    y_dot = v * sin(psi);
    psi_dot = v * tan(delta) / L;
    v_dot = a - friction_force + gravity_force;  % Include friction and slope effects
    yaw_rate_dot = psi_dot; % Same as psi_dot in bicycle model
    
    % Store outputs
    y(i, :) = [x_dot, y_dot, psi_dot, v_dot, yaw_rate_dot];
    
    % Update state for next step
    x(i + 1, :) = xi + [x_dot, y_dot, psi_dot, v_dot, yaw_rate_dot] * dt;
end

% Trim last unused entries
u(end, :) = [];
theta(end, :) = [];
y(end, :) = [];

% Combine data for GP training
data = [x(1:end-1, :), u, theta, y];

% Save to file
writematrix(data, 'gp_training_data_with_effects1.csv');
disp('Training data generated and saved to gp_training_data_with_effects.csv');
