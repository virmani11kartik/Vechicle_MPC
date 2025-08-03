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
x_low = zeros(n_samples, 5); % Low-fidelity states
x_high = zeros(n_samples, 5); % High-fidelity states
u = zeros(n_samples, 2); % Inputs: [steering angle delta, acceleration a]
theta = zeros(n_samples, 2); % External factors: [slope, friction]
y_low = zeros(n_samples, 5); % Low-fidelity outputs
y_high = zeros(n_samples, 5); % High-fidelity outputs

% Initial conditions
x_low(1, :) = [0, 0, 0, 10, 0]; % Initial low-fidelity state
x_high(1, :) = [0, 0, 0, 10, 0]; % Initial high-fidelity state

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
    
    %% Low-Fidelity Model (ignores slope and friction effects)
    xi_low = x_low(i, :);
    v_low = xi_low(4); psi_low = xi_low(3);
    x_dot_low = v_low * cos(psi_low);
    y_dot_low = v_low * sin(psi_low);
    psi_dot_low = v_low * tan(delta) / L;
    v_dot_low = a; % No friction or slope effects
    yaw_rate_dot_low = psi_dot_low; % Same as psi_dot
    
    % Store low-fidelity outputs
    y_low(i, :) = [x_dot_low, y_dot_low, psi_dot_low, v_dot_low, yaw_rate_dot_low];
    
    % Update low-fidelity state
    x_low(i + 1, :) = xi_low + [x_dot_low, y_dot_low, psi_dot_low, v_dot_low, yaw_rate_dot_low] * dt;
    
    %% High-Fidelity Model (includes slope and friction effects)
    xi_high = x_high(i, :);
    v_high = xi_high(4); psi_high = xi_high(3);
    gravity_force = g * sin(slope);      % Component of gravity along the slope
    friction_force = friction * g;      % Frictional force (proportional to normal force)
    x_dot_high = v_high * cos(psi_high);
    y_dot_high = v_high * sin(psi_high);
    psi_dot_high = v_high * tan(delta) / L;
    v_dot_high = a - friction_force + gravity_force; % Includes friction and slope
    yaw_rate_dot_high = psi_dot_high; % Same as psi_dot
    
    % Store high-fidelity outputs
    y_high(i, :) = [x_dot_high, y_dot_high, psi_dot_high, v_dot_high, yaw_rate_dot_high];
    
    % Update high-fidelity state
    x_high(i + 1, :) = xi_high + [x_dot_high, y_dot_high, psi_dot_high, v_dot_high, yaw_rate_dot_high] * dt;
end

% Trim last unused entries
u(end, :) = [];
theta(end, :) = [];
y_low(end, :) = [];
y_high(end, :) = [];

% Combine data for GP training
data_low = [x_low(1:end-1, :), u, y_low];
data_high = [x_high(1:end-1, :), u, theta, y_high];

% Save to files
writematrix(data_low, 'low_fidelity_data2.csv');
writematrix(data_high, 'high_fidelity_data2.csv');
disp('Low and high-fidelity data generated and saved.');
