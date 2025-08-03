import jax
import jax.numpy as jnp

# Define vehicle parameters
L = 2.5  # Wheelbase (m)

# Kinematic bicycle model
def vehicle_model(state, control, dt=0.1):
    """
    state: [x, y, theta, v] vehicle state
    control: [delta, a] control inputs (steering angle, throttle)
    dt: time step
    """
    x, y, theta, v = state
    delta, a = control

    # Update state
    dx = v * jnp.cos(theta) * dt
    dy = v * jnp.sin(theta) * dt
    dtheta = v / L * jnp.tan(delta) * dt
    dv = a * dt

    # New state after applying control
    new_state = jnp.array([x + dx, y + dy, theta + dtheta, v + dv])
    return new_state


def cost_function(state, control, reference, alpha=1.0, beta=1.0, gamma=1.0, delta_max=0.5, v_max=10.0):
    """
    state: [x, y, theta, v]
    control: [delta, a]
    reference: [x_ref, y_ref, theta_ref]
    """
    x, y, theta, v = state
    x_ref, y_ref, theta_ref = reference

    # Tracking error
    tracking_error = (x - x_ref)**2 + (y - y_ref)**2 + (theta - theta_ref)**2
    
    # Control effort (penalizing large steering and throttle)
    control_effort = gamma * control[0]**2 + delta_max * control[1]**2

    # Overall cost
    cost = alpha * tracking_error + control_effort
    return cost

from scipy.optimize import minimize

# Define the MPC optimization problem
def mpc_optimize(state, reference_trajectory, horizon=10):
    """
    state: current state of the vehicle [x, y, theta, v]
    reference_trajectory: desired trajectory for the MPC horizon
    horizon: number of steps for the prediction horizon
    """
    # Initial guess for control inputs
    control_guess = jnp.zeros((horizon, 2))  # [delta, a] for each time step

    # Optimization loop for each time step in the prediction horizon
    def objective(control_seq):
        total_cost = 0
        current_state = state
        for t in range(horizon):
            control = control_seq[t]
            current_state = vehicle_model(current_state, control)  # Apply vehicle model
            total_cost += cost_function(current_state, control, reference_trajectory[t])
        return total_cost

    # Initial control sequence
    control_seq_init = jnp.zeros((horizon, 2))  # [delta, a]

    # Solve the optimization problem
    result = minimize(objective, control_seq_init.flatten(), method="SLSQP", options={"disp": False})
    optimized_controls = result.x.reshape((horizon, 2))
    return optimized_controls[0]  # Return the first control input for the current time step
