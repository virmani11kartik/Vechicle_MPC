import matplotlib.pyplot as plt

def evaluate_policy(params, model, vehicle, num_episodes=10, episode_length=100):
    """
    Evaluate the trained policy on multiple episodes.
    """
    rewards = []
    trajectories = []

    for episode in range(num_episodes):
        # Reset the vehicle state
        vehicle.reset(friction=0.8, slope=5.0)  # Example: moderate terrain
        
        episode_rewards = []
        trajectory = []

        for step in range(episode_length):
            # Get current state
            state = vehicle.get_state()
            
            # Predict action using the trained policy
            raw_action = model.apply(params, state)
            # Clip actions
            action = jnp.clip(raw_action, [-vehicle.max_steer, -vehicle.max_throttle],
                                            [vehicle.max_steer, vehicle.max_throttle])
            
            # Update vehicle dynamics
            vehicle.state = vehicle.update(state, action[0], action[1])
            
            # Compute reward
            reward = reward_fn.calculate(vehicle.get_state(), desired_trajectory=jnp.array([10, 5]))
            episode_rewards.append(reward)
            
            # Save trajectory (position only for simplicity)
            trajectory.append(vehicle.state[:2])  # x, y

        rewards.append(jnp.sum(episode_rewards))
        trajectories.append(jnp.array(trajectory))

    return rewards, trajectories


def visualize_results(rewards, trajectories):
    """
    Visualize rewards and trajectories.
    """
    # Plot rewards
    plt.figure(figsize=(12, 6))
    plt.plot(rewards, label="Episode Reward")
    plt.title("Rewards per Episode")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.legend()
    plt.show()

    # Plot trajectories
    plt.figure(figsize=(12, 6))
    for trajectory in trajectories:
        plt.plot(trajectory[:, 0], trajectory[:, 1], label="Trajectory")
    plt.title("Trajectories")
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.legend()
    plt.show()
