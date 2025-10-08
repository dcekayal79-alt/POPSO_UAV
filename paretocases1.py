import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import distance

# Generate some sample data for Pareto analysis
def generate_pareto_front(num_points, scenario='default'):
    # Simulate a Pareto front (trade-off between two objectives: Path Length and Energy Efficiency)
    if scenario == 'default':
        x = np.linspace(0, 10, num_points)  # Path Length
        y = 10 - x + np.random.uniform(-0.5, 0.5, num_points)  # Energy Efficiency (inversely related to path length)
    elif scenario == 'complex':
        x = np.linspace(0, 10, num_points)  # Path Length
        y = np.sin(x) + 5 + np.random.uniform(-0.5, 0.5, num_points)  # More complex trade-off
    elif scenario == 'high_noise':
        x = np.linspace(0, 10, num_points)  # Path Length
        y = 10 - np.sin(x) + np.random.uniform(-3, 3, num_points)  # Higher noise, more fluctuation in energy efficiency
    elif scenario == 'sinusoidal':
        x = np.linspace(0, 10, num_points)  # Path Length
        y = np.cos(x) + 5 + np.random.uniform(-0.5, 0.5, num_points)  # Sinusoidal variation in Energy Efficiency
    return np.column_stack((x, y))

# Non-dominated sorting function to identify Pareto front
def non_dominated_sorting(data):
    front = []
    for i, point in enumerate(data):
        # Check if this point is dominated by any other point
        dominated = False
        for j, other_point in enumerate(data):
            if all(other_point <= point) and any(other_point < point):
                dominated = True
                break
        if not dominated:
            front.append(i)
    return front

# Different test cases for Pareto front analysis
def plot_pareto_front(ax, num_points=100, scenario='default', algorithms=None):
    # Plot the Pareto front for each algorithm
    for algorithm in algorithms:
        # Generate Pareto front data
        pareto_data = generate_pareto_front(num_points, scenario)
        
        # Non-dominated sorting to identify the Pareto front
        pareto_indices = non_dominated_sorting(pareto_data)
        
        # Plot the non-dominated points (Pareto front)
        pareto_front = pareto_data[pareto_indices]
        ax.plot(pareto_front[:, 0], pareto_front[:, 1], marker='o', label=f'{algorithm}')
    
    ax.set_xlabel('Path Length(km)')
    ax.set_ylabel('Energy Efficiency(watts)')
    ax.set_title(f'Pareto Front - {scenario}')
    ax.grid(True)
    ax.legend()

# List of algorithms
algorithms = ['MOPSO', 'NSGA-II', 'MODE', 'SPEA2', 'POPSO', 'UMOJS', 'NMOPSO', 'MOEA/D']

# Create a figure with multiple subplots to test different cases (4 subplots)
fig, axs = plt.subplots(2, 2, figsize=(14, 12))  # 2x2 grid of subplots

# Test case 1: Default Pareto front with basic data
plot_pareto_front(axs[0, 0], scenario='default', algorithms=algorithms)

# Test case 2: More complex Pareto front with noisy data
plot_pareto_front(axs[0, 1], scenario='complex', algorithms=algorithms)

# Test case 3: Pareto front for higher noise
plot_pareto_front(axs[1, 0], scenario='high_noise', algorithms=algorithms)

# Test case 4: Sinusoidal variation in objectives
plot_pareto_front(axs[1, 1], scenario='sinusoidal', algorithms=algorithms)

# Adjust layout to avoid overlap
plt.tight_layout()
plt.suptitle('Pareto Front Analysis for Path Length vs. Energy Efficiency', fontsize=16)
plt.subplots_adjust(top=0.9)  # Adjust the title space

plt.show()
