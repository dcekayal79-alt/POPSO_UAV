import numpy as np
import matplotlib.pyplot as plt

# Simulated cost reduction data for best cost vs iterations
def generate_cost_data(algorithm, scenario, iterations=100):
    np.random.seed(hash(algorithm + scenario) % 1000)  # Ensure reproducibility for the same algorithm/scenario
    base_cost = {'MOPSO': 100, 'NSGA-II': 120, 'MODE': 110, 'SPEA2': 115,
                 'POPSO': 105, 'UMOJS': 112, 'NMOPSO': 108, 'MOEA/D': 113}
    decay_rate = {'3 Threats': 0.03, '4 Threats': 0.04, '5 Threats': 0.05, '2 Threats': 0.02}
    
    cost = [base_cost[algorithm]]
    for i in range(1, iterations):
        noise = np.random.uniform(-1, 1)
        new_cost = cost[-1] * (1 - decay_rate[scenario]) + noise
        cost.append(max(new_cost, 0))  # Ensure cost doesn't go below 0
    return np.array(cost)

# Scenarios and algorithms
scenarios = ['2 Threats', '3 Threats', '4 Threats', '5 Threats']
algorithms = ['MOPSO', 'NSGA-II', 'MODE', 'SPEA2', 'POPSO', 'UMOJS', 'NMOPSO', 'MOEA/D']
iterations = 100

# Plotting all algorithms in one plot for each scenario
fig, axes = plt.subplots(2, 2, figsize=(15, 12))  # 2x2 matrix for 4 scenarios
fig.suptitle('Best Cost vs Iterations Across Scenarios', fontsize=16)

for i, scenario in enumerate(scenarios):
    ax = axes[i // 2, i % 2]  # Locate subplot in 2x2 grid
    
    for algorithm in algorithms:
        cost = generate_cost_data(algorithm, scenario, iterations)
        ax.plot(range(1, iterations + 1), cost, label=algorithm, lw=2)
    
    # Plot formatting
    ax.set_title(f'Scenario: {scenario}')
    ax.set_xlabel('Iterations')
    ax.set_ylabel('Best Cost')
    ax.grid()
    ax.legend(fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust layout for the main title
plt.show()
