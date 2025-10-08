import numpy as np
import matplotlib.pyplot as plt

class UAVPathPlanning:
    def __init__(self, terrain_size, threats, obstacles, uav_start, uav_end, uav_altitude, vmax, gamma):
        self.terrain_size = terrain_size
        self.threats = threats
        self.obstacles = obstacles
        self.uav_start = np.array(uav_start)
        self.uav_end = np.array(uav_end)
        self.uav_altitude = uav_altitude
        self.vmax = vmax
        self.gamma = gamma

    def evaluate_path(self, path, wind_speed, t):
        path_length = np.sum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))
        altitude_changes = np.mean(np.abs(np.diff(path[:, 2])))
        energy_efficiency = path_length * (1 + altitude_changes)
        safety = sum([
            1 / (1 + np.exp(-np.linalg.norm(path_point[:2] - threat[:2]) / threat[2]))
            for threat in self.threats for path_point in path
        ])
        threat_avoidance = safety  # Treating safety as threat avoidance for this context
        obstacle_penalty = sum([
            np.exp(-np.linalg.norm(path_point[:2] - obstacle[:2])**2 / (2 * (self.vmax**2)))
            for obstacle in self.obstacles for path_point in path
        ])
        weather_factor = self.gamma * (1 + wind_speed / self.vmax)

        return path_length, energy_efficiency, 1/safety, threat_avoidance, obstacle_penalty, weather_factor

class MultiObjectivePSO:
    def __init__(self, num_particles, dimensions, bounds, num_iterations):
        self.num_particles = num_particles
        self.dimensions = dimensions
        self.bounds = bounds
        self.num_iterations = num_iterations

        self.positions = np.random.uniform(bounds[0], bounds[1], (num_particles, dimensions))
        self.velocities = np.zeros((num_particles, dimensions))
        self.personal_best_positions = np.copy(self.positions)
        self.personal_best_scores = np.full(num_particles, np.inf)
        self.global_best_score = np.inf
        self.objective_values = []  # Store objective values for all particles

    def optimize(self, objective_function):
        for iteration in range(self.num_iterations):
            current_objective_values = []
            for i, position in enumerate(self.positions):
                path = position.reshape(-1, 3)
                scores = objective_function(path)
                current_objective_values.append(scores[:4])  # Storing first four objectives

                if sum(scores) < self.personal_best_scores[i]:
                    self.personal_best_positions[i] = position
                    self.personal_best_scores[i] = sum(scores)

                if sum(scores) < self.global_best_score:
                    self.global_best_score = sum(scores)

            self.objective_values.extend(current_objective_values)
            inertia_weight = 0.5
            cognitive_component = 1.5
            social_component = 1.5

            for i in range(self.num_particles):
                r1 = np.random.uniform(0, 1, self.dimensions)
                r2 = np.random.uniform(0, 1, self.dimensions)
                
                cognitive_velocity = cognitive_component * r1 * (self.personal_best_positions[i] - self.positions[i])
                social_velocity = social_component * r2 * (self.personal_best_positions[i] - self.positions[i])

                self.velocities[i] = inertia_weight * self.velocities[i] + cognitive_velocity + social_velocity
                self.positions[i] += self.velocities[i]
                self.positions[i] = np.clip(self.positions[i], self.bounds[0], self.bounds[1])

    def get_pareto_front(self):
        objectives = np.array(self.objective_values)
        is_pareto = np.ones(objectives.shape[0], dtype=bool)
        for i, c in enumerate(objectives):
            if is_pareto[i]:
                is_pareto[is_pareto] = np.any(objectives[is_pareto] < c, axis=1)  # Keep only non-dominated points
                is_pareto[i] = True  # Keep this point as it's not compared against itself
        return objectives[is_pareto]

def plot_pareto_front(objectives, objective_names, title):
    plt.figure()
    plt.scatter(objectives[:, 0], objectives[:, 1], c='red', label='Pareto Front')
    plt.xlabel(objective_names[0])
    plt.ylabel(objective_names[1])
    plt.title(title)
    plt.legend()
    plt.show()

# Example Execution
if __name__ == "__main__":
    # Define problem parameters
    terrain_size = (100, 100)
    threats = [(20, 30, 10), (50, 60, 15), (80, 20, 20)]
    obstacles = [(40, 50), (70, 80)]
    uav_start = (0, 0, 10)
    uav_end = (100, 100, 10)
    uav_altitude = 10
    vmax = 20
    gamma = 1.0

    planning_problem = UAVPathPlanning(terrain_size, threats, obstacles, uav_start, uav_end, uav_altitude, vmax, gamma)

    def objective_function(position):
        wind_speed = np.random.uniform(0, vmax)
        t = 0
        path = np.vstack((uav_start, position.reshape(-1, 3), uav_end))
        return planning_problem.evaluate_path(path, wind_speed, t)

    # PSO Parameters
    num_particles = 50
    dimensions = 15
    bounds = (np.zeros(dimensions * 3), np.tile((*terrain_size, 20), dimensions))
    num_iterations = 100

    # Run PSO
    pso = MultiObjectivePSO(num_particles, dimensions * 3, bounds, num_iterations)
    pso.optimize(objective_function)

    # Plot Pareto front for Path Length vs Energy Efficiency
    pareto_front_length_efficiency = pso.get_pareto_front()
    plot_pareto_front(pareto_front_length_efficiency[:, [0, 1]], ['Path Length', 'Energy Efficiency'], 'Pareto Front: Path Length vs Energy Efficiency')

    # Plot Pareto front for Path Length vs Threat Avoidance
    plot_pareto_front(pareto_front_length_efficiency[:, [0, 3]], ['Path Length', 'Threat Avoidance'], 'Pareto Front: Path Length vs Threat Avoidance')
