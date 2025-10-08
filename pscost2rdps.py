import numpy as np
import matplotlib.pyplot as plt

# Problem Setup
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
        obstacle_penalty = sum([
            np.exp(-np.linalg.norm(path_point[:2] - obstacle[:2])**2 / (2 * (self.vmax**2)))
            for obstacle in self.obstacles for path_point in path
        ])
        weather_factor = self.gamma * (1 + wind_speed / self.vmax)
        w1, w2, w3, w4, w5 = 1.0, 1.0, 1.0, 1.0, 1.0
        dynamic_cost = (w1 * path_length +
                        w2 * energy_efficiency +
                        w3 / safety +
                        w4 * obstacle_penalty +
                        w5 * weather_factor)
        return dynamic_cost, path_length

import matplotlib.pyplot as plt

def plot_initial_positions(positions, dimensions, title="Initial Particle Positions"):
    num_particles = positions.shape[0]
    if dimensions == 2:
        x = positions[:, 0]
        y = positions[:, 1]
        plt.figure(figsize=(8, 6))
        plt.scatter(x, y, c="blue", label="Particles", s=50)
        plt.title(title)
        plt.xlabel("X Coordinate")
        plt.ylabel("Y Coordinate")
        plt.grid(True)
        plt.legend()
        plt.show()
    elif dimensions == 3:
        from mpl_toolkits.mplot3d import Axes3D
        x = positions[:, 0]
        y = positions[:, 1]
        z = positions[:, 2]
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(x, y, z, c="blue", label="Particles", s=50)
        ax.set_title(title)
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")
        ax.set_zlabel("Z Coordinate")
        plt.legend()
        plt.show()
    else:
        print(f"Cannot plot for {dimensions} dimensions. Supported: 2D or 3D only.")

class MultiObjectivePSO:
    def __init__(self, num_particles, dimensions, bounds, num_iterations):
        self.num_particles = num_particles
        self.dimensions = dimensions
        self.bounds = bounds
        self.num_iterations = num_iterations

        # Random deterministic initialization
        self.positions = np.zeros((num_particles, dimensions))
        for i in range(num_particles):
            deterministic_component = np.linspace(bounds[0], bounds[1], num_particles)[i]
            random_component = np.random.uniform(-0.05, 0.05, dimensions) * (bounds[1] - bounds[0])
            self.positions[i] = deterministic_component + random_component
        
        self.velocities = np.zeros((num_particles, dimensions))
        self.personal_best_positions = np.copy(self.positions)
        self.global_best_position = None
        self.personal_best_scores = np.full(num_particles, np.inf)
        self.global_best_score = np.inf

        self.best_scores_over_iterations = []

    def optimize(self, objective_function):
        # Define ranges for PSO parameters
        wm_start, wm_end = 0.9, 0.4
        c1_start, c1_end = 2.5, 1.5
        c2_start, c2_end = 0.5, 2.5

        for iteration in range(self.num_iterations):
            for i, position in enumerate(self.positions):
                path = position.reshape(-1, 3)
                scores = objective_function(path)
                if sum(scores) < self.personal_best_scores[i]:
                    self.personal_best_positions[i] = position
                    self.personal_best_scores[i] = sum(scores)
                if sum(scores) < self.global_best_score:
                    self.global_best_position = position
                    self.global_best_score = sum(scores)
            self.best_scores_over_iterations.append(self.global_best_score)

            # Dynamic update of PSO parameters
            wm = wm_start - (wm_start - wm_end) * (iteration / self.num_iterations)
            c1 = c1_start - (c1_start - c1_end) * (iteration / self.num_iterations)
            c2 = c2_start + (c2_end - c2_start) * (iteration / self.num_iterations)

            for i in range(self.num_particles):
                r1 = np.random.uniform(0, 1, self.dimensions)
                r2 = np.random.uniform(0, 1, self.dimensions)
                cognitive_velocity = c1 * r1 * (self.personal_best_positions[i] - self.positions[i])
                social_velocity = c2 * r2 * (self.global_best_position - self.positions[i])
                self.velocities[i] = wm * self.velocities[i] + cognitive_velocity + social_velocity
                self.positions[i] += self.velocities[i]
                self.positions[i] = np.clip(self.positions[i], self.bounds[0], self.bounds[1])
        return self.global_best_position

# Example usage in the PSO optimization loop
if __name__ == "__main__":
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

    num_particles = 200
    dimensions = 15
    bounds = (np.zeros(dimensions * 3), np.tile((*terrain_size, 20), dimensions))
    num_iterations = 800

    pso = MultiObjectivePSO(num_particles, dimensions * 3, bounds, num_iterations)
    best_position = pso.optimize(objective_function)
    plot_initial_positions(pso.positions, dimensions=3, title="Initial Particle Positions (3D)")

    print(f"The best cost achieved is: {pso.global_best_score}")

    if best_position is not None:
        best_path = np.vstack((uav_start, best_position.reshape(-1, 3), uav_end))
        from scipy.interpolate import CubicSpline
        x_points = best_path[:, 0]
        y_points = best_path[:, 1]
        z_points = best_path[:, 2]
        cs_x = CubicSpline(np.arange(len(x_points)), x_points)
        cs_y = CubicSpline(np.arange(len(y_points)), y_points)
        cs_z = CubicSpline(np.arange(len(z_points)), z_points)
        smooth_t = np.linspace(0, len(x_points) - 1, 500)
        smooth_x = cs_x(smooth_t)
        smooth_y = cs_y(smooth_t)
        smooth_z = cs_z(smooth_t)
        plt.figure()
        plt.plot(smooth_x, smooth_y, label="Smoothed Path", color="blue")
        plt.scatter(best_path[:, 0], best_path[:, 1], color="orange", label="Waypoints")
        for threat in threats:
            circle = plt.Circle((threat[0], threat[1]), threat[2], color='r', alpha=0.3)
            plt.gca().add_artist(circle)
        plt.legend()
        plt.title("UAV Path Planning using Random Initialization")
        plt.xlabel("X Coordinate")
        plt.ylabel("Y Coordinate")
        plt.show()
    else:
        raise ValueError("No valid path found. Check the PSO parameters or the bounds.")

    plt.figure()
    plt.plot(range(num_iterations), pso.best_scores_over_iterations, label="Best Cost")
    plt.xlabel("Iteration")
    plt.ylabel("Best Cost")
    plt.title("Best Cost vs. Iteration")
    plt.legend()
    plt.show()
