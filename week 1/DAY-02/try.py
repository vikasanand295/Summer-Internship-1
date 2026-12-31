import numpy as np
import matplotlib.pyplot as plt 

def cost_func(x, y):
    return x**2 + y**2 + 15 * (np.cos(x) + np.cos(y))

def gradient(x, y):
    grad_x = 2 * x - 15 * np.sin(x)
    grad_y = 2 * y - 15 * np.sin(y)
    return np.array([grad_x, grad_y])

def gradient_descent(initial_x, initial_y, learning_rate, num_iterations=50):
    history = []
    x, y = initial_x, initial_y
    for _ in range(num_iterations):
        history.append((x, y, cost_func(x, y)))
        grad = gradient(x, y)
        x = x - learning_rate * grad[0]
        y = y - learning_rate * grad[1]          
    return np.array(history)

# Learning rates tailored to produce distinct wavy trajectories
rates = [0.01, 0.03, 0.08, 0.15]
initial_point = (25.0, -40.0)

plt.figure(figsize=(10, 6))
for lr in rates:
    history = gradient_descent(initial_point[0], initial_point[1], lr)
    plt.plot(history[:, 2], label=f'LR = {lr}', linewidth=2)

plt.title("Effect of Learning Rates on Gradient Descent (Wavy Cost Landscape)")
plt.xlabel("Iterations")
plt.ylabel("Cost Function Value")
plt.legend()
plt.grid(True)
plt.show()