import numpy as np
import matplotlib.pyplot as plt 
def cost_func(x, y):
       return x**2 + y**2
def gradient(x, y):
    return np.array([2 * x, 2 * y])
def gradient_descent(initial_x, initial_y, learning_rate, num_iterations=50):
    history = []
    x, y = initial_x, initial_y
    for _ in range(num_iterations):
     history.append((x, y, cost_func(x, y)))
    grad = gradient(x, y)
    x = x - learning_rate * grad[0]
    y = y - learning_rate * grad[1]      
    return np.array(history)

rates = [0.0001, 0.01, 0.5, 1.5]
initial_point = (-4.0, 100.0)
plt.figure(figsize=(10, 6))
for lr in rates:
    history = gradient_descent(initial_point[0], initial_point[1], lr)
    plt.plot(history[:, 2], label=f'LR = {lr}')

plt.title("Effect of Learning Rates on Gradient Descent (2 Variables)")
plt.xlabel("Iterations")
plt.ylabel("Cost Function Value")
plt.legend()
plt.grid(True)
plt.show()