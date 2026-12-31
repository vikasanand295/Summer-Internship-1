#dot product 
import numpy as np
a = np.array([1, 2, 3 , 4, 5])
b = np.array([6, 7, 8, 9, 10])
dot_product = np.dot(a, b)
print(dot_product)
print()

#matrix mul 3X3
import numpy as np
m1 = np.array([[2, 5, 7], [1, 3, 6], [5, 9, 10]])
m2 = np.array([[6, 7, 9], [6, 9, 3], [7, 8, 12]])
print(np.matmul(m1, m2.T))
print()

#matrix mul 2x3
import numpy as np
m1= np.array([[2, 6, 8], [5, 9, 10]])
m2= np.array([[5, 1, 9], [3, 5, 7]])
print(np.matmul(m1, m2.T))
print()

#normalisation
import numpy as np
data = np.array([5, 6, 7, 8, 9], dtype=float)
d_min = data.min()
d_max = data.max()
normalized= (data - d_min) / (d_max - d_min)
print(normalized)