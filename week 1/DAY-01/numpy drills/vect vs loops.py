import numpy as np
a = np.arange(5)
b = np.arange(5, 10)

# Vctor
vec_add = a + b
print(vec_add)

# Loop
loop_add = []
for i in range(len(a)):
    loop_add.append(a[i] + b[i])
print(loop_add)

