#scalar to one dimension
import numpy as np 
arr = np.array([1, 2, 3, 4])
res = arr + 1
print(res)

#broadcasting 1D to 2D
import numpy as np
arr1d = np.array([2, 4, 6])
arr2d = np.array([[1, 3, 5], [7, 9, 11]])
res = arr1d + arr2d
print(res)

#scalar to 1D multi
import numpy as np 
arr = np.array([1, 2, 3, 4])
res = arr *  1
print(res)

#1D to 2D multi
import numpy as np
arr1d = np.array([2, 4, 6])
arr2d = np.array([[1, 3, 5], [7, 9, 11]])
res = arr1d * arr2d
print(res)

#matrix mul
import numpy as np
m = np.array([[1, 2]])
n = np.array([10, 20])
res = m * n
print(res)

#broadcasting w conditional oparations 
import numpy as np
arrc1 = np.array([45, 23, 21, 78])
arrc2 = np.array(["above", "below"])
res= np.where(arrc1> 25, arrc2[0], arrc2[1])
print(res)