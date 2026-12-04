import numpy as np

# A = np.array([3, 4])
# B = np.array([6, 8])
A = np.array([1, 0])
B = np.array([1, 1])

dot_product = np.dot(A, B)
# dot product = 3*6 + 4*8 = 18 + 32 = 50

magnitude_A = np.linalg.norm(A)
# magnitude = sqrt(3^2 + 4^2) = sqrt(9 + 16) = sqrt(25) = 5

magnitude_B = np.linalg.norm(B)
# magnitude = sqrt(6^2 + 8^2) = sqrt(36 + 64) = sqrt(100) = 10

similarity = dot_product / (magnitude_A * magnitude_B)
print(similarity)
# similarity = 50 / (5 * 10) = 50 / 50 = 1

