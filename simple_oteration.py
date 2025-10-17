import numpy as np
from itertools import permutations

# Вхідні дані
A = np.array([
    [7, 2, 3, 0],
    [0, 3, 2, 6],
    [2, 5, 1, 0],
    [0, 1, 4, 2]
], dtype=float)

B = np.array([32, 47, 23, 29], dtype=float)

# Перевірка діагонального переважання
def has_dominant_diagonal(A):
    n = A.shape[0]
    for i in range(n):
        if abs(A[i,i]) < sum(abs(A[i,j]) for j in range(n) if j != i):
            return False
    return True

# Спроба переставити рядки для діагонального переважання
def make_dominant_diagonal(A, B):
    n = A.shape[0]
    for perm in permutations(range(n)):
        A_perm = A[list(perm), :]
        if has_dominant_diagonal(A_perm):
            B_perm = B[list(perm)]
            return A_perm, B_perm
    return None, None

if not has_dominant_diagonal(A):
    print("Матриця не має діагонального переважання. Спроба перестановки рядків...")
    A_new, B_new = make_dominant_diagonal(A, B)
    if A_new is None:
        print("Не вдалося створити діагональне переважання. Метод може не сходитися!")
    else:
        A, B = A_new, B_new
        print("Рядки переставлено для діагонального переважання.")

# Функція φ(x) для методу простих ітерацій
def phi(x):
    x1 = (B[0] - A[0,1]*x[1] - A[0,2]*x[2] - A[0,3]*x[3]) / A[0,0]
    x2 = (B[1] - A[1,0]*x[0] - A[1,2]*x[2] - A[1,3]*x[3]) / A[1,1]
    x3 = (B[2] - A[2,0]*x[0] - A[2,1]*x[1] - A[2,3]*x[3]) / A[2,2]
    x4 = (B[3] - A[3,0]*x[0] - A[3,1]*x[1] - A[3,2]*x[2]) / A[3,3]
    return np.array([x1, x2, x3, x4])

# Ітераційний процес
x = np.zeros(4)
accuracy = 1e-5
max_iter = 10000

for k in range(max_iter):
    x_new = phi(x)
    error = np.max(np.abs(x_new - x))
    if error < accuracy:
        x = x_new
        break
    x = x_new

print("\nРозв'язок:")
for i, val in enumerate(x, start=1):
    print(f"x{i} = {val:.5f}")

print(f"\nКількість ітерацій: {k+1}")
print(f"Похибка: {error:.2e}")

A_inv = np.linalg.inv(A)
norm_A = np.max(np.sum(np.abs(A), axis=1))
norm_A_inv = np.max(np.sum(np.abs(A_inv), axis=1))
cond_number = norm_A * norm_A_inv
print("\n∞-норма матриці A: ", norm_A)
print("∞-норма оберненої матриці A^-1: ", norm_A_inv)
print(f"Число обумовленості (∞-норма): {cond_number:.2e}")

# Обчислення нев’язки (residual)
residual = np.linalg.norm(B - A @ x)
print(f"\nНев’язка: {residual:.2e}")