import numpy as np

def jacobi_method(A, b, eps=1e-3, max_iter=1000, verbose=True):
    n = A.shape[0]
    x = np.zeros(n)  # початкове наближення (нульове)
    x_prev = np.ones(n) * 100  # щоб умова циклу спрацювала

    # Перевірка діагонального переважання
    convergent = True
    for i in range(n):
        row_sum = sum(abs(A[i][j]) for j in range(n) if j != i)
        if abs(A[i][i]) <= row_sum:
            print(f"Увага: рядок {i+1} не задовольняє умову діагонального переважання")
            convergent = False
    if convergent:
        print("Умова діагонального переважання виконана — метод має шанс збігтися")

    iter_count = 0
    while np.max(np.abs(x - x_prev)) > eps and iter_count < max_iter:
        x_prev = x.copy()
        for i in range(n):
            s = sum(A[i][j] * x_prev[j] for j in range(n) if j != i)
            x[i] = (b[i] - s) / A[i][i]

        iter_count += 1

    if iter_count == max_iter:
        print("Увага: досягнуто максимум ітерацій, метод міг не збігтися")
    else:
        print(f"\nМетод збігся за {iter_count} ітерацій")

    return x

# Матриця A та вектор b
A = np.array([
    [4, 0, 1, 0],
    [0, 3, 0, 2],
    [1, 0, 5, 1],
    [0, 2, 1, 4]
])
b = np.array([12, 19, 27, 30])

# Виклик методу Якобі (з твого коду)
solution = jacobi_method(A, b)
print("\nРозв'язок (метод Якобі):", solution.astype(np.float32))

# ∞-норма матриці
norm_A = np.linalg.norm(A, np.inf)
# ∞-норма оберненої матриці
norm_invA = np.linalg.norm(np.linalg.inv(A), np.inf)
# Число обумовленості
cond_number = norm_A * norm_invA

print(f"∞-норма матриці A: {norm_A:.3f}")
print(f"∞-норма оберненої матриці A^-1: {norm_invA:.3f}")
print(f"Число обумовленості (∞-норма): {cond_number:.3f}")