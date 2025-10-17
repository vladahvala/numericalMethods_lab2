import numpy as np

def squareRootMethod(aMatrix, bVector):
    n = aMatrix.shape[0]
    dMatrix = np.zeros((n, n))
    sMatrix = np.zeros((n, n))

    # Розщеплення A = S^T D S
    for i in range(n):
        sum = 0
        for j in range(i):
            sum += sMatrix[j][i] * sMatrix[j][i] * dMatrix[j][j]

        dMatrix[i][i] = np.sign(aMatrix[i][i] - sum)
        sMatrix[i][i] = np.sqrt(np.abs(aMatrix[i][i] - sum))

        for j in range(i + 1, n):
            sum = 0
            for k in range(i):
                sum += sMatrix[k][i] * dMatrix[k][k] * sMatrix[k][j]
            sMatrix[i][j] = (aMatrix[i][j] - sum) / (dMatrix[i][i] * sMatrix[i][i])

    # Визначник
    StD = sMatrix.T @ dMatrix
    StDS = StD @ sMatrix
    detA = np.linalg.det(StDS)

    # Прямий хід: StD * y = b
    y = np.empty(n)
    for i in range(n):
        sum = 0
        for j in range(i):
            sum += StD[i][j] * y[j]
        y[i] = (bVector[i] - sum) / StD[i][i]

    # Зворотний хід: S * x = y
    x = np.empty(n)
    for i in range(n - 1, -1, -1):
        sum = 0
        for j in range(i + 1, n):
            sum += sMatrix[i][j] * x[j]
        x[i] = (y[i] - sum) / sMatrix[i][i]

    return x, detA

# Вхідні дані
aMatrix = np.array([[1, 2, 0], 
                    [2, 2, 3], 
                    [0, 3, 2]], dtype=float)
bVector = np.array([8, 22, 17], dtype=float)

# Перевірка симетрії
if not np.allclose(aMatrix, aMatrix.T): 
    raise ValueError("Матриця не є симетричною. Метод квадратного кореня непридатний.")

# Розв'язок методом квадратного кореня
x, detA = squareRootMethod(aMatrix, bVector)

# Обчислюємо ∞-норму матриці та число обумовленості 
normA = np.linalg.norm(aMatrix, np.inf)
invA = np.linalg.inv(aMatrix)
norm_invA = np.linalg.norm(invA, np.inf)
condA = normA * norm_invA

print("-----------Square Root Method-----------")
print("Roots:", x.astype(np.float32))
print("det(A) =", detA)
print("∞-норма матриці A: ", normA)
print("∞-норма оберненої матриці A^-1: ", norm_invA)
print("Число обумовленості (∞-норма): ", condA)


# Перевірка нев'язки
residual = bVector - aMatrix @ x
print("Residual:", residual)
