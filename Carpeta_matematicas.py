# Carpeta_matematicas

from numpy import array, dot, hstack, ndarray, concatenate, full, sqrt, zeros, abs, matmul, isfinite
from numpy import vander, transpose, delete
from typing import Callable
from math import sqrt, prod
from numpy.linalg import norm, solve, cond, det, matrix_power
from itertools import count
from scipy.interpolate import lagrange
from scipy.integrate import quad

###############################################################
# funciones basicas de algebra lineal
###############################################################


def my_matmul(A: ndarray, B: ndarray) -> ndarray:                     # producto matricial


    if len(A.shape) == 2 and len(B.shape) == 2:
        ma, na = A.shape
        mb, nb = B.shape

        if na != mb:
            raise ValueError("Dimensiones no correctas")

        C = zeros((ma, nb))
        for m in range(ma):
            for n in range(nb):
                C[m, n] = sum(A[m, :] * B[:, n])

        return C

    elif len(A.shape) == 1 and len(B.shape) == 1:
        return my_dot(A, B)

    elif  len(A.shape) == 2 and len(B.shape) == 1:
        ma = A.shape[0]
        c = zeros(ma)
        for i in range(ma):
            c[i] = my_dot(A[i, :], B)
        return c 

    elif  len(A.shape) == 1 and len(B.shape) == 2:
            nb = B.shape[1]
            c = zeros(nb)
            for i in range(nb):
                c[i] = my_dot(A, B[:, i],)
            return c

def my_dot(a: ndarray, b:ndarray) -> float:                        # producto escalar
    if len(a) != len(b):
        raise ValueError("Dimensiones no correctas")
    return sum(a[i] * b[i] for i in range(len(a)))

def my_transpose(A: ndarray) -> ndarray:                               # trasponer matriz
    m, n = A.shape
    At = zeros((n, m))
    for i in range(m):
        At[:, i] = A[i, :]
    return At



def my_matpower(A: ndarray, n: int) -> ndarray:              # potencia de matrices
    if A.shape[0] != A.shape[1]:
        raise ValueError("La matriz no es cuadrada")
    
    if n == 0:
        I = zeros(A.shape)
        for i in range(A.shape[0]):
            I[i, i] = 1
        return I

    elif n == 1:
        return A

    elif n > 1:
        return my_matmul(A, my_matpower(A, n-1))

    elif n == -1:
        if det(A) == 0:
            raise ValueError("Matriz singular")
        return my_inverse(A)

    elif n < -1:
        if det(A) == 0:
            raise ValueError("Matriz singular")
        A_inv = my_inverse(A)
        return my_matmul(A_inv, my_matpower(A_inv, - n - 1))



def my_inverse(B: ndarray) -> ndarray:    # de los productores de gauss-jordan, matriz inversa

    if det(B) == 0:
        raise ValueError("Matriz singular")
    elif B.shape[0] != B.shape[1]:
        raise ValueError("Matriz no cuadrada")

    m = B.shape[0]                          # construir una identidad
    I = zeros(B.shape)
    for i in range(m):
        I[i, i] = 1

    A = zeros((m, 2*m))                     # concateno
    for j in range(m):
        A[:, j] = B[:, j]

    for j in range(m, 2*m):                            
        A[:, j] = I[:, j - m]

    if A[0, 0] == 0:                                            # cambiar 1er pivote si es 0
        for I in range(1, m):
            if A[I, 0] != 0:
                Apivote = A[I, :].copy()
                filapivote = I
            A[filapivote, :] = A[0, :]
            A[0, :] = Apivote
            break

    for i in range(0, m):                                                 # triangular superior
        for k in range(i+1, m):
            c = A[k, i] / A[i, i]
            A[k, :] = A[k, :] - c * A[i, :]
            print(A)

        if i < m-1 and A[i+1, i+1] == 0:                           # cambiar pivote si es 0 
            print("Pivote nulo, cambiando filas")
            for I in range(i+1, m):
                if A[I, i+1] != 0:
                    Apivote = A[I, :].copy()
                    filapivote = I
                    break
            A[filapivote, :] = A[i+1, :]
            A[i+1, :] = Apivote
            
        print(A)
            
    for i in range(m-1, -1, -1):                                           # diagonal
        for k in range(i-1, -1, -1):
            c = A[k, i] / A[i, i]
            A[k, :] = A[k, :] - c * A[i, :]
            print(A)


    for i in range(m):                                                      # identidad
        if A[i, i] != 1:
            A [i, :] = A[i, :] / A[i, i]

    A_inverse = zeros((m, m))

    for j in range(m):
        A_inverse[:, j] = A[:, j + m]


    return A_inverse


def my_trace(A) -> float:                   # traza
    m, n = A.shape
    if m != n:
        raise ValueError("Matriz no cuadrada")
    return sum(A[i, i] for i in range(m))


def my_det(A: ndarray) -> float:                               # determinante
    
    eps = 10**-15
    m, n = A.shape
    if m != n:
        raise ValueError("Matriz no cuadrada")
    
    if m == 1:
        return A[0, 0]


    if abs(A[0, 0]) < eps:                                            # cambiar 1er pivote si es 0
        for I in range(1, m):
            if abs(A[I, 0]) < eps:
                Apivote = A[I, :].copy()
                filapivote = I
            A[filapivote, :] = A[0, :]
            A[0, :] = Apivote
            break
        else:
            return 0
    
    for i in range(0, m):                                                 # triangular superior
        for k in range(i+1, m):
            c = A[k, i] / A[i, i]
            A[k, :] = A[k, :] - c * A[i, :]
            print(A)

        if i < m-1 and abs(A[i+1, i+1]) < eps:                           # cambiar pivote si es 0 
            print("Pivote nulo, cambiando filas")
            for I in range(i+1, m):
                if abs(A[I, i+1]) > eps:
                    Apivote = A[I, :].copy()
                    filapivote = I
                    break
            else:
                return 0
            A[filapivote, :] = A[i+1, :]
            A[i+1, :] = Apivote
            
        print(A)
            
    for i in range(m-1, -1, -1):                                           # diagonal
        for k in range(i-1, -1, -1):
            c = A[k, i] / A[i, i]
            A[k, :] = A[k, :] - c * A[i, :]
            print(A)

    return prod(A[i, i] for i in range(m))


##################################################
#  Sistemas de ecuaciones lineales
##################################################



#################################################################### factorizacion lu


def my_LU (A, b):
    print("Numero de condicion de la matriz = ", cond(A))    
    N = len (b)
    L, U = zeros ((N,N)), zeros ((N,N))
    b_prime = zeros (N)
    x = zeros (N)

    if not isfinite(A).all() or not isfinite(b).all():
     raise ValueError ("Los elementos de entrada contienen valores NaN o infinitos")

    for i in range (N):
        U [i,i] = 1

    for p in range (N):
        for i in range (p, N):
            suma = 0 
            for k in range (p):
                suma += L [i,k] * U [k, p]
            L [i,p] = A [i,p] - suma

        if abs(L[p,p]) < 1e-12:
            raise ValueError ("Pivote casi cero")

        for j in range (p+1, N):
            suma = 0 
            for k in range (p):
                suma += L [p,k] * U [k,j]
            U [p,j] = (A [p,j] - suma) / L [p,p] 

    for i in range (N):
        suma = 0
        for k in range (i):
            suma += L [i,k] * b_prime[k]

        b_prime [i] = ( b[i] - suma) / L [i,i]

    for i in range (N-1, -1, -1):
        suma = 0 
        for k in range (i+1, N):
            suma += x [k] * U [i,k]

        x [i] = b_prime [i] - suma 


    return x 


####################################################################
# ajuste de datos, vandermonde
####################################################################

def my_vander(x: ndarray, n: int) -> ndarray:   # en este caso, n denota el grado del polinomio
    return array( [ [x[i]**j for j in range(n+1) ] for i in range(len(x)) ] )


##################################################################### vandermonde (en este caso lo usamos para regresion lineal)

def ajuste(x: ndarray, y: ndarray, n: int) -> Callable[[float], float]:
    m = len(x)

    if m <= n:
        raise ValueError("Faltan datos para el grado dado")

    elif m == n + 1:
        print("El numero de condicion de la matriz de coeficientes es ", cond(my_vander(x, n)))              
        a = my_LU(my_vander(x, n), y)

    else:
        print("El numero de condicion de la matriz de coeficientes es ", cond(my_matmul(my_transpose(my_vander(x, n)), my_vander(x, n))))  
        a = my_LU( my_matmul(my_transpose(my_vander(x, n)), my_vander(x, n)), my_matmul(my_transpose(my_vander(x, n)), y) )

    print("Coeficientes del polinomio, en orden creciente = ", a)

    def func(x: float) -> float:
        return sum( a[i] * x**i for i in range(len(a)) )

    return func


x = array([0,1,2,3,4])
y = array([1,2,0,5,3])
f = ajuste(x, y, 1)
print(f(0))

###################################################################### lagrange (interpolacion)

def interpolacion_lineal (xn:ndarray, yn:ndarray, x:ndarray):
    xn = array(xn, dtype = float)
    yn = array (yn, dtype = float)
    x = array (x, dtype = float)

    y = zeros (x.shape)                                            # Array de ceros donde se guardaran las alturas de los puntos (tiempo) que hemos evaluado 
    for i in range (len(xn) - 1):                                  # Un tramo para cada par de datos consecutivos
        tramo = (x >= xn [i]) & (x <= xn[i +1])                    # Puntos que caen dentro de ese tramo
        pendiente = (yn [i+1] - yn [i]) / (xn [i+1] - xn [i])      # Cálculo de la pendiente de la recta que une los dos datos de cada tramo
        y [tramo] = yn [i] + pendiente * (x [tramo] - xn [i])      # Aplicacion de la recta punto - pendiente, para calcular la altura de los puntos (tiempo)

    return y 




####################################################################
# intergales: riemann, trapecio, simpson
####################################################################

def my_integral(x:ndarray, f:ndarray, q:int) -> float:

    if q == 0:
        print("Suma de Riemann")
        n = len(x)
        deltax = x[1] - x[0]
        return (deltax) * ( sum( f[i] for i in range(0, n-1) ) )



    elif q == 1:
        print("Metodo de trapecios")
        n = len(x)
        deltax = x[1] - x[0]
        return (deltax) * (1/2) * ( f[0] + f[n-1] + 2 * sum( f[i] for i in range(1, n-1) ) )
 


    elif q == 2:
        print("Metodo de Simpson")

        if len(x) % 2 != 0:
            n = len(x)
            deltax = x[1] - x[0]
            return (deltax) * (1/3) * ( f[0] + f[n-1] + (4 * sum(f[i] for i in range(1, n-1) if (i % 2) != 0)) + (2 * sum(f[i] for i in range(1, n-1) if i % 2 == 0)))
        else:
            raise ValueError("Numero de nodos no valido para aplicar Simpson")



    else:
        raise ValueError("Grado de interpolacion no valido")



###############################################################
# derivadas con polinomio de lagrange
###############################################################



def my_derivative_cuadratic (xn:ndarray, yn:ndarray):
    xn = array (xn, dtype = float)
    yn = array (yn, dtype = float)
    
    d1 = zeros (yn.shape)
    d2 = zeros (len (xn))
    delta_x = xn [1] - xn [0]

    if len (xn) < 3:
        raise ValueError ("Se necesitan al menos tres puntos")

    d1 [0] = (-3 * yn[0] + 4 * yn[1] - yn [2]) / (2 * delta_x)
    d1[1: -1] = (yn [2:] - yn[:-2]) / (2 * delta_x)
    d1 [-1] = (yn [-3] -4 * yn [-2] +3 * yn [-1]) / (2 * delta_x)

    d2 [1:-1] = (yn [: -2] -2 * yn [1: -1] + yn [2:]) / (delta_x)**2

    return d1, d2

#####################################################################
# ceros de funcion
#####################################################################



############################################################## newton

def my_newton(f: Callable[[float], float], fprime: Callable[[float], float], x0: float, y: float ) -> float:
    x1 = x0
    n_iter = 0
    while n_iter < 100:

        n_iter += 1
        print(n_iter)

        x2 = x1 - (f(x1) - y) / fprime(x1)

        if abs(x2 - x1) <= 1e-15:
            return x2
        
        x1 = x2
    return x2



