# Carpeta verificacion
from Carpeta_matematicas import my_LU, my_derivative_cuadratic, my_det, my_dot, my_integral, my_inverse, my_matmul, my_newton, my_matpower, my_trace, my_transpose, my_vander, ajuste, interpolacion_lineal
from numpy import array, polyfit, gradient, trapezoid
from numpy.linalg import solve
from scipy.optimize import fsolve
from scipy.interpolate import interp1d

#############################################
# Verificacion de LU con solve de numpy

print("\n \n Verificacion my_LU \n \n")

voltajes_anemometro = array([[1.2, 0.3, 0.1], [0.2, 1.5, 0.4], [0.1, 0.2,
1.1]])
viento_referencia = array([15.5,-5.2, 3.1])

print(my_LU(voltajes_anemometro, viento_referencia))
print(solve(voltajes_anemometro, viento_referencia))

b1 = my_LU(voltajes_anemometro, viento_referencia)
b2 = solve(voltajes_anemometro, viento_referencia)

print("La diferencia es = ", b1 - b2)




##########################################
# Verificacion de la regresion lineal

print("\n \n Verificacion ajuste \n \n")

v_sensor = array([0.5, 1.2, 2.0, 2.8, 3.5, 4.1, 5.0])
ln_presion = array([11.5, 10.8, 9.9, 9.1, 8.2, 7.5, 6.4])

coeficientes = polyfit(v_sensor, ln_presion, 1)
s = ajuste(v_sensor, ln_presion, 1)

def r(x: float) -> float:
    return coeficientes[0] * x + coeficientes[1]

print(r(0))
print(s(0))

print("La diferencia es = ", r(0) - s(0))




#########################################################
# Verificacion ecuacion no lineal

print("\n \n Verificacion my_newton \n \n")

def T(t: float) -> float:
    return 15- 0.05*t- 0.001*(t**2) - 2e-5*(t**3)

def Tprima(t: float) -> float:
    return -0.05 - 0.002*t - 6e-5*(t**2)

def F(t: float) -> float:
    return T(t) + 10

print(my_newton(T, Tprima, -50, -10))
print(fsolve(F, -50))

s1 = my_newton(T, Tprima, -50, -10)
s2 = fsolve(F, -50)
print("La diferencia es = ", s1 - s2)




#######################################################
# Verificacion interpolacion

print("\n \n Verificacion interpolacion_lineal \n \n")

t_telemetria = array([0, 12, 25, 43, 58, 71, 89, 105, 120, 145])
altitud_cruda = array([500, 650, 820, 1050, 1280, 1500, 1790, 2100, 2350, 2800])

t_deseados = array([0.725*x for x in range(0, 200)])
altitudes = interpolacion_lineal(t_telemetria, altitud_cruda, t_deseados)
print(altitudes)

f = interp1d(t_telemetria, altitud_cruda, kind="linear")
altitudesverificadas = f(t_deseados)
print(f(t_deseados))

print("La diferencia es = ", f(t_deseados) - altitudes)




#######################################################
# Verificacion derivadas

print("\n \n Verificacion my_derivativ_cuadratic \n \n")

print(my_derivative_cuadratic(t_deseados, altitudes)[0])
print(gradient(altitudes, t_deseados))

print("La diferencia es = ", my_derivative_cuadratic(t_deseados, altitudes)[0] - gradient(altitudes, t_deseados) )
velocidad = my_derivative_cuadratic(t_deseados, altitudes)[0]




#######################################################
# Verificacion integrales

print("\n \n Verificacion my_integral \n \n")

Potencia = 5 + 0.1*velocidad + 0.02*t_deseados

print(my_integral(t_deseados, Potencia, 1))
print(trapezoid(Potencia, t_deseados))

e1 = my_integral(t_deseados, Potencia, 1)
e2 = trapezoid(Potencia, t_deseados)
print("La diferencia es = ", e1 - e2)