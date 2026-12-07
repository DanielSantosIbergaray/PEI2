# Carpeta fisica
from numpy import array
from Carpeta_matematicas import my_LU, my_derivative_cuadratic, my_det, my_dot, my_integral, my_inverse, my_matmul, my_newton, my_matpower, my_trace, my_transpose, my_vander, ajuste, interpolacion_lineal

#######################################################
# Datos de la sonda
#######################################################

# 1. Matriz de calibracion del anemometro 3D (Voltajes)
# y vector de velocidades de viento de referencia (m/s)
voltajes_anemometro = array([[1.2, 0.3, 0.1], [0.2, 1.5, 0.4], [0.1, 0.2,
1.1]])
viento_referencia = array([15.5,-5.2, 3.1])
# 2. Datos de calibracion del altimetro barometrico: Voltaje (V) vs Presion log (ln(Pa))
v_sensor = array([0.5, 1.2, 2.0, 2.8, 3.5, 4.1, 5.0])
ln_presion = array([11.5, 10.8, 9.9, 9.1, 8.2, 7.5, 6.4])
# 3. Telemetria irregular: Tiempos de recepcion (s) y Altitud registrada (m)
t_telemetria = array([0, 12, 25, 43, 58, 71, 89, 105, 120, 145])
altitud_cruda = array([500, 650, 820, 1050, 1280, 1500, 1790, 2100, 2350,
2800])
# 4. Perfil de temperatura atmosferica en funcion del tiempo T(t) en grados Celsius
# Modelo polinomico ajustado: T(t) = 15- 0.05*t- 0.001*t^2 + 2e-5*t^3
# 6. Datos de consumo de potencia del calefactor de a bordo (W) en el tiempo
# (Se calculara a partir de los tiempos interpolados en el apartado 3)

#######################################################
# Apartado 1: Calibracion del anemometro
#######################################################

coeficientes_calibracion = my_LU(voltajes_anemometro, viento_referencia)
print("Los coeficientes de calibracion son: ", coeficientes_calibracion)




#######################################################
# Apartado 2: Calibracion barometrica
#######################################################

voltaje_ln_presion = ajuste(v_sensor, ln_presion, 1)
print("La ordenada en el origen de la recta vale: ", voltaje_ln_presion(0))




#######################################################
# Apartado 3: Reconstruccion de la trayectoria
#######################################################

# Vector de 200 instantes entre 0 y 145 segundos
t_reg = array([0.725 * i for i in range(0, 200)])

h_reg = interpolacion_lineal(t_telemetria, altitud_cruda, t_reg)
print("Las altitudes correspondientes son: ", h_reg)




#######################################################
# Apartado 4: Deteccion de la tropopausa
#######################################################

def T(t: float) -> float:
    return 15 - 0.05*t -0.001 * (t**2) - 2 * (10**-5) * (t**3)

def T_prima(t: float) -> float:
    return -0.05 - 0.002 * t - 6  * (10**-5) * (t**2)

t_crit = my_newton(T, T_prima, 5, -10)
print("La temperatura critica es: ", t_crit)




#######################################################
# Apartado 5: Perfil de velocidad ascensorial
#######################################################

v_z = my_derivative_cuadratic(t_reg, h_reg)[0]
print("Los valores de la velocidad ascensorial son: ", v_z)




#######################################################
# Apartado 6: Consumo energetico
#######################################################

potencia = 5 + 0.1 * v_z + 0.02 * t_reg
energia = my_integral(t_reg, potencia, 1)
print("La energia utilizada es: ", energia)