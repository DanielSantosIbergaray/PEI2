# Carpeta fisica
from numpy import array, linspace
from Carpeta_matematicas import my_linspace, my_LU, my_derivative_cuadratic, my_det, my_dot, my_integral, my_inverse, my_matmul, my_newton, my_matpower, my_trace, my_transpose, my_vander, ajuste, interpolacion_lineal



# ===================== DATOS DEL ENUNCIADO =====================
voltajes_anemometro = array([[1.2, 0.3, 0.1], [0.2, 1.5, 0.4], [0.1, 0.2, 1.1]])

viento_referencia = array([15.5, -5.2, 3.1])

v_sensor = array([0.5, 1.2, 2.0, 2.8, 3.5, 4.1, 5.0])

ln_presion = array([11.5, 10.8, 9.9, 9.1, 8.2, 7.5, 6.4])

t_telemetria = array([0, 12, 25, 43, 58, 71, 89, 105, 120, 145])

altitud_cruda = array([500, 650, 820, 1050, 1280, 1500, 1790, 2100, 2350, 2800])

COEF_T3 = -2e-5         # el profesor confirmó el signo: -2e-5 · t³  (t_crit ≈ 86.9 s)

T = lambda t: 15 - 0.05 * t - 0.001 * t ** 2 + COEF_T3 * t ** 3

APARTADO_4_ACTIVO = True

Tprima = lambda t: -0.05 - 0.002 * t + 3 * COEF_T3 * t ** 2     # T'(t), la necesita Newton

T_INICIAL, T0_NEWTON = -10.0, 72.5     # T0_NEWTON: mitad del vuelo como semilla





# ===================== CÁLCULOS  =====================
c = my_LU(voltajes_anemometro, viento_referencia)

f_ajuste = ajuste(v_sensor, ln_presion, 1)            

n_ajuste, m_ajuste = f_ajuste(0.0), f_ajuste(1.0) - f_ajuste(0.0)

E_ajuste = ((f_ajuste(v_sensor) - ln_presion) ** 2).sum()

t_reg = my_linspace(0, 145, 200)

h_reg = interpolacion_lineal(t_telemetria, altitud_cruda, t_reg)

v_z = my_derivative_cuadratic(t_reg, h_reg)[0]     

potencia = 5 + 0.1 * abs(v_z) + 0.02 * t_reg

energia = my_integral(t_reg, potencia, 1)  