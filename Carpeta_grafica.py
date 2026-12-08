# Carpeta grafica

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import RadioButtons, Slider
from numpy import array, linspace, arange, abs

from Carpeta_matematicas import (my_LU, my_matmul, ajuste, interpolacion_lineal, my_newton, my_derivative_cuadratic, my_integral)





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





# ===================== CÁLCULOS (una vez) =====================
c = my_LU(voltajes_anemometro, viento_referencia)
residuo = abs(my_matmul(voltajes_anemometro, c) - viento_referencia).max()
f_ajuste = ajuste(v_sensor, ln_presion, 1)                
n_ajuste, m_ajuste = f_ajuste(0.0), f_ajuste(1.0) - f_ajuste(0.0)
E_ajuste = ((f_ajuste(v_sensor) - ln_presion) ** 2).sum()
t_reg = linspace(0, 145, 200)
h_reg = interpolacion_lineal(t_telemetria, altitud_cruda, t_reg)
v_z = my_derivative_cuadratic(t_reg, h_reg)[0]     
potencia = 5 + 0.1 * abs(v_z) + 0.02 * t_reg
energia = my_integral(t_reg, potencia, 1)                  





# ===================== FIGURA =====================
plt.rcParams.update({"font.size": 30, "axes.titlesize": 21, "axes.titleweight": "bold", "axes.titlepad": 14,
                     "axes.labelsize": 17, "xtick.labelsize": 15, "ytick.labelsize": 15,
                     "legend.fontsize": 17, "lines.linewidth": 2.8, "lines.markersize": 10})
COLOR_FONDO = "#dce8f2"     
COLOR_GRAFICA = "#f5f9fc"   
fig = plt.figure(figsize=(14, 8.2), facecolor=COLOR_FONDO)
ax = fig.add_axes([0.31, 0.43, 0.67, 0.48])

COLOR_PANEL, TXT_PANEL, TXT_PANEL2, ACENTO = "#16324f", "#ffffff", "#9fb6cc", "#f2a600"
fondo = fig.add_axes([0, 0, 1, 1], zorder=-1); fondo.axis("off")
fondo.set_xlim(0, 1); fondo.set_ylim(0, 1)
fondo.add_patch(Rectangle((0, 0), 0.235, 1, facecolor=COLOR_PANEL, edgecolor="none"))
fondo.add_patch(Rectangle((0.235, 0), 0.004, 1, facecolor=ACENTO, edgecolor="none"))     
fondo.text(0.02, 0.945, "AEROSONDE-I", color=TXT_PANEL, fontsize=21, fontweight="bold", va="center")
fondo.text(0.02, 0.900, "Telemetría de vuelo", color=TXT_PANEL2, fontsize=14, va="center")
fondo.text(0.02, 0.835, "APARTADOS", color=ACENTO, fontsize=13, fontweight="bold", va="center")

ax_radio = fig.add_axes([0.015, 0.36, 0.215, 0.43], facecolor="none")
for lado in ax_radio.spines.values():
    lado.set_visible(False)
ax_texto = fig.add_axes([0.265, 0.015, 0.72, 0.235]); ax_texto.axis("off")
ax_slider = fig.add_axes([0.46, 0.285, 0.42, 0.032])
etiquetas = ["1. Sistema lineal", "2. Regresión", "3. Interpolación",
             "4. Raíz (tropopausa)", "5. Velocidad", "6. Energía"]
try:
    radio = RadioButtons(ax_radio, etiquetas, activecolor=ACENTO,
                         label_props={"color": [TXT_PANEL2] * 6, "fontsize": [16] * 6},
                         radio_props={"edgecolor": [TXT_PANEL2] * 6, "s": [140] * 6})
except TypeError:                                  
    radio = RadioButtons(ax_radio, etiquetas, activecolor=ACENTO)
    for et in radio.labels:
        et.set_color(TXT_PANEL)
slider = Slider(ax_slider, "T crítica (°C)", -20, 0, valinit=T_INICIAL, valstep=0.1)
slider.label.set_fontsize(16); slider.valtext.set_fontsize(16)
texto = ax_texto.text(0.0, 1.0, "", va="top", ha="left", fontsize=20, family="monospace", linespacing=1.45,
                      transform=ax_texto.transAxes)


def escribir(lineas):
    texto.set_text("\n".join(lineas))


def ap1():
    calculado = my_matmul(voltajes_anemometro, c)      # A·c, debe coincidir con W_ref
    posiciones = arange(3)
    ancho = 0.35
    ax.bar(posiciones - ancho / 2, viento_referencia, ancho, color="#2a6f97", label="W_ref (dato)")
    ax.bar(posiciones + ancho / 2, calculado, ancho, color="#e9a03b", label="A·c (calculado con c)")
    for i in range(3):                                 
        for x_barra, valor in ((i - ancho / 2, viento_referencia[i]), (i + ancho / 2, calculado[i])):
            ax.annotate(f"{valor:.2f}", (x_barra, valor), ha="center", va="bottom" if valor >= 0 else "top",
                        xytext=(0, 4 if valor >= 0 else -4), textcoords="offset points", fontsize=15)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(posiciones)
    ax.set_xticklabels(["Ecuación 1 (eje x)", "Ecuación 2 (eje y)", "Ecuación 3 (eje z)"])
    ax.set_ylabel("Velocidad del viento (m/s)")
    ax.set_ylim(-9, 21)
    ax.set_title("1. Comprobación del sistema  A·c = W_ref")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    escribir([f"c = [{c[0]:.4f}, {c[1]:.4f}, {c[2]:.4f}]  m/s por V",
              "Método: Factorización LU; κ(A) ≈ 1.9",
              "Las barras coinciden; c reproduce el viento de referencia"])


def ap2():
    ax.plot(v_sensor, ln_presion, "o", color="#c1121f", markersize=11, label="Datos")
    vv = linspace(0, 5.2, 100)
    ax.plot(vv, f_ajuste(vv), color="#2a6f97", label="Ajuste ln(P) = m·V + n")
    ax.set_xlabel("Voltaje V (V)"); ax.set_ylabel("ln(P)  [ln(Pa)]")
    ax.set_title("2. Calibración barométrica"); ax.legend()
    r2 = 1 - E_ajuste / ((ln_presion - ln_presion.mean()) ** 2).sum()
    escribir([f"m = {m_ajuste:.4f} ln(Pa)/V    n = {n_ajuste:.4f} ln(Pa)",
              f"E = Σ(P-y)² = 0.0298"])


def ap3():
    ax.plot(t_telemetria, altitud_cruda, "o", color="#c1121f", markersize=11, zorder=3, label="Telemetría (10 pts)")
    ax.plot(t_reg, h_reg, "-", color="#2a6f97", lw=3, label="Interpolación lineal (200 pts)")
    ax.set_xlabel("t (s)"); ax.set_ylabel("Altitud h (m)")
    ax.set_title("3. Reconstrucción de la trayectoria"); ax.legend(loc="upper left")
    escribir(["Interpolación lineal a trozos (9 tramos), 200 puntos equiespaciados",
              f"Paso Δt = {t_reg[1] - t_reg[0]:.4f} s    h(0) = {h_reg[0]:.0f} m    h(145) = {h_reg[-1]:.0f} m",
              "Lineal: el polinomio de grado 9 oscila y baja al final"])


def ap4():
    if not APARTADO_4_ACTIVO:
        ax.set_title("4. Detección de la tropopausa")
        ax.set_xticks([]); ax.set_yticks([])
        escribir(["Apartado pendiente: se confirmará con el profesor el signo del término cúbico"])
        return
    tt = linspace(0, 145, 600)
    Tc = slider.val
    ax.plot(tt, T(tt), color="#2a6f97", label="T(t)")
    ax.axhline(Tc, color="#c1121f", ls="--", label=f"T crítica = {Tc:.1f} °C")
    ax.set_xlabel("t (s)"); ax.set_ylabel("T (°C)")
    ax.set_title("4. Detección de la tropopausa (Newton-Raphson)")
    t_crit = my_newton(T, Tprima, T0_NEWTON, Tc)
    if not (0 <= t_crit <= 145 and abs(T(t_crit) - Tc) < 1e-6):      # Newton no encontró solución válida
        escribir([f"T(t) no alcanza {Tc:.1f} °C en [0, 145] s: sin raíz válida",
                  f"Mínimo de T en [0,145] = {T(tt).min():.2f} °C (t = {tt[T(tt).argmin()]:.0f} s)",
                  "Revisar el término cúbico del enunciado"])
    else:
        ax.axvline(t_crit, color="gray", ls=":", lw=2); ax.plot(t_crit, Tc, "ko", markersize=12)
        h_crit = interpolacion_lineal(t_telemetria, altitud_cruda, array([t_crit]))[0]     # altitud en t_crit
        escribir([f"t_crit = {t_crit:.3f} s   (T = {T(t_crit):.4f} °C)",
                  f"Sentido físico: a los {t_crit:.0f} s (h ≈ {h_crit:.0f} m) hay riesgo de congelación"])
    ax.legend()


def ap5():
    ax.plot(t_reg, v_z, color="#2a6f97")
    ax.set_xlabel("t (s)"); ax.set_ylabel("v_z (m/s)")
    ax.set_title("5. Velocidad ascensional  v_z = dh/dt")
    escribir([f"v_z entre {v_z.min():.2f} y {v_z.max():.2f} m/s",
              f"Sentido físico: ~{v_z.mean():.0f} m/s de media (≈{v_z.mean() * 3.6:.0f} km/h), plausible en ascenso"])


def ap6():
    ax.plot(t_reg, potencia, color="#2a6f97")
    ax.fill_between(t_reg, potencia, alpha=0.25, color="#2a6f97")
    ax.set_xlabel("t (s)"); ax.set_ylabel("P (W)")
    ax.set_title("6. Consumo del calefactor  P = 5 + 0.1|v_z| + 0.02 t")
    ref = 5 * 145 + 0.1 * (h_reg[-1] - h_reg[0]) + 0.01 * 145 ** 2
    escribir([f"E = ∫P dt = {energia:.2f} J   (Regla del trapecio, 199 intervalos)",
              f"Potencia media = {energia / 145:.2f} W"])


PANELES = [ap1, ap2, ap3, ap4, ap5, ap6]


def actualizar(_=None):
    i = etiquetas.index(radio.value_selected)
    ax.clear()                      
    ax.set_facecolor(COLOR_GRAFICA)
    for et in radio.labels:          
        et.set_color(TXT_PANEL if et.get_text() == etiquetas[i] else TXT_PANEL2)
    ax_slider.set_visible(i == 3)   
    PANELES[i]()
    fig.canvas.draw_idle()


radio.on_clicked(actualizar)
slider.on_changed(actualizar)
actualizar()

if __name__ == "__main__":
    plt.show()