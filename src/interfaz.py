"""Interfaz de la demo: contador de repeticiones (o tiempo de plancha), mensajes de corrección y panel.

No es aprendizaje automático: la MLP dice bien / mal hecho y qué error; aquí solo se cuentan las
repeticiones con el ángulo del codo (lagartija) o de la rodilla (sentadilla) y se decide si cada repetición
fue buena con lo que dijo la MLP mientras duró.
"""
from collections import Counter

import cv2
import numpy as np

NOMBRES = {"lagartija": "Lagartija", "sentadilla": "Sentadilla", "plancha": "Plancha"}

# qué decirle a la persona según el error que detectó la MLP
CORRECCION = {
    ("lagartija", "cadera_caida"): "Sube la cadera: cuerpo recto",
    ("lagartija", "cadera_alta"): "Baja la cadera: cuerpo recto",
    ("lagartija", "no_baja"): "Baja mas el pecho",
    ("sentadilla", "poca_profundidad"): "Baja mas: muslos paralelos al piso",
    ("sentadilla", "espalda_curva"): "Endereza la espalda, pecho arriba",
    ("sentadilla", "rodillas_adelante"): "No adelantes tanto las rodillas",
    ("plancha", "cadera_caida"): "Sube la cadera: cuerpo recto",
    ("plancha", "cadera_alta"): "Baja la cadera: cuerpo recto",
}

# (ángulo, abajo si es menor que, arriba otra vez si es mayor que). Con histéresis para que no cuente doble.
# Los umbrales son flojos a propósito: una lagartija que "no baja" también debe contar como repetición (mal hecha).
UMBRALES = {"lagartija": ("angulo_codo", 145.0, 160.0), "sentadilla": ("angulo_rodilla", 150.0, 165.0)}

VERDE, ROJO, BLANCO, GRIS, NARANJA = (60, 200, 60), (60, 60, 235), (255, 255, 255), (170, 170, 170), (0, 165, 255)


def texto_error(exercise, err):
    if not err or err == "correcta":
        return ""
    return CORRECCION.get((exercise, err), err.replace("_", " "))


class Repeticiones:
    """Cuenta repeticiones (lagartija, sentadilla) o tiempo (plancha) y si fueron bien hechas."""

    def __init__(self, exercise):
        self.exercise = exercise
        self.reset()

    def reset(self):
        self.total = self.buenas = 0
        self.abajo = False
        self.angulos = []
        self.p_rep, self.err_rep = [], []
        self.ultima = None             # (bien: bool, error: str)
        self.t_total = self.t_bien = 0.0
        self.t_prev = None

    @property
    def por_tiempo(self):
        return self.exercise not in UMBRALES

    def update(self, t, feats, p_bien, err):
        """t: segundos; feats: dict de frame_features; p_bien: prob. de bien hecho (o None si aún no hay)."""
        dt = 0.0 if self.t_prev is None else min(max(t - self.t_prev, 0.0), 0.5)
        self.t_prev = t
        if self.por_tiempo:
            if p_bien is not None:
                self.t_total += dt
                if p_bien >= 0.5:
                    self.t_bien += dt
            return
        nombre, bajo, alto = UMBRALES[self.exercise]
        if nombre not in feats:
            return
        self.angulos = (self.angulos + [float(feats[nombre])])[-3:]
        ang = float(np.median(self.angulos))           # mediana de 3: quita brincos de MediaPipe
        if p_bien is not None:
            self.p_rep.append(p_bien)
            if err:
                self.err_rep.append(err)
        if not self.abajo and ang < bajo:
            self.abajo = True
        elif self.abajo and ang > alto:                # terminó una repetición
            self.abajo = False
            self.total += 1
            bien = bool(self.p_rep) and float(np.mean(self.p_rep)) >= 0.5
            self.buenas += bien
            error = "" if bien or not self.err_rep else Counter(self.err_rep).most_common(1)[0][0]
            self.ultima = (bien, error)
            self.p_rep, self.err_rep = [], []

    def lineas(self):
        if self.por_tiempo:
            f = lambda s: f"{int(s) // 60:02d}:{int(s) % 60:02d}"
            return [(f"Tiempo bien: {f(self.t_bien)}  /  total: {f(self.t_total)}", BLANCO)]
        out = [(f"Repeticiones: {self.buenas} bien  /  {self.total} total", BLANCO)]
        if self.ultima:
            bien, error = self.ultima
            out.append(("Ultima: BIEN" if bien else f"Ultima: MAL ({texto_error(self.exercise, error) or 'revisa la forma'})",
                        VERDE if bien else ROJO))
        return out


def panel(frame, lineas, ancho=None):
    """Dibuja un recuadro semitransparente arriba a la izquierda con [(texto, color, escala)]."""
    if not lineas:
        return frame
    h, w = frame.shape[:2]
    alto_linea = [int(32 * esc) + 8 for _, _, esc in lineas]
    ancho = ancho or min(w - 10, max(int(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, esc, 2)[0][0]) + 24
                                     for t, _, esc in lineas))
    alto = sum(alto_linea) + 12
    sub = frame[5:5 + alto, 5:5 + ancho]
    frame[5:5 + alto, 5:5 + ancho] = (sub * 0.35).astype(np.uint8)
    y = 5
    for (t, color, esc), dy in zip(lineas, alto_linea):
        y += dy
        cv2.putText(frame, t, (16, y), cv2.FONT_HERSHEY_SIMPLEX, esc, color, 2, cv2.LINE_AA)
    return frame


def barra(frame, p, x, y, ancho=220, alto=14):
    """Barra de probabilidad de bien hecho (verde) contra mal hecho (rojo)."""
    cv2.rectangle(frame, (x, y), (x + ancho, y + alto), ROJO, -1)
    cv2.rectangle(frame, (x, y), (x + int(ancho * p), y + alto), VERDE, -1)
    cv2.rectangle(frame, (x, y), (x + ancho, y + alto), BLANCO, 1)


def ayuda(frame, texto):
    h = frame.shape[0]
    cv2.putText(frame, texto, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRIS, 1, cv2.LINE_AA)
