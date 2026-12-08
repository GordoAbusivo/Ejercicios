"""Capa de Keras que pone el esqueleto en una posición y tamaño estándar antes de la MLP.

Va DENTRO del modelo (train_mlp.py), así la demo le pasa los vectores tal cual salen de
MediaPipe y el procesamiento es idéntico al entrenar y al predecir.

Cada cuadro trae (ver features.frame_vector):
  [ángulos del ejercicio (n_feats)] + [x, y, z de 12 articulaciones (36)] + [visibilidad de las 12 (12)]

La capa hace, en cada cuadro:
  1. Centra las coordenadas en la cadera.
  2. **Orientación fija**: gira el esqueleto alrededor del eje vertical para que la línea de las
     caderas (izquierda → derecha) apunte siempre hacia +x. Así las coordenadas no dependen de
     desde dónde mire la cámara (de frente, de lado o en diagonal).
  3. **Tamaño fijo**: divide entre el largo del torso (centro de hombros → centro de caderas), para
     que la red se fije en la postura y no en la estatura ni en la distancia a la cámara.
Los ángulos y la visibilidad pasan sin cambios.
"""
import numpy as np
import keras
from keras import ops

N_JOINTS = 12
# posiciones dentro de features.JOINTS = [11,12,13,14,15,16,23,24,25,26,27,28]
_HOMBROS, _CADERAS = (0, 1), (6, 7)
# pares izquierda/derecha (para el espejo)
PARES = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]


def layout(n_values, n_feats):
    """¿El vector trae visibilidad? (vectores viejos: n_feats + 36; nuevos: n_feats + 36 + 12)."""
    if n_values == n_feats + 3 * N_JOINTS + N_JOINTS:
        return True
    if n_values == n_feats + 3 * N_JOINTS:
        return False
    raise ValueError(f"Vector de {n_values} valores no esperado para {n_feats} ángulos")


@keras.saving.register_keras_serializable(package="ejercicios")
class NormalizaCuerpo(keras.layers.Layer):
    """(lote, T, D) → misma forma, con las coordenadas centradas, orientadas y escaladas."""

    def __init__(self, n_feats, orientar=True, **kwargs):
        super().__init__(**kwargs)
        self.n_feats = int(n_feats)
        self.orientar = bool(orientar)

    def call(self, x):
        nf, nc = self.n_feats, 3 * N_JOINTS
        feats, coords, resto = x[..., :nf], x[..., nf:nf + nc], x[..., nf + nc:]
        shape = ops.shape(coords)
        c = ops.reshape(coords, (shape[0], shape[1], N_JOINTS, 3))
        caderas = (c[:, :, _CADERAS[0]] + c[:, :, _CADERAS[1]]) / 2.0
        c = c - caderas[:, :, None, :]
        if self.orientar:
            h = c[:, :, _CADERAS[1]] - c[:, :, _CADERAS[0]]          # cadera izq → der
            a = ops.arctan2(h[..., 2], h[..., 0])[:, :, None]          # ángulo en el plano horizontal (x, z)
            cos, sin = ops.cos(a), ops.sin(a)
            cx, cy, cz = c[..., 0], c[..., 1], c[..., 2]
            c = ops.stack([cos * cx + sin * cz, cy, -sin * cx + cos * cz], axis=-1)
        hombros = (c[:, :, _HOMBROS[0]] + c[:, :, _HOMBROS[1]]) / 2.0
        torso = ops.sqrt(ops.sum(hombros ** 2, axis=-1, keepdims=True)) + 1e-6   # caderas ya en el origen
        c = c / torso[:, :, None, :]
        return ops.concatenate([feats, ops.reshape(c, (shape[0], shape[1], nc)), resto], axis=-1)

    def get_config(self):
        return {**super().get_config(), "n_feats": self.n_feats, "orientar": self.orientar}


def espejo(X, n_feats, negar_x=True):
    """Aumento de datos: voltea izquierda↔derecha (cambia de lado las articulaciones y su
    visibilidad y, en 3D, niega x). Los ángulos ya promedian ambos lados, así que no cambian.

    En 2D los puntos ya vienen volteados para mirar a +x (puntos_lado): ahí solo se intercambian
    izquierda y derecha (negar_x=False), que es como se ve alguien grabado desde el otro lado."""
    X = X.copy()
    nc = 3 * N_JOINTS
    con_vis = layout(X.shape[-1], n_feats)
    c = X[..., n_feats:n_feats + nc].reshape(*X.shape[:-1], N_JOINTS, 3)
    c2 = c.copy()
    for a, b in PARES:
        c2[..., a, :], c2[..., b, :] = c[..., b, :], c[..., a, :]
    if negar_x:
        c2[..., 0] *= -1
    X[..., n_feats:n_feats + nc] = c2.reshape(*X.shape[:-1], nc)
    if con_vis:
        v = X[..., n_feats + nc:].copy()
        for a, b in PARES:
            X[..., n_feats + nc + a], X[..., n_feats + nc + b] = v[..., b], v[..., a]
    return X


def ruido(X, n_feats, sigma, rng):
    """Aumento de datos: pequeño ruido en las coordenadas (simula el temblor de MediaPipe)."""
    X = X.copy()
    nc = 3 * N_JOINTS
    X[..., n_feats:n_feats + nc] += rng.normal(0, sigma, X[..., n_feats:n_feats + nc].shape).astype(X.dtype)
    return X
