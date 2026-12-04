"""Capa de Keras que normaliza los vectores de MediaPipe por el tamaño del cuerpo.

Va DENTRO del modelo (train_mlp.py), así la demo le pasa los vectores tal cual salen de
MediaPipe y la normalización es idéntica al entrenar y al predecir.

Cada cuadro trae [features del ejercicio (n_feats valores)] + [x, y, z de 12 articulaciones]
(ver features.CNN_JOINTS). Las coordenadas se centran en la cadera y se dividen entre el largo
del torso (centro de hombros → centro de caderas), para que una persona alta y una baja se vean
igual y la red se fije en la postura y no en la complexión.
"""
import numpy as np
import keras
from keras import ops

# posiciones dentro de CNN_JOINTS = [11,12,13,14,15,16,23,24,25,26,27,28]
_HOMBROS, _CADERAS = (0, 1), (6, 7)
# pares izquierda/derecha para el espejo (aumento de datos)
PARES = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]


@keras.saving.register_keras_serializable(package="ejercicios")
class NormalizaCuerpo(keras.layers.Layer):
    """(lote, T, n_feats + 36) → misma forma, coordenadas centradas y escaladas por el torso."""

    def __init__(self, n_feats, **kwargs):
        super().__init__(**kwargs)
        self.n_feats = int(n_feats)

    def call(self, x):
        feats = x[..., :self.n_feats]
        coords = x[..., self.n_feats:]
        shape = ops.shape(coords)
        c = ops.reshape(coords, (shape[0], shape[1], 12, 3))
        hombros = (c[:, :, _HOMBROS[0]] + c[:, :, _HOMBROS[1]]) / 2.0
        caderas = (c[:, :, _CADERAS[0]] + c[:, :, _CADERAS[1]]) / 2.0
        torso = ops.sqrt(ops.sum((hombros - caderas) ** 2, axis=-1, keepdims=True)) + 1e-6
        c = (c - caderas[:, :, None, :]) / torso[:, :, None, :]
        return ops.concatenate([feats, ops.reshape(c, (shape[0], shape[1], 36))], axis=-1)

    def get_config(self):
        return {**super().get_config(), "n_feats": self.n_feats}


def espejo(X, n_feats):
    """Aumento de datos: voltea izquierda↔derecha (cambia de lado las articulaciones y niega x).
    Los features ya promedian ambos lados, así que no cambian."""
    X = X.copy()
    c = X[..., n_feats:].reshape(*X.shape[:-1], 12, 3)
    c2 = c.copy()
    for a, b in PARES:
        c2[..., a, :], c2[..., b, :] = c[..., b, :], c[..., a, :]
    c2[..., 0] *= -1
    X[..., n_feats:] = c2.reshape(*X.shape[:-1], 36)
    return X


def girar(X, n_feats, grados, rng):
    """Aumento de datos: gira el esqueleto alrededor del eje vertical (otro ángulo de cámara)."""
    X = X.copy()
    c = X[..., n_feats:].reshape(*X.shape[:-1], 12, 3)
    t = np.radians(rng.uniform(-grados, grados, size=len(X)))[:, None, None]
    x, z = c[..., 0].copy(), c[..., 2].copy()
    c[..., 0] = np.cos(t) * x + np.sin(t) * z
    c[..., 2] = -np.sin(t) * x + np.cos(t) * z
    X[..., n_feats:] = c.reshape(*X.shape[:-1], 36)
    return X
