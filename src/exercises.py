"""Reglas geométricas (baseline sin aprendizaje) para dar retroalimentación por cuadro.

Los features vienen de coordenadas 3D (ver features.py), así que las reglas valen
igual con la cámara de frente o de perfil.

OJO: son valores INICIALES tomados de referencias generales. Ajústalos con los videos
reales (mira las distribuciones de data/processed/features.csv por clase).
"""

RULES = {
    "lagartija": {
        "angulo_cuerpo_min": 160,   # línea hombro-cadera-tobillo casi recta
        "desv_cadera_max": 0.07,    # tolerancia de cadera alta/caída (fracción del largo del cuerpo)
    },
    "sentadilla": {
        "inclinacion_torso_max": 50,    # grados respecto a la vertical
        "rodilla_adelante_max": 0.30,   # cuánto pasa la rodilla la punta del pie (fracción de la pierna)
        "apertura_rodillas_min": 0.75,  # rodillas/tobillos; menor = rodillas hacia adentro
    },
    "plancha": {
        "angulo_cuerpo_min": 160,
        "desv_cadera_max": 0.06,
    },
}


def check_rules(exercise, f):
    """Devuelve lista de mensajes de corrección para el cuadro actual."""
    r, msgs = RULES[exercise], []
    if exercise in ("lagartija", "plancha"):
        if f["desv_cadera"] > r["desv_cadera_max"]:
            msgs.append("Cadera muy alta")
        elif f["desv_cadera"] < -r["desv_cadera_max"]:
            msgs.append("Cadera caida")
        elif f["angulo_cuerpo"] < r["angulo_cuerpo_min"]:
            msgs.append("Cuerpo no alineado")
    if exercise == "sentadilla":
        if f["inclinacion_torso"] > r["inclinacion_torso_max"]:
            msgs.append("Torso muy inclinado")
        if f["rodilla_adelante"] > r["rodilla_adelante_max"]:
            msgs.append("Rodillas muy adelante")
        if f["apertura_rodillas"] < r["apertura_rodillas_min"]:
            msgs.append("Rodillas hacia adentro")
    return msgs
