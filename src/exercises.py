"""Reglas geométricas (baseline sin aprendizaje) para dar retroalimentación por cuadro.

OJO: son valores INICIALES tomados de referencias generales. Ajústalos con tus
propios videos (mira las distribuciones de data/processed/features.csv).
"""

RULES = {
    "lagartija": {
        "angulo_cuerpo_min": 165,   # línea hombro-cadera-tobillo casi recta
        "desv_cadera_max": 0.07,    # tolerancia de cadera alta/caída
        "codo_abajo_max": 110,      # al bajar el codo debería llegar a ~90-110°
    },
    "sentadilla": {
        "rodilla_abajo_max": 100,   # profundidad: rodilla ≲ 100° al bajar
        "inclinacion_torso_max": 55,
    },
    "plancha": {
        "angulo_cuerpo_min": 165,
        "desv_cadera_max": 0.06,
    },
}


def check_rules(exercise, f):
    """Devuelve lista de mensajes de corrección para el cuadro actual."""
    r, msgs = RULES[exercise], []
    if exercise in ("lagartija", "plancha"):
        if f["angulo_cuerpo"] < r["angulo_cuerpo_min"]:
            if f["desv_cadera"] > r["desv_cadera_max"]:
                msgs.append("Cadera muy alta")
            elif f["desv_cadera"] < -r["desv_cadera_max"]:
                msgs.append("Cadera caida")
            else:
                msgs.append("Cuerpo no alineado")
    if exercise == "sentadilla" and f["inclinacion_torso"] > r["inclinacion_torso_max"]:
        msgs.append("Torso muy inclinado")
    return msgs
