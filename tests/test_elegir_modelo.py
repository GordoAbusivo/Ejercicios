"""elegir_modelo.py: escoger el mejor modelo de cada ejercicio según las tablas de resultados."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from elegir_modelo import mejores_modelos  # noqa: E402


def _tablas(tmp, archivos, label_rows, err_rows):
    (tmp / "models").mkdir()
    (tmp / "results").mkdir()
    for f in archivos:
        (tmp / "models" / f).write_text("x")
    cols = ["ejercicio", "modelo", "f1_macro"]
    pd.DataFrame(label_rows, columns=cols).to_csv(tmp / "results" / "comparacion_label.csv", index=False)
    pd.DataFrame(err_rows, columns=cols).to_csv(tmp / "results" / "comparacion_tipo_error.csv", index=False)


def test_auto_elige_el_de_mejor_f1(tmp_path):
    _tablas(tmp_path,
            ["lagartija_mejor.joblib", "lagartija_cnn.keras", "lagartija_cnn_completa.keras",
             "lagartija_errores.joblib", "lagartija_cnn_errores.keras",
             "sentadilla_mejor.joblib", "sentadilla_cnn_completa.keras", "sentadilla_errores.joblib"],
            [("lagartija", "rf", .59), ("lagartija", "cnn", .62), ("lagartija", "cnn_completa", .73),
             ("sentadilla", "hgb", .64), ("sentadilla", "cnn_completa", .63)],
            [("lagartija", "rf", .53), ("lagartija", "cnn", .51), ("sentadilla", "rf", .60)])
    kw = dict(models=tmp_path / "models", results=tmp_path / "results")
    m, e = mejores_modelos("lagartija", **kw)
    assert m.endswith("lagartija_cnn_completa.keras") and e.endswith("lagartija_errores.joblib")
    m, e = mejores_modelos("sentadilla", **kw)
    assert m.endswith("sentadilla_mejor.joblib")
    # forzar un tipo
    m, _ = mejores_modelos("lagartija", tipo="cnn", **kw)
    assert m.endswith("lagartija_cnn.keras")


def test_tipo_mlp_y_auto_con_mlp_keras(tmp_path):
    _tablas(tmp_path, ["plancha_mlp.keras", "plancha_mlp_errores.keras", "plancha_mejor.joblib"],
            [("plancha", "mlp_vectores", .70), ("plancha", "mlp", .60), ("plancha", "logreg", .59)],
            [("plancha", "mlp_vectores", .62)])
    kw = dict(models=tmp_path / "models", results=tmp_path / "results")
    assert mejores_modelos("plancha", "mlp", **kw) == (str(tmp_path / "models" / "plancha_mlp.keras"),
                                                        str(tmp_path / "models" / "plancha_mlp_errores.keras"))
    m, e = mejores_modelos("plancha", **kw)
    assert m.endswith("plancha_mlp.keras") and e.endswith("plancha_mlp_errores.keras")


def test_sin_modelos_ni_tablas(tmp_path):
    assert mejores_modelos("plancha", models=tmp_path, results=tmp_path) == ("ninguno", None)


def test_si_el_mejor_no_existe_usa_el_siguiente(tmp_path):
    _tablas(tmp_path, ["plancha_mejor.joblib"],
            [("plancha", "cnn_completa", .61), ("plancha", "logreg", .59)], [])
    m, e = mejores_modelos("plancha", models=tmp_path / "models", results=tmp_path / "results")
    assert m.endswith("plancha_mejor.joblib") and e is None
