# Datos

Los videos NO se suben a GitHub (pesados y salen personas). Guárdalos localmente así:

```
data/raw/
├── lagartija/
│   ├── correcta/                    ana_001.mp4, ana_002.mp4, luis_001.mp4 ...
│   ├── incorrecta_cadera_caida/
│   ├── incorrecta_cadera_alta/
│   └── incorrecta_no_baja/
├── sentadilla/
│   ├── correcta/
│   ├── incorrecta_poca_profundidad/
│   └── incorrecta_torso_inclinado/
└── plancha/
    ├── correcta/
    ├── incorrecta_cadera_caida/
    └── incorrecta_cadera_alta/
```

- El prefijo del nombre (`ana`, `luis`) identifica a la persona. Se usa para que el
  modelo se evalúe con gente que no vio al entrenar.
- Cualquier carpeta que NO se llame `correcta` cuenta como clase incorrecta; lo que va
  después de `incorrecta_` queda como `tipo_error` en el CSV.
- Graba desde **un solo ángulo, de perfil** (cámara lateral, no 360°), a la altura de la cadera, a ~2-3 m,
  con el cuerpo completo visible y buena luz. Lado izquierdo o derecho da igual.
- Lagartija y sentadilla vienen del dataset de Mendeley (solo vista lateral; quedan en `correcta/` e `incorrecta/`).
  La plancha se graba nosotros: ver `docs/DATASETS.md`.
- Pide permiso a quienes graben y no subas sus videos a un repo público.
