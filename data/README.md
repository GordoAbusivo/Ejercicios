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
- Graba de **perfil** (cámara lateral, cuerpo completo visible), con buena luz.
- Pide permiso a quienes graben y no subas sus videos a un repo público.
