# Datos

Los videos NO se suben a GitHub (pesados, salen personas y la licencia de QEVD no lo permite).
Guárdalos localmente así:

```
data/raw/
├── lagartija/                         (o "Lagartijas", como en el Drive)
│   ├── correcta/                      qevd9f99d9_001.mp4, ana_001.mp4 ...
│   ├── incorrecta_cadera_alta/
│   ├── incorrecta_cadera_caida/
│   └── incorrecta_no_baja/
├── sentadilla/                        (o "Sentadillas")
│   ├── correcta/
│   ├── incorrecta_poca_profundidad/
│   ├── incorrecta_rodillas_adelante/
│   └── incorrecta_espalda_curva/
└── plancha/                           (o "Plancha"; plancha sobre antebrazos)
    ├── correcta/
    ├── incorrecta_cadera_alta/
    └── incorrecta_cadera_caida/
```

## Bajar los videos de QEVD

La carpeta del Drive del equipo ya tiene esta estructura. Descárgala completa (~570 MB) y copia
`Lagartijas/`, `Sentadillas/` y `Plancha/` dentro de `data/raw/`. No hace falta renombrarlas:
`extract_features.py` acepta mayúsculas y plural.

## Reglas

- La carpeta de clase decide la etiqueta: `correcta` = buena forma; `incorrecta_<error>` = mala forma, y lo que va
  después de `incorrecta_` queda como `tipo_error` (lo usa la MLP de errores).
- Cualquier otra carpeta (p. ej. una carpeta personal con videos sin clasificar) **se ignora** con un aviso.
  Para que cuente un video propio, muévelo a la carpeta de su clase.
- El prefijo del nombre (`ana` en `ana_001.mp4`) identifica a la persona. Se usa para que el modelo se evalúe
  con gente que no vio al entrenar. **Usa siempre el mismo prefijo para la misma persona.**
  Los clips de QEVD traen un prefijo distinto por clip (`qevd9b4a8f`), así que no dicen quién es la persona.

## Cómo grabar los videos propios: de frente, como QEVD

- **Cámara de frente** (la persona mira a la cámara), igual que en QEVD y que la webcam de la demo.
  Las coordenadas son 3D, así que unos grados de diagonal no importan; lo que no conviene es mezclar
  muchas vistas raras (desde arriba, desde atrás).
- Cámara a la altura de la cadera o un poco más alta, a ~2-3 m.
- **Cuerpo completo visible**, de la cabeza a los pies; en plancha y lagartija, que no queden cortados los tobillos.
- Buena luz, una sola persona en cuadro, 5-15 s por video.
- **Plancha sobre antebrazos** (como QEVD), no con brazos estirados: el ángulo de codo cambia y confundiría al modelo.
- Nombre: `<persona>_<n>.mp4` (p. ej. `miguel_001.mp4`), en la carpeta de su clase.
- Pide permiso a quienes graben y no subas sus videos a un repo público.
