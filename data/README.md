# Datos: dataset propio grabado con la cámara

Los videos NO se suben a GitHub (pesados y salen personas). Se guardan en el Drive del equipo y localmente así:

```
data/raw/
├── lagartija/
│   ├── correcta/                      miguel_001.mp4, ana_001.mp4 ...
│   ├── incorrecta_cadera_caida/
│   ├── incorrecta_cadera_alta/
│   └── incorrecta_no_baja/
├── sentadilla/
│   ├── correcta/
│   ├── incorrecta_poca_profundidad/
│   ├── incorrecta_espalda_curva/
│   └── incorrecta_rodillas_adelante/
└── plancha/                           (plancha sobre antebrazos)
    ├── correcta/
    ├── incorrecta_cadera_caida/
    └── incorrecta_cadera_alta/
```

## Cómo grabar: `src/grabar.py`

```bash
python src/grabar.py --exercise plancha --clase correcta --persona miguel
```

- Abre la cámara con el esqueleto de MediaPipe encima. **ESPACIO** = grabar una toma (5 s de cuenta regresiva y
  luego 20 s grabando), **q** = salir. Puedes grabar varias tomas seguidas sin cerrar.
- Guarda cada toma como `data/raw/<ejercicio>/<clase>/<persona>_<n>.mp4` con el número siguiente.
- Si sale **"No se ve el cuerpo completo"**, acomoda la cámara: esos cuadros no cuentan como muestras.
- Al terminar cada toma dice cuántas muestras lleva el ejercicio y cuántas faltan para 500.
- `python src/grabar.py --conteo` muestra el conteo de todo sin abrir la cámara.

## Acomodo de la cámara (igual en la grabación y en la demo)

- **Cámara FIJA y DE LADO (perfil)**: así se ve si la cadera baja o sube (lagartija y plancha), qué tan abajo llega
  la sentadilla y si la espalda va recta.
- A la **altura de la cadera** (para lagartija y plancha, más baja, cerca del piso), a **2-3 m**.
- **Cuerpo completo** a cuadro, de la cabeza a los pies. Buena luz y una sola persona en cuadro.
- **Plancha sobre antebrazos**, no con brazos estirados.
- La demo en vivo debe usar **el mismo acomodo**: el modelo aprende con lo que ve al entrenar.

## Cuánto grabar: mínimo 500 muestras por ejercicio

Una muestra es una ventana de 2 s que avanza de segundo en segundo: **una toma de 20 s da ~19 muestras**.
Con 5 personas, este plan da ~570-660 muestras por ejercicio (hay margen por si algunos cuadros no cuentan):

| Ejercicio | Tomas de 20 s **por persona** | Muestras (5 personas) |
|---|---|---|
| Lagartija | correcta 3 · cadera caída 1 · cadera alta 1 · no baja 1 | ~570 |
| Sentadilla | correcta 3 · poca profundidad 1 · espalda curva 1 · rodillas adelante 1 | ~570 |
| Plancha | correcta 3 · cadera caída 2 · cadera alta 2 | ~665 |

Son **19 tomas por persona (~6-7 minutos grabando)**. En los errores, exagerarlos lo justo para que se note, pero
de forma natural (como lo haría alguien que lo hace mal de verdad).

## Reglas

- La carpeta decide la etiqueta: `correcta` = bien hecho; `incorrecta_<error>` = mal hecho (y qué error es).
  Cualquier otra carpeta **se ignora** con un aviso.
- El prefijo del nombre (`miguel` en `miguel_001.mp4`) identifica a la persona. **Usa siempre el mismo.**
  El entrenamiento separa por persona: la MLP se evalúa con gente que no vio al entrenar.
- Pide permiso a quienes graben y no subas sus videos a un repo público.
