"""Demo con la webcam DENTRO de Google Colab.

En Colab el código corre en un servidor de Google, así que OpenCV no puede abrir tu cámara.
Aquí el navegador captura cada cuadro con JavaScript, lo manda a Python, Python lo procesa
con la misma `Demo` de predict_realtime.py y devuelve la imagen anotada, que se muestra en
la celda. Va más lento que en tu compu (~5-10 cuadros por segundo, según tu internet).

Uso en una celda de Colab (con el repo como directorio actual):

    import sys; sys.path.insert(0, 'src')
    from colab_webcam import webcam_demo
    webcam_demo('plancha', segundos=120)   # usa models/plancha_mlp.keras (+ _mlp_errores.keras)

El navegador pide permiso para usar la cámara. Para terminar: botón "Detener" o al
cumplirse `segundos`. Con guardar='demo.mp4' también graba lo que se ve.
"""
import base64
import time

import cv2
import numpy as np

from predict_realtime import Demo

_JS = r"""
var _ej = window._ej || {};
window._ej = _ej;

async function ejStart(ancho) {
  _ej.shutdown = false;
  _ej.div = document.createElement('div');
  _ej.div.style.fontFamily = 'sans-serif';
  const btn = document.createElement('button');
  btn.textContent = '⏹ Detener';
  btn.style.cssText = 'margin:6px 0;padding:6px 14px;font-size:15px;cursor:pointer';
  btn.onclick = () => { _ej.shutdown = true; };
  _ej.info = document.createElement('div');
  _ej.info.textContent = 'Iniciando cámara… (acepta el permiso del navegador)';
  _ej.img = document.createElement('img');
  _ej.img.style.width = ancho + 'px';
  _ej.img.style.display = 'block';
  _ej.div.appendChild(btn); _ej.div.appendChild(_ej.info); _ej.div.appendChild(_ej.img);
  document.querySelector('#output-area').appendChild(_ej.div);

  _ej.video = document.createElement('video');
  _ej.video.setAttribute('playsinline', '');
  _ej.video.muted = true;
  // el video tiene que estar en la página (aunque casi invisible): algunos navegadores no pintan
  // los cuadros de un <video> que no está en el documento y el canvas sale NEGRO
  _ej.video.style.cssText = 'width:1px;height:1px;opacity:0.01;position:absolute';
  _ej.div.appendChild(_ej.video);
  try {
    _ej.stream = await navigator.mediaDevices.getUserMedia(
        {video: {facingMode: 'user', width: {ideal: 640}, height: {ideal: 480}}});
  } catch (e) {
    _ej.info.textContent = 'No se pudo abrir la cámara: ' + e.name + ' (permiso del navegador, otra app usándola o no hay cámara)';
    throw e;
  }
  _ej.video.srcObject = _ej.stream;
  await _ej.video.play();
  // esperar a que lleguen cuadros de verdad (si no, los primeros salen negros o de 0x0)
  for (let i = 0; i < 100 && (_ej.video.readyState < 2 || !_ej.video.videoWidth); i++) {
    await new Promise(r => setTimeout(r, 50));
  }
  _ej.canvas = document.createElement('canvas');
  _ej.info.textContent = '';
}

function ejStop(msg) {
  if (_ej.stream) { _ej.stream.getTracks().forEach(t => t.stop()); _ej.stream = null; }
  if (_ej.info) { _ej.info.textContent = msg || 'Demo terminada.'; }
}

async function ejFrame(imgData, ancho, calidad) {
  if (!_ej.stream) { await ejStart(ancho); }
  if (imgData) { _ej.img.src = imgData; }
  if (_ej.shutdown) { ejStop('Demo detenida.'); return ''; }
  const w = _ej.video.videoWidth, h = _ej.video.videoHeight;
  if (!w || !h) { return 'esperando'; }
  if (_ej.canvas.width !== w || _ej.canvas.height !== h) { _ej.canvas.width = w; _ej.canvas.height = h; }
  _ej.canvas.getContext('2d').drawImage(_ej.video, 0, 0, w, h);
  return _ej.canvas.toDataURL('image/jpeg', calidad);
}
"""


def _decode(data_url):
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def _encode(frame, calidad):
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(calidad * 100)])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def webcam_demo(exercise, model=None, errores=None, segundos=120, ancho=640, espejo=True,
                guardar=None, calidad=0.8):
    """Corre la demo con la webcam del navegador dentro de una celda de Colab.

    exercise: 'lagartija' | 'sentadilla' | 'plancha'
    model / errores: rutas a las MLP .keras (por defecto models/<ejercicio>_mlp[_errores].keras)
    segundos: duración máxima; espejo: voltear la imagen como selfie
    guardar: ruta .mp4 para grabar lo que se ve (opcional)
    """
    from google.colab.output import eval_js
    from IPython.display import Javascript, display

    display(Javascript(_JS))
    # La webcam por el navegador da pocos cuadros por segundo: se usan todos (step=1).
    demo = Demo(exercise, model, errores, step=1)
    print("Modelo:", demo.model_name, "| errores:", "sí" if demo.errores else "no")

    prev, writer, n, t0, negros = "", None, 0, time.time(), 0
    t_last = t0
    try:
        while time.time() - t0 < segundos:
            data = eval_js(f'ejFrame("{prev}", {int(ancho)}, {calidad})')
            if not data:
                break
            if data == "esperando":          # la cámara todavía no manda cuadros
                time.sleep(0.1)
                continue
            frame = _decode(data)
            if frame is None:
                continue
            negros = negros + 1 if frame.max() < 15 else 0
            if negros == 30:
                print("⚠️  La cámara está mandando imagen NEGRA. Revisa: la tapa o el botón de privacidad de la "
                      "cámara, que ninguna otra app (Zoom, Teams, OBS, la app de Cámara) la esté usando, que el "
                      "navegador tenga permiso (candado de la barra de direcciones) y, si tienes varias cámaras, "
                      "cuál eligió el navegador. Prueba también en Chrome.")
            if espejo:
                frame = cv2.flip(frame, 1)
            frame = demo.process(frame)
            now = time.time()
            fps = 1.0 / max(now - t_last, 1e-6)
            t_last = now
            h = frame.shape[0]
            cv2.putText(frame, f"{fps:4.1f} fps | {demo.model_name}", (10, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            if guardar:
                if writer is None:
                    writer = cv2.VideoWriter(guardar, cv2.VideoWriter_fourcc(*"mp4v"), 8,
                                             (frame.shape[1], frame.shape[0]))
                writer.write(frame)
            prev = _encode(frame, calidad)
            n += 1
    finally:
        try:
            eval_js(f'ejFrame("{prev}", {int(ancho)}, {calidad}).then(() => ejStop())' if prev else "ejStop()")
        except Exception:
            pass
        if writer:
            writer.release()
        demo.close()
    dur = time.time() - t0
    print(f"{n} cuadros en {dur:.0f} s ({n / max(dur, 1e-6):.1f} fps)"
          + (f" | grabado en {guardar}" if guardar else ""))
