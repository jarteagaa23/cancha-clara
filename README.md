# Cancha Clara

Revisión de jugadas después del partido para cuerpos técnicos y analistas. A partir de una toma panorámica corta, el sistema estima qué personas pertenecen a cada equipo, localiza candidatos a balón y propone tramos de posesión. El visor permite saltar a esos instantes y exportar su índice. El usuario confirma las jugadas en el video.

Proyecto final IN1042, grupo A7. Equipo-choch: Josue Abraham Arteaga Manrique y Edgar Mauricio Trejo Delgado.

## Instalación y demostración

Requiere Python 3.11 o 3.12. FFmpeg se usa para preparar los videos del ejemplo. La inferencia acepta CPU o CUDA y descarga SigLIP (~813 MB) en la primera ejecución.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python descargar_demo.py
python -m http.server 8765 --bind 127.0.0.1
```

Abre http://127.0.0.1:8765/ y selecciona el registro 02. En **Video MP4**, abre `videos/clip_2.mp4`. Pulsa un tramo para ir a ese instante. Puedes alternar las marcas, filtrar por equipo y descargar el índice. Para 01 selecciona `videos/clip_1.mp4`. Si el proveedor impide la descarga automática, descarga los archivos desde el [cuaderno fuente de Roboflow](https://github.com/roboflow/notebooks/blob/main/notebooks/football-ai.ipynb) y recorta los primeros 20 segundos. El visor local carga el MP4 desde el navegador.

## Analizar otro clip

Prepara un MP4 panorámico de hasta 30 segundos, preferentemente sin cortes y con tasa de fotogramas constante. Para nuevos uniformes, crea una carpeta de calibración con subcarpetas `1` y `2` y coloca al menos seis recortes PNG de torso nítidos por equipo. Las subcarpetas `3`, `4` y `5` admiten árbitro, portero E1 y portero E2. Sin ejemplos de estos roles se conserva la predicción del detector cuando el clasificador se abstiene, aunque el resultado puede confundir uniformes inéditos.

```sh
python analizar.py ruta/al/clip.mp4 --calibracion ruta/a/recortes --salida salidas/partido
```

En **Abrir un análisis propio**, carga los dos CSV producidos y el mismo MP4. Para reproducir la inferencia con la calibración guardada, utiliza `--calibracion evidence/clip_2/clasificador_uniformes.npz` con el clip 02. El procesamiento en CPU es por lotes y puede demorar. `--sin-mosaicos` es una opción rápida que cambia las detecciones, por lo que se debe registrar si se usa.

## Reproducción científica

1. [Cuaderno 01 con salidas](notebooks/01_Entrenamiento_y_pruebas.ipynb): las celdas 9 y 10 documentan preparación y ajuste de YOLO. Para reentrenar, configurar el secreto `ROBOFLOW_API_KEY` como indica el cuaderno. Los pesos entrenados están en [models](models). Los bloques 18.1 a 18.4 reconstruyen la demostración histórica, incluido el entrenamiento de la cabeza multiclase. Usar el respaldo de ambos pesos o adaptar las rutas del bloque 18.1. El bloque 19 conserva la comparación binaria histórica, que empató en 24 recortes.
2. [Cuaderno 02 con salidas](notebooks/02_Evaluacion_final.ipynb): evaluación final multiclase sobre 93 recortes de seis cuadros posteriores por clip. Ejecutar desde la raíz del repositorio `python evaluar.py` o ejecutar el cuaderno. Usa los vectores guardados de SigLIP y seis valores RGB por recorte. No requiere descarga del encoder ni GPU. `referencia.csv` de cada clip guarda cuadro, caja, hash de píxeles y etiqueta visual; 0 indica descarte. La prueba excluye recortes ambiguos. Ambos métodos comparten las mismas cajas y etiquetas y predicen por argmax o centroide sin umbral de rechazo.
3. Los CSV de `evidence/clip_*/` son salidas históricas de BoT-SORT y posesión en Colab. Los resultados se reutilizan en el visor. La CLI ejecuta el modelo actual; pequeñas diferencias entre versiones y dispositivos pueden cambiar IDs y candidatos.
4. [Cuaderno de Colab del proyecto](https://colab.research.google.com/drive/1wiUIABRiHCk-2CGMvnt2F4MAxVOz2nZ9?usp=sharing).

Los 93 ejemplos provienen de los mismos dos partidos, se preservó separación temporal respecto a los recortes de calibración, y pueden repetir identidades. La prueba está condicionada a cajas seguidas por el detector. La exactitud medida aquí corresponde a equipo y rol del torso. La cobertura de posesión es la fracción de fotogramas con una asignación, mientras que su exactitud frente a etiquetas humanas queda por medir.

## Datos y modelos

- [Football Players Detection v20](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc/dataset/20), Roboflow, 372 imágenes, CC BY 4.0 según los registros de exportación.
- [Football Ball Detection v1](https://universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg/dataset/1), Roboflow, 903 imágenes, CC BY 4.0 según los registros de exportación.
- Los videos de ejemplo se enlazan desde [Football AI](https://github.com/roboflow/notebooks/blob/main/notebooks/football-ai.ipynb). Los registros tabulares se incluyen para la demo. Los clips se obtienen de la fuente.
- [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) se usa congelado. Los dos YOLO26n ajustados y los clasificadores de uniformes, con tamaño individual menor de 100 MB, se guardan en el repositorio. Aplican las condiciones de Ultralytics y de las fuentes de datos; véanse las atribuciones anteriores.

La estimación se diseñó para revisión humana. La ropa similar, la distancia, las oclusiones o los cruces pueden generar errores. Evita usarla para sanciones, selección de jugadores o decisiones arbitrales. Trabaja con video autorizado y limita su conservación.

## Captura de la demostración

[Visor con el clip 02 cargado y salto a 2.72 s](evidence/visor.jpg). La vista utiliza el MP4 original enlazado por Roboflow y los registros del modelo incluidos en este repositorio.

El [guion de exposición](EXPOSICION.md) reparte los 15 minutos entre ambos integrantes. La [prueba de ejecución local](evidence/ejecucion_cpu.json) procesó los 500 cuadros del clip 02 en una corrida de CPU Apple M2 con mosaicos. El tiempo de reloj incluye la carga de modelos y no caracteriza otros equipos.
