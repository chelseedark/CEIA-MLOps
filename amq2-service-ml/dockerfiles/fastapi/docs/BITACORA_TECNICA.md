# Bitácora técnica del componente FastAPI (nypd_api)

**Responsable:** Julián Fierens  
**Rama:** `feature/fastapi`  
**Alcance:** servicio REST de inferencia del clasificador NYPD (`LAW_CAT_CD`)
entrenado por Celeste y Christian en `mlflow_work/`.

Registro incremental de decisiones, archivos, pruebas, problemas y
pendientes. Cada entrada indica qué se verificó y cómo, para distinguir
resultados comprobados de supuestos.

---

## 1. Preparación del entorno local y reproducción del modelo

**Contexto.** El modelo documentado por el subequipo MLflow (run
`996968d1…`, Logged Model `m-ac437711…`) existe solo en los volúmenes Docker
de la máquina donde se entrenó. Se decidió reproducir el entrenamiento en
lugar de importar su base, como prueba de reproducibilidad.

**Hecho y verificado:**

- Docker Desktop 29.9.3 / Compose v5.7.1 sobre WSL 2.
- Se levantó solo el perfil `mlflow` con `docker-compose.yaml` +
  `docker-compose.mlflow-work.yaml` (postgres, s3/MinIO, buckets, redis,
  mlflow). Sin Airflow ni FastAPI.
- CSV `NYPD_Complaint_Data_Current_2026_Q2.csv` en
  `amq2-service-ml/datasets/` (121.407.444 bytes). SHA-256
  `3B4C4B6773BDC8F6C9909C2CCEC5319C012CEE658F62A06B5871B9089B6592DF`,
  idéntico al documentado en `CONTROL_CIERRE.md`, comprobado en Windows y
  dentro del contenedor.
- `train_nypd.py` sin modificaciones, con `NYPD_SAMPLE_SIZE=25000`,
  `NYPD_N_ITER=4`, `NYPD_CV_FOLDS=3`. Resultado idéntico bit a bit al
  documentado: CV F1 macro `0.45118020976727485`, CV balanced accuracy
  `0.4774512421466733`, mismos hiperparámetros (120 / 18 / 2 / sqrt).
- Identificadores locales: experimento ID 1, run
  `5f51723fb69d4cb8b4f214a4949a9617`, Logged Model
  `m-59bdc18c7d7641ad8922a123c86d0109`. Los ID difieren de los del
  subequipo, como corresponde a otra instalación.

**Observaciones para el equipo:**

- `evaluate_nypd.py` tiene fijo `experiment_ids=["2"]`; en una instalación
  nueva el experimento es el 1 y la evaluación no encuentra el modelo.
- El contenedor `mlflow` no tiene `git`: los runs no registran el commit
  del código (advertencias en el log de entrenamiento).
- `data/README.md` indica extraer el CSV en `data/raw/`, pero el montaje
  Docker lo lee de `amq2-service-ml/datasets/`.

## 2. Decisiones de arquitectura

| Decisión | Fundamento |
| --- | --- |
| Componente propio en `dockerfiles/fastapi/`, paquete `nypd_api`, punto de entrada `nypd_api.main:app` | El ejemplo del docente es solo referencia; no se mantiene compatibilidad con `app.py` |
| Carga del Logged Model por `MODEL_URI` (sin Model Registry por ahora) | El enunciado no exige registro ni alias; el ID es configurable por entorno y no queda fijo en el código |
| `/predict` recibe registros NYPD originales | La API aplica la limpieza del entrenamiento; el cliente no necesita conocer las 15 variables derivadas |
| `limpieza_deterministica` se toma de la copia de `nypd_features.py` incluida en los artefactos del modelo | Garantiza usar el código con el que ese modelo fue entrenado y evita duplicarlo o montar `mlflow_work/` |
| Pydantic valida presencia y tipo, no categorías | El contrato pide no inventar validaciones incompatibles con el modelo |
| Registros con críticas faltantes tras la limpieza → 422 | Equivale a `dropna(subset=CRITICAS)` del entrenamiento |
| No se modifica `docker-compose.yaml`, `.env` ni archivos de otros integrantes | La integración con Compose se acordará con el equipo |

## 3. Archivos del componente

| Archivo | Estado | Contenido |
| --- | --- | --- |
| `Dockerfile` | reemplazado | Base `python:3.12.16-slim` fijada por digest `sha256:5e2bdb1b…`, usuario sin privilegios `api`, copia solo `nypd_api/`, `CMD uvicorn nypd_api.main:app` puerto 8800 |
| `requirements.txt` | reemplazado | Versiones fijadas iguales al `requirements.txt` del Logged Model: mlflow-skinny 3.16.1, cloudpickle 3.1.3, numpy 2.5.5, pandas 3.1.1, pyarrow 25.0.1, scikit-learn 1.9.1, scipy 1.18.1; además fastapi 0.165.0, uvicorn 0.54.0, pydantic 2.14.4, joblib 1.6.0, threadpoolctl 3.8.0, boto3 1.44.9 |
| `requirements-dev.txt` | nuevo | `-r requirements.txt` + pytest 9.2.0; solo para el contenedor de pruebas |
| `nypd_api/__init__.py` | nuevo | Paquete |
| `nypd_api/schemas.py` | nuevo | Modelos Pydantic de entrada, salida y errores de `/predict` |
| `nypd_api/preprocessing.py` | nuevo | `preparar_registros(registros, limpieza)` |
| `nypd_api/config.py` | nuevo | `Configuracion.desde_entorno()`: `MODEL_URI` (sin valor por defecto) y `MLFLOW_TRACKING_URI` (por defecto `http://mlflow:5000`) |
| `nypd_api/model_service.py` | nuevo | `cargar_desde_mlflow()` y `ServicioModelo` (carga única, verificación e inferencia) |
| `nypd_api/main.py` | nuevo | App FastAPI: ciclo de vida, `GET /`, `GET /health`, `POST /predict`, manejo de errores y OpenAPI |
| `tests/` | nuevo | `conftest.py`, `dobles.py`, `test_preprocessing.py`, `test_equivalencia_entrenamiento.py`, `test_model_service.py`, `test_api.py` |
| `docs/BITACORA_TECNICA.md` | nuevo | Este documento |
| `README.md` | nuevo | Documentación del componente: arquitectura, dependencias, configuración, ejecución, endpoints y pruebas |

El `app.py` del docente sigue en la carpeta pero la imagen no lo copia.

## 4. Imagen Docker y dependencias

**Verificado (imagen `nypd-api:dev`, 1,07 GB):**

- `docker build` termina con código 0; `pip check` sin conflictos.
- `/app` contiene solo `nypd_api/` y `requirements.txt`.
- Desde un contenedor descartable en la red `amq2-service-ml_backend` se
  cargó `models:/m-59bdc18c…` como usuario `api`: `Pipeline` con
  `['prep', 'model']`, clases `['FELONY', 'MISDEMEANOR', 'VIOLATION']`.
- Tras la carga, `nypd_features` se importa desde la carpeta `code/` de los
  artefactos y su clase es la misma del pipeline.
- Frente al contenedor `mlflow`, solo difieren `cryptography`, `packaging`
  y `pip`, que no intervienen en la deserialización ni en la predicción.

**Limitación:** la imagen todavía no arranca porque falta
`nypd_api/main.py` (paso de endpoints).

## 5. Esquemas (`schemas.py`)

- `RegistroNYPD`: obligatorios `CMPLNT_FR_DT`, `CMPLNT_FR_TM` (patrón
  `HH:MM:SS`), `RPT_DT`, `LATITUDE`, `LONGITUDE` (acepta `Latitude` /
  `Longitude` del CSV y coma decimal). Opcionales los 9 categóricos y
  `CMPLNT_NUM` (solo para correlacionar). Campos extra ignorados, de modo
  que una fila completa del CSV es válida y `LAW_CAT_CD` no interviene.
- `PredictRequest` (1 a 1000 registros), `ProbabilidadesClase`,
  `PrediccionRegistro`, `PredictResponse`, `ErrorRegistro`,
  `ErrorPrediccion` (422) y `ErrorServicio` (503).
- Los ejemplos usan categorías aprendidas por el modelo (por ejemplo
  `TRANSIT - NYC SUBWAY`, `N.Y. TRANSIT POLICE`, `125 STREET`).
- Validados con Pydantic 2.14.4 tratando advertencias como errores.
  Solo dependen de `typing` y `pydantic`.

## 6. Preprocesamiento (`preprocessing.py`)

Secuencia: `""`/`"(null)"` → nulo; `HOUSING_PSA` y `TRANSIT_DISTRICT` a
float (como `read_csv`, para obtener las claves `"1251.0"` aprendidas);
`limpieza_deterministica` sin cambios; rechazo de registros con críticas
faltantes y motivo legible; 15 `PREDICTORES` en orden y con
`TIPOS_ENTRENAMIENTO`. No se aplica el filtro de período de `RPT_DT`.

**Hallazgo:** con un solo registro pandas infiere tipos distintos a los del
entrenamiento (`int32`/`int64`/`object`). Se fijaron los tipos que produce
`train_nypd.obtener_datos()` sobre el CSV completo.

## 7. Pruebas del preprocesamiento — 35 aprobadas

Ejecutadas en un contenedor descartable de `nypd-api:dev` (pandas 3.1.1,
scikit-learn 1.9.1, Python 3.12.16) con `mlflow_work/` y `datasets/`
montados en solo lectura. Escritas antes de la implementación.

- **31 unitarias:** columnas y orden; derivadas con un registro (demora 2,
  mes 3, día 5, hora 21); tipos con un registro y con opcionales nulos; lote
  y orden; lote mixto; `""`/`"(null)"`; normalización de códigos; código no
  numérico; coma decimal y alias; año 1026 corregido a 2026; siete motivos
  de rechazo; no mutación de la entrada; lista vacía; constantes iguales a
  las de `train_nypd.py` (leídas por AST, sin importarlo).
- **4 de equivalencia** contra `train_nypd.obtener_datos()` sin modificar,
  sobre el CSV completo: 279.513 / 279.503 filas; la API rechaza
  exactamente las 10 filas descartadas por el entrenamiento; las 279.503
  filas y 400 registros individuales dan DataFrames idénticos
  (`assert_frame_equal(check_exact=True)`: valores, tipos, faltantes y orden).

## 7 bis. Servicio del modelo (`config.py`, `model_service.py`)

**Diseño:**

- `cargar_desde_mlflow(model_uri, tracking_uri)` descarga los artefactos
  del Logged Model a una carpeta temporal propia
  (`mlflow.artifacts.download_artifacts`) y carga el pipeline desde ahí.
  Conocer esa carpeta permite verificar, antes de aceptar el modelo:
  - que las etapas sean `['prep', 'model']`;
  - que la clase del paso `prep` provenga de `code/nypd_features.py` de
    esos artefactos y no de otra copia importada;
  - que exista `limpieza_deterministica()` en ese mismo módulo, que es la
    función que se entrega al preprocesamiento;
  - las versiones del `requirements.txt` del modelo frente a las instaladas
    (las diferencias se registran como advertencia y se exponen en el estado);
  - el SHA-256 del código del modelo, para trazabilidad.
- Antes de cargar se quitan de `sys.modules` los módulos con el nombre de
  los archivos de `code/`. Si no, el unpickler reutilizaría una copia ya
  importada (por ejemplo la de `mlflow_work/`) y la verificación fallaría.
- `ServicioModelo` carga el modelo una sola vez, de forma perezosa y con un
  lock (solicitudes concurrentes no lo cargan dos veces). Si la carga falla,
  guarda el motivo y reintenta en la siguiente solicitud. *(Modificado
  después por la revisión externa: ver sección 12.)*
- `predecir()` prepara los registros, ejecuta `predict_proba()` y
  `predict()`, asocia cada probabilidad a su clase por `classes_` (no por
  posición) y verifica que `predict` coincida con la clase de mayor
  probabilidad.
- Errores: `ModeloNoDisponible` (falta `MODEL_URI`, falla de carga o
  contrato no cumplido; será 503), `RegistrosInvalidos` (se propaga sin
  inferir; 422) y `ErrorInferencia` (falla del pipeline; 500).
- `estado()` resume URI, si está cargado, último error, clases, SHA-256 del
  código y diferencias de versiones, para `/health`.

**Verificado previamente:** la descarga de los artefactos tarda menos de
1 s; tras cargar desde la carpeta local, `nypd_features` se importa desde su
`code/` y su clase es la del pipeline; un ID inexistente devuelve
`RESOURCE_DOES_NOT_EXIST` del servidor.

## 7 ter. Pruebas del servicio del modelo — 22 aprobadas (57 en total)

Mismo contenedor de pruebas, ahora en la red `amq2-service-ml_backend` con
`MODEL_URI=models:/m-59bdc18c…` y acceso a MinIO.

- **14 sin MLflow:**
  - lectura de configuración y valores por defecto;
  - sin `MODEL_URI`;
  - error de carga y reintento posterior;
  - carga única con 3 solicitudes y con 5 hilos concurrentes;
  - clases inesperadas;
  - servidor inaccesible;
  - probabilidades asociadas por `classes_` con un orden no alfabético;
  - índice y `CMPLNT_NUM` como texto;
  - `RegistrosInvalidos` sin llegar a inferir;
  - falla de `predict_proba` convertida en `ErrorInferencia`;
  - `predict` inconsistente con `predict_proba`.

  Usan un pipeline falso solo para provocar casos que el modelo real no
  produce; la limpieza es siempre la real.
- **8 con el Logged Model real:**
  - la limpieza sale de `code/nypd_features.py` de los artefactos;
  - las versiones coinciden con las del modelo, sin diferencias;
  - el SHA-256 del código del modelo es igual al de `mlflow_work/nypd_features.py`;
  - un modelo inexistente da `RESOURCE_DOES_NOT_EXIST`;
  - la predicción de un registro;
  - las probabilidades del servicio son iguales a `predict_proba` columna por columna.
- **Equivalencia de inferencia (exacta, `np.array_equal`):**
  - `predict_proba()` y `predict()` sobre las 279.503 filas preparadas por
    `train_nypd.obtener_datos()` son idénticos a los obtenidos con las
    mismas filas preparadas por la API;
  - `ServicioModelo.predecir()` sobre 1000 registros reproduce exactamente
    el `predict_proba` del entrenamiento.

  No se calcularon métricas ni se usó el test para decidir nada.

**Problema encontrado y corregido durante las pruebas:**
`mlflow.set_tracking_uri()` (MLflow 3.16.1) también reescribe la variable de
entorno `MLFLOW_TRACKING_URI` del proceso. La prueba del servidor
inaccesible dejaba esa variable en `http://127.0.0.1:9` y la fixture de
pruebas que la leía después cargaba el modelo contra esa dirección. Además,
la prueba del modelo inexistente pasaba por el motivo equivocado, porque el
mensaje de un error de conexión también contenía el ID. Correcciones:

- la URI de las pruebas se captura al importar `conftest.py`;
- la prueba inaccesible restaura la variable;
- la prueba del modelo inexistente exige `RESOURCE_DOES_NOT_EXIST`;
- `cargar_desde_mlflow()` fija tracking y registry URI y pasa
  `tracking_uri` explícito a la descarga.

En la API no afecta, porque la configuración se lee una sola vez al
iniciar.

## 7 quater. Aplicación FastAPI (`main.py`)

**Rutas:**

| Ruta | Respuesta | Uso |
| --- | --- | --- |
| `GET /` | `InfoAPI` | Nombre, versión (0.1.0), descripción y rutas |
| `GET /health` | `HealthResponse` | Siempre 200 si el servidor funciona; `modelo.disponible`, `cargando`, `error`, `model_uri`, clases, SHA-256 del código del modelo y diferencias de versiones; `estado` = `ok` o `degradado` |
| `POST /predict` | `PredictResponse` / 422 `ErrorPrediccion` / 503 y 500 `ErrorServicio` | Inferencia sobre 1 a 1000 registros |
| `GET /docs`, `/redoc`, `/openapi.json` | — | Documentación generada por FastAPI |

**Decisiones:**

- **Ciclo de vida.** `lifespan` crea un único `ServicioModelo` desde el
  entorno y lanza la carga en segundo plano
  (`iniciar_carga_en_segundo_plano()`). El servidor responde `/health`
  mientras el modelo se descarga; `/predict` espera a que termine la carga
  en curso. No se descarga el modelo en cada solicitud.
- **`/health` separa servidor y modelo.** Responde 200 mientras el proceso
  funciona, aunque el modelo no esté disponible (`estado: "degradado"`).
  Si más adelante Compose u otro orquestador necesitan un chequeo de
  disponibilidad que falle sin modelo, se puede agregar una ruta aparte.
- **Un solo formato de 422.** Los errores de esquema de FastAPI/Pydantic se
  convierten a `ErrorPrediccion`, igual que los de la limpieza, con
  `indice` del registro (o null si el error no corresponde a uno) y el
  campo involucrado. Por eso `ErrorRegistro.indice` pasó a ser opcional y
  OpenAPI ya no muestra `HTTPValidationError`.
- **500 sin detalles internos.** El mensaje de la excepción queda en el log,
  no en la respuesta.
- **`/predict` síncrona.** FastAPI la ejecuta en un hilo aparte, así la
  inferencia (CPU) no bloquea el bucle de eventos.
- **Documentación.** Tres ejemplos de solicitud en Swagger (`un_registro`,
  `lote_formato_csv`, `registro_rechazado`), ejemplos de respuesta 422 y
  500, descripción del modelo y sus limitaciones.
- Esquemas nuevos en `schemas.py`: `InfoAPI`, `EstadoModelo` y
  `HealthResponse`. En `model_service.py`, el estado agrega `cargando`.
- `requirements-dev.txt` incorpora `httpx2==2.16.2`, que Starlette 1.10
  usa para `TestClient` (el paquete `httpx` está marcado como obsoleto y
  emitía una advertencia).

## 7 quinquies. Pruebas HTTP — 76 aprobadas en total

- `test_api.py`, **18 pruebas:**
  - `GET /` y `/docs`;
  - `/health` sin `MODEL_URI`, con modelo cargado y durante la carga, donde
    el servidor responde y el modelo figura como `cargando`;
  - `/predict` válida;
  - el ejemplo de Swagger aceptado;
  - 422 por esquema con el índice del registro, por lista vacía (índice
    null), por JSON mal formado y por la limpieza;
  - 503 sin modelo;
  - 500 sin exponer el mensaje interno;
  - una sola carga del modelo en todo el ciclo de vida;
  - OpenAPI: rutas, `$ref` de cada código de respuesta, campos
    obligatorios, descripciones y ausencia de `HTTPValidationError`;
  - los ejemplos de OpenAPI validan contra `PredictRequest`;
  - dos pruebas con el modelo real: `/health` disponible y sin diferencias
    de versiones, y la predicción HTTP igual, columna por columna, al
    `predict_proba` del pipeline.

  Todas las respuestas se validan contra el esquema Pydantic declarado.
- `test_model_service.py` suma una prueba del estado `cargando` (23 en
  total).
- **Suite completa: 76 aprobadas, 0 fallidas** (35 de preprocesamiento,
  23 del servicio y 18 HTTP), en unos 2 minutos.

## 7 sexies. Prueba de la imagen con un modelo real

Imagen reconstruida; `/app` contiene solo `nypd_api/` y
`requirements.txt`. Se ejecutó sin Docker Compose ni código del docente:

```powershell
docker run -d --name nypd-api-dev --network amq2-service-ml_backend -p 8800:8800 -e MODEL_URI=models:/m-59bdc18c7d7641ad8922a123c86d0109 -e MLFLOW_TRACKING_URI=http://mlflow:5000 -e MLFLOW_S3_ENDPOINT_URL=http://s3:9000 -e AWS_ACCESS_KEY_ID=minio -e AWS_SECRET_ACCESS_KEY=minio123 nypd-api:dev
```

**Resultados verificados:**

- **Arranque.** El servidor arrancó y el modelo se cargó en unos 4 s;
  `/health` → `estado: ok`, `disponible: true`, `versiones_distintas: {}`,
  SHA-256 del código del modelo
  `289454edeb28f500bec000c1f5d2c74f4d422ec34043247d5d313ca0a82df217`.
- **Predicción real.** `POST /predict` con el ejemplo de Swagger
  (2 registros) devolvió 200:
  - registro 0 → MISDEMEANOR (FELONY 0,2825; MISDEMEANOR 0,4694;
    VIOLATION 0,2481);
  - registro 1, en formato CSV con coma decimal y `(null)` → FELONY
    (0,7399; 0,1942; 0,0659).
- **Rechazo.** El mismo pedido con `24:00:00` devolvió 422 con el índice,
  `CMPLNT_FR_HOUR` y el motivo.
- **Documentación.** `/docs` devolvió 200 y Swagger UI se ve correctamente
  en el navegador.

**Observación:** `Invoke-RestMethod` de Windows PowerShell 5.1 muestra mal
los tildes (por ejemplo, el título de `GET /`) porque asume ISO-8859-1
cuando el `Content-Type` no declara charset. En el navegador y en Swagger
se ven bien. No es un error de la API.

## 8. Problemas, limitaciones y deuda técnica

### 8.1 Advertencias de pandas 3 en `nypd_features.py` (coordinar con Celeste y Christian)

- **Dónde:** `mlflow_work/nypd_features.py`, línea 287, dentro de
  `limpieza_deterministica()`: `data["CMPLNT_FR_DT"].dt.dayofweek`.
- **Qué se observa:** `Pandas4Warning: Series.dt.dayofweek is deprecated and
  will be removed in a future version. Use Series.dt.day_of_week instead.`
  Aparece una vez por llamada (431 veces en la suite).
- **Riesgo:** hoy no cambia ningún resultado. En pandas 4 el atributo se
  eliminaría y la limpieza fallaría con `AttributeError`, tanto en el
  entrenamiento como en la API. Como la API usa la copia del código
  guardada en los artefactos del modelo, ese modelo quedaría atado a
  pandas 3.x aunque se corrija el repositorio.
- **Mitigación actual:** pandas fijado en 3.1.1 en la imagen.
- **Acción:** no se modificó el archivo. Cualquier cambio (por ejemplo
  `day_of_week`, que devuelve lo mismo) corresponde a Celeste y Christian y
  requiere reentrenar o volver a registrar el modelo para que la copia de
  los artefactos lo incluya.

### 8.2 `TIPOS_ENTRENAMIENTO` depende del snapshot

Los tipos fijados reflejan el CSV con SHA-256 `3B4C…` procesado por
pandas 3.1.1: `CMPLNT_FR_HOUR` es `int32` porque ninguna hora del período
fue inválida; mes, día y demora son `float64` porque hubo fechas anuladas.
Con otro snapshot o versión de pandas podrían cambiar. No afecta al modelo
(el transformer convierte a float), pero si se reentrena hay que volver a
correr `tests/test_equivalencia_entrenamiento.py`, que detecta la
diferencia, y actualizar la constante.

### 8.3 Estado global de MLflow

MLflow guarda tracking y registry URI como estado global del proceso y
`set_tracking_uri()` modifica `os.environ`. La API usa un único servidor por
proceso, así que no hay conflicto; un servicio que necesitara varios
servidores en un mismo proceso tendría que aislarlos.

### 8.4 Otras

- Sin filtro de período: la API acepta reportes fuera de enero–junio 2026,
  población que el modelo no vio.
- `PREDICTORES` y `CRITICAS` están copiados de `train_nypd.py`; una prueba
  verifica que coincidan.
- La prueba que compara el SHA-256 del código del modelo con
  `mlflow_work/nypd_features.py` fallará a propósito si el repositorio
  cambia después de entrenar: indica que el modelo servido usa otra versión
  de la limpieza.
- Los artefactos de la carga exitosa quedan en una carpeta temporal
  (`/tmp/nypd_model_*`, unos 43 MB) durante la vida del contenedor: es una
  sola y contiene el código del modelo en uso. Las cargas fallidas eliminan
  su carpeta (sección 12).
- En la última corrida se silenció la `Pandas4Warning` para leer el reporte
  (`-W ignore::pandas.errors.Pandas4Warning`); la advertencia sigue
  existiendo (sección 8.1).

### 8.5 Observaciones del entorno de desarrollo

- **Fin de línea:** el repositorio usa `* text=auto`; Git avisa que
  `Dockerfile` y `requirements.txt` pasarán a CRLF en la copia de trabajo
  de Windows. No afecta a Docker ni a pip. Si se agregan scripts `.sh` al
  componente, conviene declarar `eol=lf` para ellos.
- **Carpetas generadas localmente:** al levantar el override de MLflow,
  Docker creó `amq2-service-ml/datasets/` (el CSV está ignorado por Git).
  Una prueba local con Python en Windows generó
  `mlflow_work/__pycache__/`; también está ignorada y puede borrarse.
- **Etiqueta de imagen:** las pruebas usan `nypd-api:dev`, distinta de
  `backend_fastapi` del compose, para no interferir con él.
- **Script de pruebas:** el comando de la sección 13 se ejecuta a mano; no
  hay todavía un script versionado ni CI que lo corra.
- **Ejecución como usuario sin privilegios:** las pruebas instalan
  `requirements-dev.txt` con `pip --user` dentro del contenedor descartable
  (unos segundos por corrida).

### 8.6 Limitación aceptada: purga de `sys.modules`

Antes de cargar, `cargar_desde_mlflow()` quita de `sys.modules` todo módulo
cuyo nombre coincida con un archivo `.py` de `code/` del modelo, para que el
transformador y la limpieza provengan de los artefactos.

- **Concurrencia:** sin riesgo. La purga ocurre con el lock tomado y solo
  mientras no hay modelo cargado, de modo que ninguna predicción está usando
  ese módulo; una vez cargado, el modelo no se recarga. Las funciones y
  clases ya cargadas conservan sus referencias aunque el módulo salga de
  `sys.modules`.
- **Efecto secundario posible:** si el modelo incluyera en `code_paths` un
  archivo con nombre de un módulo existente (`utils.py`, `json.py`), se
  quitaría ese módulo del proceso. Hoy solo viaja `nypd_features.py`.
- **Alcance práctico:** en la API real nadie importa `nypd_features` antes
  de cargar; la purga tiene efecto sobre todo en las pruebas, donde la copia
  de `mlflow_work/` ya está importada.
- **Decisión:** se mantiene el mecanismo. Condición acordable con Celeste y
  Christian: los `code_paths` del modelo deben contener solo
  `nypd_features.py` (sección 10). Si se quisiera blindar, bastaría con no
  purgar módulos que provengan de la instalación de Python.

### 8.7 Limitación aceptada: `/health` responde 200 sin modelo

`/health` informa que el servidor funciona (200) y, por separado, si el
modelo está disponible (`modelo.disponible`, `estado: ok | degradado`).
Separar ambas cosas permite diagnosticar un `MODEL_URI` incorrecto o un
MLflow caído desde la propia API. Consecuencia: un healthcheck de Compose
con `curl --fail /health` marca el contenedor como sano aunque no pueda
predecir. En el TP ningún servicio depende de que la API esté lista, así
que se acepta. Si el equipo quiere que Compose refleje la disponibilidad del
modelo, se agregaría una ruta `/ready` (503 sin modelo); no se implementa
por ahora.

## 9. Pendientes de integración

- Integración con Docker Compose: el servicio `fastapi` del compose base
  ejecuta `uvicorn app:app`, depende de `airflow-apiserver` y no recibe
  `MODEL_URI` ni `MLFLOW_TRACKING_URI`. Con la imagen nueva ese comando ya
  no funciona (la imagen ya trae su propio `CMD`, que el `command` del
  compose reemplaza). Decidir con el equipo si se modifica el compose base
  o se agrega un override. Hasta entonces, la API se levanta con el
  `docker run` de la sección 7 sexies.
- El healthcheck del compose base usa `curl --include` sobre `/` sin
  `--fail`: marcaría el contenedor como sano aunque falle. Conviene usar
  `curl --fail http://localhost:8800/health` cuando se integre.
- `MODEL_URI` no debe quedar fijo en el `.env` versionado: es propio de
  cada instalación.
- Prueba de extremo a extremo con `--profile all` y el DAG de Federico.
- Si Airflow reentrena, el nuevo modelo tendrá otro ID: hay que actualizar
  `MODEL_URI` de forma explícita (no hay promoción automática).

## 10. Para comunicar al equipo

### Problemas reales (hoy)

| Para | Tema |
| --- | --- |
| Celeste y Christian | `evaluate_nypd.py` tiene fijo `experiment_ids=["2"]`; en una instalación nueva el experimento es el 1 y la evaluación no encuentra el modelo. |
| Celeste y Christian | `data/README.md` indica extraer el CSV en `data/raw/`, pero el montaje Docker lo lee de `amq2-service-ml/datasets/`. |
| Todos | El servicio `fastapi` del compose base no funciona con la imagen nueva: `command: uvicorn app:app`, sin `MODEL_URI` ni `MLFLOW_TRACKING_URI`, y depende de `airflow-apiserver`. |
| Todos | El healthcheck del compose (`curl --include /` sin `--fail`) no detecta fallas. |

### Advertencias futuras

| Para | Tema |
| --- | --- |
| Celeste y Christian | `nypd_features.py`, línea 287: `.dt.dayofweek` obsoleto en pandas 3 y eliminado en pandas 4. El modelo registrado lleva esa copia; corregirlo exige volver a registrarlo (8.1). |
| Celeste y Christian | La imagen de MLflow no fija versiones de pandas ni scikit-learn. Si se reconstruye y se reentrena con otras versiones, hay que actualizar `requirements.txt` de la API con el del nuevo modelo. |
| Celeste y Christian | El contenedor `mlflow` no tiene `git`: los runs no registran el commit del código. |
| Celeste, Christian y Federico | `TIPOS_ENTRENAMIENTO` depende del snapshot `3B4C…`; con otro snapshot hay que correr las pruebas de equivalencia y, si cambian los tipos, actualizar la constante (8.2). |

### Decisiones de integración a acordar

| Para | Tema |
| --- | --- |
| Todos | Cómo se integra FastAPI en Docker Compose: modificar el servicio del compose base o agregar un override. Propuesta: `MODEL_URI` y `MLFLOW_TRACKING_URI` por entorno, sin depender de Airflow, healthcheck `curl --fail /health`. |
| Todos | Cómo se fija `MODEL_URI` en cada instalación sin versionar un ID propio de una máquina. |
| Todos | Eliminar el `app.py` del docente en el mismo cambio que adapte el compose. |
| Celeste y Christian | Contrato con la API: mantener `nypd_features.py` (y solo ese archivo) en `code_paths` al registrar el modelo, conservar el nombre `limpieza_deterministica` y avisar cualquier cambio de la limpieza o de `PREDICTORES` / `CRITICAS` (ver 8.6). |
| Federico | Si el DAG reentrena, el nuevo modelo tiene otro ID: acordar cómo se comunica para actualizar `MODEL_URI` (o, más adelante, registrar con nombre y alias). |
| Todos | Prueba de extremo a extremo con `--profile all` una vez integrados DAG y API. |

## 11. Cierre del componente

**Estado:** implementación funcional completa. Las 76 pruebas aprobadas y
la predicción HTTP real con el Logged Model (sección 7 sexies) son la
evidencia. El ejemplo de PowerShell del README se ejecutó contra el
contenedor y devolvió 200.

**Auditoría de la rama `feature/fastapi`** (base `d62c63d`, igual a
`origin/main`):

- Todos los cambios están en `amq2-service-ml/dockerfiles/fastapi/`: 2
  archivos modificados (`Dockerfile`, `requirements.txt`) y 15 nuevos
  (código, pruebas, README y esta bitácora).
- No hay datos, modelos, `.pyc`, cachés ni archivos temporales en el
  componente. El CSV, `mlflow_work/__pycache__/` (generado por una prueba
  local) y `.claude/settings.local.json` están ignorados por Git.
- No se incluyen secretos. Las credenciales que aparecen en los comandos
  (`minio` / `minio123`) son las de desarrollo del entorno docente, ya
  versionadas en `.env`. El `MODEL_URI` citado es un ejemplo de esta
  instalación.
- `docs_local/` (bitácora general en `.docx`) queda sin seguimiento y fuera
  del componente; no se incluye en este cambio.

**Dependencias que todavía existen respecto del ejemplo del docente:**

- `dockerfiles/fastapi/app.py` sigue en la carpeta. La imagen no lo usa.
- El servicio `fastapi` de `docker-compose.yaml` (que no se modificó)
  construye esta carpeta como `backend_fastapi`, la ejecuta con
  `uvicorn app:app`, verifica `/` con `curl` y depende de
  `airflow-apiserver`.
- El puerto 8800 y la variable `FASTAPI_PORT` del `.env` siguen la
  convención del docente; la imagen expone 8800.
- La carpeta `dockerfiles/fastapi/` es la ubicación definida por el entorno
  docente.

Ninguna de estas dependencias afecta la ejecución independiente de la API.
Todas se resuelven al acordar la integración con Compose (sección 10).

**Registro en Git:** los 17 archivos del componente se registraron en el
commit `560eb4e` de la rama `feature/fastapi`, publicada en `origin` sin
pull request. Por decisión explícita, ese commit no elimina `app.py` ni
modifica Docker Compose: ambos temas se resolverán en la integración con el
equipo. Los problemas y decisiones pendientes que hay que comunicar son los
de la sección 10.

## 12. Correcciones tras la revisión externa

Una auditoría externa de `feature/fastapi` revisó cinco puntos. Se
priorizaron así:

| # | Tema | Gravedad | Resolución |
| --- | --- | --- | --- |
| 1 | Compose ejecuta `uvicorn app:app` y no pasa `MODEL_URI` / `MLFLOW_TRACKING_URI` | Alta | En la integración, con el equipo (secciones 9 y 10) |
| 2 | Purga de `sys.modules` | Baja | Limitación aceptada (8.6) |
| 3 | Reintentos de carga con MLflow caído | Media | **Corregido** antes del PR |
| 4 | `/health` 200 sin modelo | Baja | Limitación aceptada (8.7); sin `/ready` por ahora |
| 5 | Carpetas temporales de cargas fallidas | Baja | **Corregido** antes del PR |

**Problema del punto 3 (verificado):** con los valores por defecto de
MLflow 3.16.1 (7 reintentos, factor de espera 2, timeout de 120 s), una
carga contra un servidor que rechaza conexiones tardó unos 250 s. Cada
`/predict` sin modelo reintentaba con el lock tomado. Las demás solicitudes
esperaban y después reintentaban una por una. Como `/health` era síncrona,
compartía el pool de 40 hilos y podía quedar bloqueada. Una prueba nueva
reprodujo ese bloqueo antes de la corrección.

**Correcciones:**

- `Dockerfile`: `ENV MLFLOW_HTTP_REQUEST_MAX_RETRIES=2` y
  `MLFLOW_HTTP_REQUEST_TIMEOUT=10`, sobrescribibles con `-e`.
- `model_service.py`:
  - **Pausa de 30 s** (`PAUSA_TRAS_FALLO`) después de un fallo. Durante la
    pausa, `cargar()` lanza `ModeloNoDisponible` al instante con el último
    error y el tiempo restante, sin descargar. La comprobación se repite
    después de obtener el lock, así que las solicitudes que esperaban
    mientras otra fallaba no reintentan.
  - Toda excepción del cargador, aunque sea inesperada, se convierte en
    `ModeloNoDisponible`, queda registrada y activa la pausa.
  - `cargar_desde_mlflow()` elimina su carpeta temporal ante cualquier
    falla, incluidas las posteriores a la descarga. La validación de clases
    también ocurre ahí, para que un modelo rechazado no deje archivos.
  - Reloj inyectable, solo para las pruebas.
- `main.py`: `/health` pasa a `async def`. `estado()` no bloquea, así que
  responde aunque el pool de hilos esté ocupado. Su contrato HTTP no cambia.

**Pruebas — 88 aprobadas, 0 fallidas** (76 anteriores + 12 nuevas). Las
nuevas se escribieron antes de la corrección y se las vio fallar.

- **`test_model_service.py`:**
  - sin reintentos durante la pausa;
  - la pausa vale 30 s por defecto;
  - 5 solicitudes concurrentes con MLflow caído producen un solo intento;
  - una excepción inesperada se informa y activa la pausa;
  - el Dockerfile define los valores;
  - con la configuración de la imagen, un MLflow caído falla en menos de
    20 s;
  - una carga fallida no deja carpeta;
  - una falla posterior a la descarga elimina la carpeta;
  - una carga exitosa conserva una sola carpeta con `model.pkl` y `code/`.

  La prueba de reintento existente se adaptó: ahora el reintento ocurre
  pasada la pausa.
- **`test_api.py`:**
  - `/predict` responde 503 en menos de 2 s, tres veces, sin nuevas cargas;
  - `/health` es asíncrona;
  - con el pool limitado a un hilo y ocupado por un `/predict`, `/health`
    responde.
- **Verificación con el contenedor real**, apuntando a un MLflow
  inexistente:
  - la carga inicial falló en 10 s (antes, unos 250 s);
  - tres `/predict` respondieron 503 en 24 a 143 ms;
  - el log registra un solo intento;
  - `/tmp` quedó vacío.

  `nypd-api-dev` se recreó con la imagen nueva y predice normalmente.

**Archivos modificados en esta corrección:** `Dockerfile`,
`nypd_api/model_service.py`, `nypd_api/main.py`, `tests/dobles.py`,
`tests/test_model_service.py`, `tests/test_api.py`, `README.md` y esta
bitácora.

## 13. Cómo ejecutar las pruebas

Desde PowerShell en `amq2-service-ml`, con la imagen `nypd-api:dev`
construida, el perfil `mlflow` levantado y el CSV en `datasets/`
(reemplazar `MODEL_URI` por el modelo propio):

```powershell
docker run --rm --network amq2-service-ml_backend -e MODEL_URI=models:/m-59bdc18c7d7641ad8922a123c86d0109 -e MLFLOW_TRACKING_URI=http://mlflow:5000 -e MLFLOW_S3_ENDPOINT_URL=http://s3:9000 -e AWS_ACCESS_KEY_ID=minio -e AWS_SECRET_ACCESS_KEY=minio123 -v "$PWD\dockerfiles\fastapi:/app:ro" -v "$PWD\mlflow_work:/ref/mlflow_work:ro" -v "$PWD\datasets:/ref/datasets:ro" -w /app --entrypoint sh nypd-api:dev -c "pip install --user -q -r requirements-dev.txt && python -m pytest -p no:cacheprovider -q tests"
```

Sin `MODEL_URI` se omiten las pruebas con MLflow; sin el CSV o sin
`mlflow_work/` se omiten las que los necesitan. La suite completa (88 pruebas)
tarda unos 3 minutos. Si se modificó el código de `nypd_api/`, reconstruir la
imagen antes de probarla con `docker run`; las pruebas, en cambio, montan el
código de la carpeta y no requieren reconstruir.
