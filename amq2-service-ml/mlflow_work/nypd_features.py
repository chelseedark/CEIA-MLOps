"""Limpieza determinística y transformador original del TP de AMq I.
Se conservaron las funciones y la clase NYPDFeatureTransformer de la notebook.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, StandardScaler

# ============================================================
# 8. LIMPIEZA DETERMINÍSTICA
# ============================================================

# ------------------------------------------------------------
# Conversión robusta de fechas
# ------------------------------------------------------------

def parsear_fecha(serie):
    """
    Convierte una serie a datetime tolerando formatos mixtos.

    Se intenta primero con format="mixed", disponible en versiones
    recientes de pandas. Si no fuera compatible, se utiliza el
    parseo automático tradicional.
    """
    try:
        return pd.to_datetime(
            serie,
            format="mixed",
            errors="coerce",
        )

    except (TypeError, ValueError):

        return pd.to_datetime(
            serie,
            errors="coerce",
        )


# ------------------------------------------------------------
# Conversión robusta de variables numéricas
# ------------------------------------------------------------

def a_numerico_robusto(serie):
    """
    Convierte una serie a valores numéricos.

    También reemplaza comas decimales por puntos antes de
    realizar la conversión.
    """
    return pd.to_numeric(
        serie
        .astype(str)
        .str.replace(
            ",",
            ".",
            regex=False,
        ),
        errors="coerce",
    )


# ------------------------------------------------------------
# Función principal de limpieza
# ------------------------------------------------------------

def limpieza_deterministica(data):
    """
    Aplica transformaciones determinísticas necesarias
    antes del modelado.

    Estas operaciones no aprenden parámetros a partir de
    los datos, por lo que pueden realizarse antes del Pipeline.
    """

    data = data.copy()


    # --------------------------------------------------------
    # Fechas
    # --------------------------------------------------------

    for col in [
        "CMPLNT_FR_DT",
        "RPT_DT",
    ]:

        if col in data.columns:

            data[col] = parsear_fecha(
                data[col]
            )


    # --------------------------------------------------------
    # Coordenadas
    # --------------------------------------------------------

    for col in [
        "LATITUDE",
        "LONGITUDE",
    ]:

        if col in data.columns:

            data[col] = a_numerico_robusto(
                data[col]
            )


    # Las coordenadas iguales a cero no representan
    # ubicaciones válidas dentro del área analizada.
    if {
        "LATITUDE",
        "LONGITUDE",
    }.issubset(data.columns):

        coordenada_cero = (
            (data["LATITUDE"] == 0)
            | (data["LONGITUDE"] == 0)
        )

        data.loc[
            coordenada_cero,
            [
                "LATITUDE",
                "LONGITUDE",
            ],
        ] = np.nan


    # --------------------------------------------------------
    # Corrección de años evidentemente imposibles
    # --------------------------------------------------------

    if "CMPLNT_FR_DT" in data.columns:

        mask_anio_imposible = (
            data[
                "CMPLNT_FR_DT"
            ].dt.year
            < 1900
        )


        def corregir_anio(fecha):
            """
            Corrige años del tipo 1026 → 2026.

            La corrección solamente se conserva si produce
            una demora temporal plausible respecto de RPT_DT.
            """
            nuevo_anio = int(
                "2"
                + str(
                    fecha.year
                )[1:]
            )

            return fecha.replace(
                year=nuevo_anio
            )


        candidatas = (
            data.loc[
                mask_anio_imposible,
                "CMPLNT_FR_DT",
            ]
            .apply(
                corregir_anio
            )
        )


        # ----------------------------------------------------
        # Validación de la corrección mediante demora
        # ----------------------------------------------------

        demora_si_corrijo = (
            data.loc[
                mask_anio_imposible,
                "RPT_DT",
            ]
            - candidatas
        ).dt.days


        sin_evidencia = (
            (demora_si_corrijo < 0)
            | (demora_si_corrijo > 1000)
        )


        idx_corregir = (
            candidatas[
                ~sin_evidencia
            ].index
        )

        idx_invalidar = (
            candidatas[
                sin_evidencia
            ].index
        )


        # Se conservan solamente las correcciones plausibles.
        data.loc[
            idx_corregir,
            "CMPLNT_FR_DT",
        ] = candidatas.loc[
            idx_corregir
        ]


        # Las fechas que no pueden corregirse de forma
        # justificable se consideran valores faltantes.
        data.loc[
            idx_invalidar,
            "CMPLNT_FR_DT",
        ] = pd.NaT


        # ----------------------------------------------------
        # Eliminación de fecha Unix epoch
        # ----------------------------------------------------

        mask_epoch = (
            data[
                "CMPLNT_FR_DT"
            ]
            == pd.Timestamp(
                "1970-01-01"
            )
        )

        data.loc[
            mask_epoch,
            "CMPLNT_FR_DT",
        ] = pd.NaT


    # --------------------------------------------------------
    # Demoras negativas
    # --------------------------------------------------------

    demora_preliminar = (
        data["RPT_DT"]
        - data["CMPLNT_FR_DT"]
    ).dt.days


    idx_negativos = (
        demora_preliminar[
            demora_preliminar < 0
        ].index
    )


    # Una fecha de ocurrencia posterior a la fecha de reporte
    # no es temporalmente válida para este análisis.
    data.loc[
        idx_negativos,
        "CMPLNT_FR_DT",
    ] = pd.NaT


    # --------------------------------------------------------
    # Variables temporales derivadas
    # --------------------------------------------------------

    data[
        "CMPLNT_FR_MONTH"
    ] = (
        data[
            "CMPLNT_FR_DT"
        ].dt.month
    )


    data[
        "CMPLNT_FR_DOW"
    ] = (
        data[
            "CMPLNT_FR_DT"
        ].dt.dayofweek
    )


    data[
        "CMPLNT_FR_HOUR"
    ] = pd.to_datetime(
        data[
            "CMPLNT_FR_TM"
        ],
        format="%H:%M:%S",
        errors="coerce",
    ).dt.hour


    # --------------------------------------------------------
    # Demora entre ocurrencia y reporte
    # --------------------------------------------------------

    data[
        "DEMORA_REPORTE_DIAS"
    ] = (
        data["RPT_DT"]
        - data["CMPLNT_FR_DT"]
    ).dt.days


    return data



# ============================================================
# 11. PREPROCESAMIENTO DENTRO DEL PIPELINE
# ============================================================

# El transformador aprende todos los parámetros de preprocesamiento
# exclusivamente a partir de los datos recibidos en fit().
#
# Esto permite incluirlo dentro del Pipeline y evita que información
# del conjunto de validación intervenga en:
#
# - selección de categorías frecuentes;
# - Frequency Encoding;
# - One-Hot Encoding;
# - escalado;
# - imputación.
#
# PREM_TYP_DESC recibe un tratamiento especial: se conservan las
# categorías más frecuentes y las restantes se agrupan como OTRO.


class NYPDFeatureTransformer(
    TransformerMixin,
    BaseEstimator,
):
    """
    Transforma variables contextuales crudas en una matriz numérica.

    Principios:
    - fit() aprende parámetros únicamente del conjunto recibido;
    - PREM_TYP_DESC conserva identidad con One-Hot top-N + OTRO;
    - variables de cardinalidad alta restantes usan Frequency Encoding;
    - hora, mes y día se representan de forma cíclica;
    - escalado e imputaciones se aprenden solo en fit().
    """

    # Cantidad de categorías de premisa que conservamos explícitamente.
    TOP_N_PREMISAS = 20


    # ------------------------------------------------------------
    # Valores estructurales
    # ------------------------------------------------------------

    # En estas variables, un valor ausente puede interpretarse como
    # que la característica no resulta aplicable al registro.

    ESTRUCTURALES = {
        "HADEVELOPT": "NO_APLICA",
        "STATION_NAME": "NO_APLICA",
        "PARKS_NM": "NO_APLICA",
        "HOUSING_PSA": "NO_APLICA",
        "TRANSIT_DISTRICT": "NO_APLICA",
    }


    # ------------------------------------------------------------
    # Valores categóricos no especificados
    # ------------------------------------------------------------

    # En estas variables, la ausencia se conserva como una categoría
    # explícita en lugar de eliminar la observación.

    NO_ESPECIFICADAS = {
        "LOC_OF_OCCUR_DESC": "NO_ESPECIFICADO",
        "PREM_TYP_DESC": "NO_ESPECIFICADO",
        "JURIS_DESC": "NO_ESPECIFICADO",
    }


    # ------------------------------------------------------------
    # Variables de alta cardinalidad
    # ------------------------------------------------------------

    # PREM_TYP_DESC sale deliberadamente de este grupo porque
    # se representa mediante One-Hot Encoding top-N + OTRO.

    FREQ_COLS = (
        "HADEVELOPT",
        "STATION_NAME",
        "PARKS_NM",
        "HOUSING_PSA",
        "TRANSIT_DISTRICT",
        "JURIS_DESC",
    )


    # ------------------------------------------------------------
    # Variables representadas mediante One-Hot Encoding
    # ------------------------------------------------------------

    ONEHOT_COLS = (
        "LOC_OF_OCCUR_DESC",
        "PREM_TYP_DESC",
    )


    # ============================================================
    # NORMALIZACIÓN DE VARIABLES CATEGÓRICAS
    # ============================================================

    def _normalizar_categoricas(
        self,
        X,
    ):
        """
        Normaliza valores faltantes de las variables categóricas.

        La transformación es determinística y no aprende parámetros.
        """

        X = X.copy()


        # --------------------------------------------------------
        # Variables estructurales
        # --------------------------------------------------------

        for col, valor in self.ESTRUCTURALES.items():

            if col in X.columns:

                X[col] = (
                    X[col]
                    .astype("object")
                    .fillna(valor)
                    .astype(str)
                )


        # --------------------------------------------------------
        # Variables no especificadas
        # --------------------------------------------------------

        for col, valor in self.NO_ESPECIFICADAS.items():

            if col in X.columns:

                X[col] = (
                    X[col]
                    .astype("object")
                    .fillna(valor)
                    .astype(str)
                )


        return X


    # ============================================================
    # AGRUPACIÓN DE PREMISAS
    # ============================================================

    def _agrupar_premisas(
        self,
        X,
    ):
        """
        Conserva las categorías frecuentes aprendidas en fit()
        y agrupa cualquier otra como OTRO.
        """

        X = X.copy()


        if "PREM_TYP_DESC" in X.columns:

            X["PREM_TYP_DESC"] = (
                X["PREM_TYP_DESC"]
                .where(
                    X["PREM_TYP_DESC"].isin(
                        self.premisas_top_
                    ),
                    "OTRO",
                )
            )


        return X


    # ============================================================
    # FIT
    # ============================================================

    def fit(
        self,
        X,
        y=None,
    ):
        """
        Aprende todos los parámetros necesarios para transformar
        posteriormente observaciones nuevas.

        Ningún parámetro se calcula fuera del conjunto recibido
        por este método.
        """

        X = self._normalizar_categoricas(
            X
        )


        # --------------------------------------------------------
        # A) PREM_TYP_DESC:
        # categorías principales del subconjunto de entrenamiento
        # --------------------------------------------------------

        if "PREM_TYP_DESC" in X.columns:

            conteo_premisas = (
                X["PREM_TYP_DESC"]
                .value_counts()
            )

            self.premisas_top_ = set(
                conteo_premisas
                .head(
                    self.TOP_N_PREMISAS
                )
                .index
            )

        else:

            self.premisas_top_ = set()


        # Se genera una copia con las categorías poco frecuentes
        # agrupadas como OTRO.

        X_ohe = self._agrupar_premisas(
            X
        )


        # --------------------------------------------------------
        # B) Intento / completado
        # --------------------------------------------------------

        mapa = {
            "COMPLETED": 1.0,
            "ATTEMPTED": 0.0,
        }


        crm_train = (
            X["CRM_ATPT_CPTD_CD"]
            .astype(str)
            .str.upper()
            .map(mapa)
        )


        # Si todos los valores fueran faltantes se utiliza 1.0.
        # En caso contrario se aprende la moda del conjunto de fit.

        self.crm_fill_ = (
            1.0
            if crm_train.dropna().empty
            else float(
                crm_train
                .mode()
                .iloc[0]
            )
        )


        # --------------------------------------------------------
        # C) Frequency Encoding para alta cardinalidad restante
        # --------------------------------------------------------

        self.freq_cols_ = [
            col
            for col in self.FREQ_COLS
            if col in X.columns
        ]


        # Para cada categoría se aprende su frecuencia relativa
        # únicamente sobre el conjunto recibido por fit().

        self.freq_maps_ = {
            col: (
                X[col]
                .astype(str)
                .value_counts(
                    normalize=True
                )
            )
            for col in self.freq_cols_
        }


        # --------------------------------------------------------
        # D) One-Hot Encoding
        # --------------------------------------------------------

        self.onehot_cols_ = [
            col
            for col in self.ONEHOT_COLS
            if col in X_ohe.columns
        ]


        # Compatibilidad con versiones nuevas y antiguas
        # de scikit-learn.

        try:

            self.ohe_ = OneHotEncoder(
                sparse_output=False,
                handle_unknown="ignore",
            )

        except TypeError:

            self.ohe_ = OneHotEncoder(
                sparse=False,
                handle_unknown="ignore",
            )


        if self.onehot_cols_:

            self.ohe_.fit(
                X_ohe[
                    self.onehot_cols_
                ]
            )


        # --------------------------------------------------------
        # E) Coordenadas geográficas
        # --------------------------------------------------------

        self.geo_scaler_ = (
            MinMaxScaler()
        )


        self.geo_scaler_.fit(
            X[
                [
                    "LATITUDE",
                    "LONGITUDE",
                ]
            ].astype(float)
        )


        # --------------------------------------------------------
        # F) Demora de reporte:
        # transformación logarítmica + estandarización
        # --------------------------------------------------------

        demora_log = np.log1p(
            X[
                "DEMORA_REPORTE_DIAS"
            ]
            .astype(float)
            .clip(lower=0)
            .to_numpy()
            .reshape(-1, 1)
        )


        self.demora_scaler_ = (
            StandardScaler()
        )


        self.demora_scaler_.fit(
            demora_log
        )


        # --------------------------------------------------------
        # G) Estructura final de la matriz
        # --------------------------------------------------------

        # Se construye una primera matriz transformada para fijar
        # el orden definitivo de las columnas.

        matriz = self._transform_core(
            X
        )


        self.feature_names_out_ = list(
            matriz.columns
        )


        # Las medianas se aprenden solamente sobre el conjunto
        # utilizado en fit(). Luego se emplean para imputar valores
        # residuales durante transform().

        self.medians_ = matriz.median(
            numeric_only=True
        )


        return self


    # ============================================================
    # TRANSFORMACIÓN INTERNA
    # ============================================================

    def _transform_core(
        self,
        X,
    ):
        """
        Construye la matriz numérica utilizando exclusivamente
        los parámetros aprendidos previamente en fit().
        """

        X = self._normalizar_categoricas(
            X
        )


        X_ohe = self._agrupar_premisas(
            X
        )


        partes = []


        # --------------------------------------------------------
        # Geografía
        # --------------------------------------------------------

        geo = pd.DataFrame(
            self.geo_scaler_.transform(
                X[
                    [
                        "LATITUDE",
                        "LONGITUDE",
                    ]
                ].astype(float)
            ),
            columns=[
                "LATITUDE_MM",
                "LONGITUDE_MM",
            ],
            index=X.index,
        )


        partes.append(
            geo
        )


        # --------------------------------------------------------
        # Demora de reporte
        # --------------------------------------------------------

        demora_log = np.log1p(
            X[
                "DEMORA_REPORTE_DIAS"
            ]
            .astype(float)
            .clip(lower=0)
            .to_numpy()
            .reshape(-1, 1)
        )


        demora_std = pd.DataFrame(
            self.demora_scaler_.transform(
                demora_log
            ),
            columns=[
                "DEMORA_REPORTE_LOG_Z"
            ],
            index=X.index,
        )


        partes.append(
            demora_std
        )


        # --------------------------------------------------------
        # Variables temporales cíclicas
        # --------------------------------------------------------

        # Mes, hora y día de la semana poseen naturaleza circular.
        # La representación seno/coseno evita interpretar, por ejemplo,
        # diciembre y enero como extremos alejados.

        temporales = pd.DataFrame(
            {
                "MONTH_SIN": np.sin(
                    2
                    * np.pi
                    * X[
                        "CMPLNT_FR_MONTH"
                    ].astype(float)
                    / 12
                ),

                "MONTH_COS": np.cos(
                    2
                    * np.pi
                    * X[
                        "CMPLNT_FR_MONTH"
                    ].astype(float)
                    / 12
                ),

                "HOUR_SIN": np.sin(
                    2
                    * np.pi
                    * X[
                        "CMPLNT_FR_HOUR"
                    ].astype(float)
                    / 24
                ),

                "HOUR_COS": np.cos(
                    2
                    * np.pi
                    * X[
                        "CMPLNT_FR_HOUR"
                    ].astype(float)
                    / 24
                ),

                "DOW_SIN": np.sin(
                    2
                    * np.pi
                    * X[
                        "CMPLNT_FR_DOW"
                    ].astype(float)
                    / 7
                ),

                "DOW_COS": np.cos(
                    2
                    * np.pi
                    * X[
                        "CMPLNT_FR_DOW"
                    ].astype(float)
                    / 7
                ),
            },
            index=X.index,
        )


        partes.append(
            temporales
        )


        # --------------------------------------------------------
        # Intento / completado
        # --------------------------------------------------------

        crm = (
            X[
                "CRM_ATPT_CPTD_CD"
            ]
            .astype(str)
            .str.upper()
            .map(
                {
                    "COMPLETED": 1.0,
                    "ATTEMPTED": 0.0,
                }
            )
            .fillna(
                self.crm_fill_
            )
            .astype(float)
            .rename(
                "CRM_COMPLETED"
            )
            .to_frame()
        )


        partes.append(
            crm
        )


        # --------------------------------------------------------
        # Frequency Encoding
        # --------------------------------------------------------

        freq_df = pd.DataFrame(
            index=X.index
        )


        for col in self.freq_cols_:

            freq_df[
                f"{col}_FREQ"
            ] = (
                X[col]
                .astype(str)
                .map(
                    self.freq_maps_[col]
                )
                .fillna(0.0)
                .astype(float)
            )


        partes.append(
            freq_df
        )


        # --------------------------------------------------------
        # One-Hot Encoding:
        # LOC_OF_OCCUR_DESC + PREM_TYP_DESC top-N / OTRO
        # --------------------------------------------------------

        if self.onehot_cols_:

            ohe_array = (
                self.ohe_
                .transform(
                    X_ohe[
                        self.onehot_cols_
                    ]
                )
            )


            ohe_df = pd.DataFrame(
                ohe_array,
                columns=(
                    self.ohe_
                    .get_feature_names_out(
                        self.onehot_cols_
                    )
                ),
                index=X.index,
            )


            partes.append(
                ohe_df
            )


        # Se concatenan todas las representaciones en una única
        # matriz numérica.

        return pd.concat(
            partes,
            axis=1,
        )


    # ============================================================
    # TRANSFORM
    # ============================================================

    def transform(
        self,
        X,
    ):
        """
        Aplica a nuevas observaciones exactamente las transformaciones
        aprendidas durante fit().
        """

        matriz = self._transform_core(
            X
        )


        # Se garantiza que train, validación y test posean exactamente
        # las mismas columnas y en el mismo orden.

        matriz = matriz.reindex(
            columns=self.feature_names_out_,
            fill_value=0.0,
        )


        # Los faltantes residuales se completan con medianas aprendidas
        # en fit(). Si todavía quedara algún NaN, se reemplaza por cero.

        return (
            matriz
            .fillna(
                self.medians_
            )
            .fillna(0.0)
            .astype(float)
        )


    # ============================================================
    # NOMBRES DE FEATURES RESULTANTES
    # ============================================================

    def get_feature_names_out(
        self,
        input_features=None,
    ):
        """
        Devuelve los nombres de las variables generadas por
        el transformador.
        """

        return np.array(
            self.feature_names_out_,
            dtype=object,
        )



