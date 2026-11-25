# Predicción de ocurrencia de infarto cerebral

En referencia al código del Trabajo Fin de Máster del Máster en Bioestadística y Bioinformática
(Centro Europeo de Másteres y Postgrados, curso 2025/26).

Desarrollo y validación interna de modelos de regresión y aprendizaje automático que estiman la probabilidad de que un registro del conjunto público *Stroke Prediction Dataset* (Kaggle) muestre `stroke = 1`, siguiendo TRIPOD+AI.

> **Uso no clínico.** Estudio exclusivamente educativo. El modelo estima un estado registrado, sin fecha índice; no estima un riesgo futuro y no debe utilizarse para el diagnóstico, el cribado, el pronóstico, el tratamiento ni ninguna decisión clínica.

## Versión de la memoria

Las cifras de la memoria corresponden a la etiqueta **`v1.0-memoria`** (ver *Releases*).

## Estructura

Rutas relativas a la raíz del repositorio. `R/` abrevia `dataTFM/processed_dataTFM/reports/`.

| Fase | Cuaderno (`notebooksTFM/`) | Manifiesto | Salidas |
|---|---|---|---|
| 1. Planificación | `planificacion_TFM.ipynb`, `modelado_protocolo_TFM.ipynb` | — | — |
| 2. Auditoría | `auditoria_fase2_TFM.ipynb` | `R/audit_fase2/execution_manifest_audit2.json` | `R/audit_fase2/` |
| Preprocesamiento | `preprocessed_data_TFM.ipynb` | `dataTFM/processed_dataTFM/preprocessing/manifest.json` | `recipes.json`, `splits/`, `R/preprocessing/` |
| 3. EDA y asociación | `EDA_stroke_TFM.ipynb` | `R/eda_fase3/EDA_diagnostics/execution_manifest_EDA3.json` | `R/eda_fase3/` |
| 4. Modelado principal (protocolo) | `protocolo_modelado_TFM.ipynb` | `R/protocolo_fase4/protocolo_diagnosticos/execution_manifest_protocolomodelado4.json` | `R/protocolo_fase4/` |
| 4. Modelado secundario | `entrenamiento_modelos_TFM.ipynb` | `R/modelado_fase4/modeling_diagnosticos/execution_manifest.json` (ejecución final, 24-11-2026) | `R/modelado_fase4/` |
| 5. Robustez (secundario) | `robustez_modelo_TFM.ipynb` | `R/robustez_fase5/robustez_diagnosticos/execution_manifest_robustez5.json` | `R/robustez_fase5/` |
| 5. Contraste (secundario) | `contraste_robustez_TFM.ipynb` | `R/contraste_fase5/contraste_diagnosticos/execution_manifest_contraste5.json` | `R/contraste_fase5/` |
| Cierre | `cierre_analisis_TFM.ipynb` | `R/cierre_fase6/cierre_diagnosticos/execution_manifest_cierre6.json` | `R/cierre_fase6/` |

Código:

- `srcTFM/tfm_preprocessing.py`: módulo de cohortes, particiones y recetas (fuente única, decisión D01), con
  sus pruebas en `srcTFM/test_tfm_preprocessing.py`. El preprocesamiento guarda una copia en
  `dataTFM/processed_dataTFM/preprocessing/code/`.
- `dataTFM/processed_dataTFM/modelling/code/tfm_modelling.py`: funciones de la fase 4 secundaria, exportadas
  para las fases 5.
- `herramientas/`: comprobación de huellas (`verificar_manifiestos.py`) y de privacidad (`revisar_privacidad.py`).

**No incluido**: los datos originales y cualquier archivo con una fila por persona (conjuntos derivados, asignación de pliegues, predicciones fuera de muestra, valores SHAP individuales) y los modelos `.joblib`. Los manifiestos conservan sus huellas: al ejecutar los cuadernos con `stroke.csv`, se regeneran y pueden verificarse.
Tampoco se incluyen las copias de seguridad ni las versiones superadas de los cuadernos.

Otros documentos:

- `entornoTFM/snapshot_entorno_20261110_1540.txt`: entorno de ejecución.
- `registro_decisiones_TFM.md`: decisiones D01-D23, con la fecha y los resultados
  conocidos al tomarlas.
- `R/cierre_fase6/cierre_tablas/modelo_final_especificacion.json` y `modelo_final_ecuacion.txt`: modelo
  final en escala original, aplicable sin el código.

## Verificación de huellas

`herramientas/verificar_manifiestos.py` compara cada archivo con la huella SHA-256 que registró su manifiesto.
Los archivos no incluidos en el repositorio (datos y modelos) aparecen como «no encontrado». Además, hay tres
diferencias conocidas, todas posteriores a la ejecución que las registró y ninguna con efecto en los resultados:

| Manifiesto | Archivo | Motivo |
|---|---|---|
| `R/modelado_fase4/modeling_diagnosticos/execution_manifest_modelado4.json` (12-11-2026) | `ajuste_por_pliegue*.csv` y la curva de decisión | Manifiesto de la primera ejecución de la fase 4. El cuaderno se reejecutó el 24-11-2026 tras retirar la curva de decisión (D16) y alinear el texto (D19); el manifiesto vigente de esa ejecución es `execution_manifest.json`, que coincide en todos los archivos. Se conserva el anterior como registro |
| `R/robustez_fase5/.../execution_manifest_robustez5.json` y `R/contraste_fase5/.../execution_manifest_contraste5.json` (18-11-2026) | `modelling/code/tfm_modelling.py` | La reejecución de la fase 4 del 24-11-2026 volvió a exportar el módulo con los cambios de D19. Las predicciones fuera de muestra de la fase 4 que usa la fase 5 se reprodujeron idénticas (SHA-256 `0fcff898…`) |
| `R/eda_fase3/EDA_diagnostics/execution_manifest_EDA3.json` | `notebooksTFM/preprocessed_data_TFM.ipynb` | El cuaderno de preprocesamiento se modificó después de ejecutar el EDA; los conjuntos de datos y particiones que usó el EDA sí coinciden con sus huellas |

Las decisiones citadas (D16, D19) se describen en `registro_decisiones_TFM.md`.

## Cómo reproducir el análisis

1. Python 3.14.5 (también probado con 3.13 en Linux).
2. Crear un entorno virtual e instalar las dependencias:

   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requerimientosTFM.txt
   ```

3. Descargar los datos como se indica en `dataTFM/README.md` (ruta: `dataTFM/stroke.csv`).
4. Ejecutar los cuadernos en el orden de la tabla. Cada uno comprueba las huellas
   SHA-256 de sus entradas y escribe un manifiesto con las versiones y las huellas
   de sus salidas.

## Licencia y cita

Código bajo licencia MIT (`LICENSE`). Los datos no se incluyen ni se rigen por
esta licencia. Para citar el código, ver `CITATION.cff`.
