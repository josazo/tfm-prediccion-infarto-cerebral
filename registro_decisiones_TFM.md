# Registro de decisiones del TFM

Una entrada por decisión, en orden cronológico. No se editan entradas
anteriores: si una decisión cambia, se añade una entrada nueva que la sustituye
y se indica cuál.

Columna **Resultados vistos**: qué resultados se conocían al decidir. Es lo que
permite distinguir una enmienda justificada de un ajuste a la vista de los datos.

| ID | Fecha | Decisión | Motivo | Evidencia | Resultados vistos | Archivos afectados |
|---|---|---|---|---|---|---|
| D01 | 2026-11-10 | El módulo de recetas pasa a `srcTFM/tfm_preprocessing.py` como fuente única; el notebook lo importa y lo copia | El módulo exportado como cadena fallaba (`l1_ratio='0.0'`; `WritableIterativeImputer` no definido) | Error reproducido con scikit-learn 1.9.1; test 15/15 tras la corrección | Ninguno predictivo | `preprocessed_data_TFM.ipynb`, `srcTFM/` |
| D02 | 2026-11-10 | Rutas al CSV de auditoría corregidas a `data_audit_fase2/`; si falta, error en vez de reconstrucción | La ruta `fase2/` no existía y la reconstrucción silenciosa lo ocultaba | CSV de auditoría igual al filtro `age >= 18` con `check_dtype=True` | Ninguno | preprocesado, EDA |
| D03 | 2026-11-10 | Métrica principal de selección: log-loss; desempate por regla de 1 EE y `complexity_rank`; AP deja de ser criterio | AP no es regla propia y depende de la prevalencia; log-loss penaliza discriminación y calibración | Gneiting y Raftery 2007; Van Calster et al. 2019 | Ninguno predictivo | `recipes.json` (`selection_rule`) |
| D04 | 2026-11-10 | `gender = Other` (id 56156, n = 1, sin evento) excluido de las tres cohortes al definir la población; pliegues asignados antes de excluir | n = 1 no permite estimación; impedía converger a Firth; cifras incoherentes entre análisis | Firth sin convergencia en 2.000 iteraciones; coeficiente estancado en +4,0 (p ajustada 0,25) | EDA descriptivo y ajustado (OR) | preprocesado, EDA, splits |
| D05 | 2026-11-10 | `work_type = Never_worked` (5 adultos, 18–23 años, 0 eventos) excluido solo del modelo ajustado; se conserva en descriptivos y modelos predictivos | OR de Firth no informativa (33,7; IC 1,27–894); en adultos no hay `children` para agrupar | Bloque social (splines, casos completos): χ²(4) = 13,86, p = 0,0077 con la categoría; χ²(3) = 6,18, p = 0,103 sin ella | EDA ajustado (OR y bloque social) | EDA |
| D06 | 2026-11-10 | Imputación múltiple (IMC; 10 imputaciones; Firth + Rubin) como análisis de asociación principal; casos completos y splines como sensibilidad | IMC ausente 15,8 % en stroke = 1 frente a 3,5 % en stroke = 0 | 4,25 % de casos incompletos; m ≥ % incompletos (White et al. 2011) | EDA ajustado (OR de casos completos y de IM) | EDA |
| D07 | 2026-11-10 | Preguntas 3–6: comparación pareada por pliegue externo sobre las mismas personas, IC t con corrección de Nadeau–Bengio; se añade la pregunta 4 | Prevalencias distintas por cohorte (4,9 / 5,8 / 8,2 %) | Nadeau y Bengio 2003 | Ninguno predictivo | `recipes.json` (`paired_comparisons`), módulo 1.2.0 |
| D08 | 2026-11-10 | Modelo nulo (prevalencia del entrenamiento) como referencia obligatoria, no elegible | Necesario para interpretar log-loss y Brier; previsto en la planificación y ausente de las recetas | Planificación, Fase 4, paso 16 | Ninguno predictivo | módulo 1.3.0, `recipes.json` |
| D09 | 2026-11-10 | Elastic net incluido como receta candidata (`l1_ratio` ∈ {0,25; 0,5; 0,75; 1}, C ∈ {0,01; 0,1; 1; 10}) | Prevista en la planificación; aporta parsimonia para la pregunta 7 (interpretabilidad); coste de cálculo bajo | 21 columnas tras codificar; 247 eventos en adultos | Ninguno predictivo | módulo 1.3.0, `recipes.json` |
| D10 | 2026-11-10 | SVM RBF descartado | Sin probabilidades nativas (Platt con validación cruzada propia) y la métrica principal es log-loss; menos interpretable; la planificación ya lo marcaba como opcional | Documentación de scikit-learn (`SVC(probability=True)`) | Ninguno predictivo | `recipes.json` (`excluded_models`) |
| D11 | 2026-11-10 | Umbrales ilustrativos fijos: 0,05 / 0,10 / 0,20; se informan todos; no se elige ninguno ni se optimiza; sin curva de decisión | El proyecto no define uso clínico; elegir umbral con el test externo sería fuga | Planificación, pasos 20 y «métricas obligatorias», en conflicto con el uso declarado | Ninguno predictivo | módulo 1.3.0, `recipes.json` (`threshold_policy`) |
| D12 | 2026-11-10 | Rejillas de hiperparámetros fijadas en el módulo (`HYPERPARAMETER_GRIDS`); `logistic_multiple` sin rejilla (C = 1) | La regla de selección exigía ajuste interno pero no definía las rejillas | — | Ninguno predictivo | módulo 1.3.0, `recipes.json` |
| D13 | 2026-11-12 | Fase 4 ejecutada con un modelo principal fijado de antemano (logística con splines y L2) y tres comparadores (elastic net, random forest, boosting), sin selección entre recetas por la regla de 1 EE | El notebook se construyó con la planificación («modelo principal: logística con splines y regularización») sin consultar `recipes.json` 1.3.0. Desviación de D03, D09 y D12; sustituida como análisis principal por D20 | Manifiesto `execution_manifest_modelado4.json` | Ejecución preliminar de la fase 4 con los mismos pliegues (ver D15) | `entrenamiento_modelos_TFM.ipynb` |
| D14 | 2026-11-12 | Nudos de los splines por cuantiles en la fase 4 (el módulo los coloca equiespaciados) | La glucosa es asimétrica: con nudos uniformes algunos tramos quedan casi vacíos | Distribución de `avg_glucose_level` en el EDA | Ninguno predictivo | `entrenamiento_modelos_TFM.ipynb` |
| D15 | 2026-11-12 | Rejillas propias de la fase 4, ampliadas tras una ejecución preliminar: boosting `learning_rate` 0,01 y `min_samples_leaf` 200; elastic net `l1_ratio` 0,1 | Óptimos internos en el borde de la rejilla | Hiperparámetros elegidos por pliegue en la ejecución preliminar | Ejecución preliminar completa con los mismos pliegues: se usaron los hiperparámetros internos; sus métricas externas también existían | `entrenamiento_modelos_TFM.ipynb` |
| D16 | 2026-11-23 | Se retira la curva de decisión de la fase 4 (incluida el 12-11, contraria a D11); el beneficio neto en los tres umbrales se conserva como lectura descriptiva | Alinear la fase 4 con D11 | `recipes.json` (`threshold_policy.decision_curve`) | Fases 4-5 completas | `entrenamiento_modelos_TFM.ipynb` |
| D17 | 2026-11-18 | Protocolo de robustez (pasos 1-3): cohortes `full` y `age40`, conjuntos `no_social`, `age_only` y `age_social`, indicador de IMC ausente; subgrupos por sexo, tramos de edad del EDA, hipertensión, cardiopatía e IMC ausente (mínimo 10 eventos para discriminación); bootstrap mixto (reajuste de hiperparámetros en logísticas, fijos en árboles); análisis de FN/FP en los tres umbrales | Fijado con el autor y guardado antes de ejecutar (`protocolo_robustez.json`) | Manifiesto `execution_manifest_robustez5.json` (`protocol.fixed_utc`) | Fase 4 completa | `robustez_modelo_TFM.ipynb` |
| D18 | 2026-11-18 | Pasos 4-5: permutación fuera de muestra (30 permutaciones; log loss principal; bloques social y clínico), SHAP fuera de muestra (LinearExplainer con masker independiente y fondo de 200; TreeExplainer), interacciones SHAP en RF y boosting (300 personas por pliegue); evidencia externa cualitativa (opción b). Desviación: SHAP intervencional sustituido por `tree_path_dependent` en árboles | El SHAP intervencional no cumplía la aditividad con `HistGradientBoostingClassifier` (shap 0.54.1) | Comprobación de aditividad en `paso4_shap_comprobaciones.csv` | Fase 4 y pasos 1-3 | `contraste_robustez_TFM.ipynb` |
| D19 | 2026-11-23 | Texto de `entrenamiento_modelos_TFM` alineado con D04 (n = 4.253, exclusión del id 56156, `EXPECTED_CATEGORIES` sin `Other`) y con D03 (log loss no es una desviación; AP pasa a ser sensibilidad respecto a la planificación anterior); rol de análisis secundario declarado | El texto procedía de una versión anterior a la exclusión y al protocolo | `execution_manifest_EDA3.json` y `manifest.json` con 4.253 adultos | Fases 4-5 completas | `entrenamiento_modelos_TFM.ipynb` |
| D20 | 2026-11-23 | Se ejecuta `recipes.json` 1.3.0 sin modificar en `protocolo_modelado_TFM.ipynb`, que pasa a ser el análisis principal de modelado; las fases 4-5 (D13-D18) quedan como análisis secundarios declarados | El protocolo se fijó antes de cualquier evaluación externa; registrar las fases 4-5 como enmiendas supondría enmiendas tras ver resultados | Revisión del 23-11 (comparación de `recipes.json` con el manifiesto de la fase 4) | Fases 4-5 completas; ninguno del protocolo | `protocolo_modelado_TFM.ipynb` |
| D21 | 2026-11-23 | P01 cerrado: `main_recipe` = `logistic_median`, el valor ya registrado en `recipes.json` | Elegir ahora la logística con splines estaría condicionado por haber visto que splines y lineal rinden igual en la fase 4; mantener el valor registrado es la opción con menos margen de decisión | `recipes.json` (`main_recipe`) | Fases 4-5 completas (AUROC 0,805 con splines frente a 0,810 con elastic net lineal) | `protocolo_modelado_TFM.ipynb` |
| D22 | 2026-11-23 | Interpretaciones de puntos no detallados por el protocolo: (1) EE de la regla = DE muestral (ddof = 1) de las 5 log-loss internas de la mejor receta / √5; (2) regla aplicada en cada pliegue externo y, para el modelo final, en toda la cohorte con los 5 pliegues externos como validación; (3) «hiperparámetros fijos» de `main_recipe` en las preguntas 3-6 = valores por defecto de la receta (C = 1), como hace `outer_fold_predictions` | Lectura más literal del texto y de las funciones registradas | Guardadas con hora en `protocolo_aplicado.json` antes de ajustar ningún modelo del protocolo | Fases 4-5 completas; ninguno del protocolo | `protocolo_modelado_TFM.ipynb` |
| D23 | 2026-11-23 | La pendiente de calibración agregada del modelo nulo se informa como no definida | Su predicción solo varía con la prevalencia de cada pliegue; `calibration_intercept_slope` del módulo solo la anula con predicción exactamente constante y devolvía −4,01, sin interpretación. No se modifica el módulo registrado | Tabla `rendimiento_agregado.csv` del protocolo | Primera ejecución del protocolo | `protocolo_modelado_TFM.ipynb` (presentación; no cambia ninguna otra cifra) |

Las entradas D13-D15, D17 y D18 se registraron a posteriori el 2026-11-23; la
fecha indica cuándo se tomó la decisión.

## Cierre del registro (2026-11-25)

**Decisiones pendientes.** Ninguna. La única cuestión abierta (P01, receta de referencia)
se cerró en D21, antes de ejecutar el protocolo.

**Enmiendas a la planificación.** `planificacion_TFM.ipynb` se conserva tal como se
fijó, sin reescribirlo. Las diferencias entre la planificación y el análisis realizado
quedan documentadas en las entradas D04, D05, D06 y D08-D23 de este registro y en la
memoria (apartado 3.1 y Anexo A). De los paquetes previstos en la planificación no se
usaron XGBoost, LightGBM, CatBoost, pingouin ni MAPIE: el *boosting* se implementó con
`HistGradientBoostingClassifier` de scikit-learn.

**Diagrama de flujo definitivo.**
`reports/cierre_fase6/cierre_tablas/diagrama_flujo.csv`: 5.110 registros → 4.254
adultos → 4.253 tras D04 → 4.248 en el modelo ajustado de asociación tras D05.

**Tablas con cifras anteriores a D04.** Se conservan sin modificar como registro de la
ejecución en que se generaron:

- `reports/audit_fase2/tables_audit2/12_population_flow.csv` (4.254 adultos): flujo de
  la auditoría, que es anterior a la exclusión del registro con `gender = Other`
  aplicada en el preprocesamiento (D04).
- `reports/preprocessing/preproc_tables/cohort_summary.csv` (5.110 / 4.254): versión
  anterior a D04. La vigente es `reports/preprocessing/tables/cohort_summary.csv`
  (5.109 / 4.253).

Las rutas de esta sección son relativas a `dataTFM/processed_dataTFM/`.
