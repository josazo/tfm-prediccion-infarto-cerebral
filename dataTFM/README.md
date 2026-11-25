# Datos

Este repositorio **no incluye** el conjunto de datos. Quien lo publicó en Kaggle indica que su origen es privado y que solo debe usarse con fines educativos, y no aclara si puede redistribuirse.

## Cómo obtenerlo

1. Descarga *Stroke Prediction Dataset* (fedesoriano) desde
   https://www.kaggle.com/datasets/fedesoriano stroke-prediction-dataset
2. Guarda el archivo como `stroke.csv` en esta carpeta.
3. Comprueba su huella SHA-256. Debe ser:

   `644d473b05d2797006bd94865e4f8bb057f0c721617911613c82c8fcfc707420`

   En Windows (PowerShell): `Get-FileHash .\stroke.csv -Algorithm SHA256`

Los cuadernos verifican esta huella y se detienen si no coincide: si Kaggle
publica otra versión del archivo, los resultados no se reproducirán.
