# Detección Automática de Aeronaves en Imágenes Aéreas y Satelitales: YOLOv8m vs. Faster R-CNN + FPN

**Autor:** Rogelio Alberto Toro Lévano  
**Programa:** Máster Universitario en Inteligencia Artificial — Universidad Internacional de La Rioja (UNIR)  
**Año:** 2026

## Descripción del Repositorio (Anexo A)
Este repositorio contiene el cuaderno computacional (`Comparativa_YOLOv8_vs_FasterRCNN_DOTA.ipynb`) desarrollado para la validación experimental del Trabajo Fin de Máster (TFM). El pipeline implementa:

1. **Curado y teselado espacial:** Extracción de 273 escenas con 10.597 instancias de aeronaves del benchmark público **DOTAv1**, segmentadas mediante ventana deslizante a $1024 \times 1024$ píxeles con 20 % de solapamiento (3.194 recortes) y partición estratificada 80/20 (2.276 entrenamiento / 570 prueba).
2. **Arquitectura de una etapa (One-Stage):** Entrenamiento y evaluación de **YOLOv8m** ($mAP@0.5 = 97.01\%$, latencia $= 63.52\text{ ms/tile}$, $15.74\text{ FPS}$).
3. **Arquitectura de dos etapas (Two-Stage):** Entrenamiento y evaluación de **Faster R-CNN con ResNet-50 + FPN** ($mAP@0.5 = 94.26\%$, latencia $= 96.22\text{ ms/tile}$, $10.39\text{ FPS}$).

## Entorno de Ejecución
* **Hardware:** GPU NVIDIA Tesla T4 (16 GB VRAM) en Google Colaboratory.
* **Frameworks:** PyTorch, Ultralytics YOLOv8, TorchMetrics, OpenCV y PyCOCOTools.
