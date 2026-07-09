# DSCNet — Segmentación de Vasculatura en Imágenes Médicas 3D

Implementación y optimización de **DSCNet (Dynamic Snake Convolution Network)** en PyTorch para la segmentación de estructuras tubulares (vasos sanguíneos) en volúmenes médicos 3D.

Trabajo de Fin de Grado — *"Implementación e Integración de DSCNet para la Segmentación de Vasculatura en Imágenes Médicas Tridimensionales"*.

📄 Memoria completa: [`Implementacion_Integracion_DSCNet_Segmentacion_Vasculatura_Imagenes_Medicas_Tridimensionales.pdf`](Implementacion_Integracion_DSCNet_Segmentacion_Vasculatura_Imagenes_Medicas_Tridimensionales.pdf)

## Descripción

DSCNet es una arquitectura tipo U-Net que sustituye/complementa las convoluciones estándar por **Dynamic Snake Convolutions (DSConv)**: convoluciones deformables que aprenden a desplazar su campo receptivo siguiendo la topología de estructuras alargadas y curvilíneas (vasos, nervios), manteniendo una restricción de continuidad tipo "serpiente" en vez de deformarse libremente como una deformable convolution estándar.

El repositorio original incluye implementaciones tanto en 2D (`DSCNet_2D_opensource`) como en 3D (`DSCNet_3D_opensource`). Este trabajo parte de la variante 3D y la reescribe/optimiza, integrándola además con el ecosistema [MONAI](https://monai.io/).

Este TFG se desarrolló en colaboración con la empresa **Vasomaly**, en el marco de **VasoSeg**, su sistema de segmentación vascular 3D de nivel productivo. DSCNet se integró como una arquitectura seleccionable más del pipeline (junto a variantes de U-Net ya existentes), cumpliendo los estándares de calidad del repositorio: tipado estático, docstrings, pruebas automatizadas de integración y configuración declarativa vía Hydra.

**Evaluación experimental** (validación cruzada 5-fold sobre un subconjunto de 254 casos, 180 entrenamiento / 74 test), comparando el DSC (Dice Score) medio en test:

| Arquitectura | Parámetros | DSC medio |
|---|---|---|
| U-Net grande (6 niveles) | 31.4M | 0.712 |
| U-Net pequeña (4 niveles) | 0.5M | 0.791 |
| **DSCNet** | 7.8M | **0.793** |

DSCNet alcanza un rendimiento equiparable al mejor modelo evaluado, con un número de parámetros intermedio, confirmando que la convolución serpentina no penaliza el resultado frente a las arquitecturas U-Net ya usadas en producción.

## Atribución

Este trabajo parte del método propuesto en:

> Qi, Y., He, Y., Qi, X., Zhang, Y., & Yang, G. (2023). *Dynamic Snake Convolution Based on Topological Geometric Constraints for Tubular Structure Segmentation*. ICCV 2023.

```bibtex
@InProceedings{Qi_2023_ICCV,
    author    = {Qi, Yaolei and He, Yuting and Qi, Xiaoming and Zhang, Yuan and Yang, Guanyu},
    title     = {Dynamic Snake Convolution Based on Topological Geometric Constraints for Tubular Structure Segmentation},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2023}
}
```

Repositorio de referencia (2D, PyTorch): [github.com/YaoleiQi/DSCNet](https://github.com/YaoleiQi/DSCNet) — publicado bajo licencia MIT (ver [`LICENSE`](LICENSE)).

## Qué se implementó/optimizó en este trabajo

### Corrección de errores del código de referencia original

Durante la reimplementación se identificaron y corrigieron tres errores en el código publicado por los autores originales de DSCNet:

1. **Inicialización incorrecta de los desplazamientos en el eje Z** (parámetro `morph=2`).
2. **El motor de convolución deformable ignoraba el parámetro `kernel_size`**, usando siempre un valor fijo en vez del configurado.
3. **Uso de `softmax` en la capa de salida**, incompatible con la etiquetación multi-label de VasoSeg (la capa final ahora devuelve logits crudos, combinables con funciones de pérdida como Dice + Focal + CLDice).

### Optimizaciones de rendimiento

1. **`F.grid_sample` nativo de PyTorch** en lugar de una rutina manual de interpolación trilineal de ~100 líneas — más rápido y numéricamente más estable.
2. **Precómputo y caché con *broadcasting*** de la cuadrícula de coordenadas normalizadas (y del motor de deformación `DCN`), evitando recrearla en cada forward pass.
3. **Eliminación de concatenaciones redundantes** en las *skip connections* del decodificador.
4. **Gradient checkpointing opcional** (`use_checkpointing`): reduce el consumo de VRAM en un **20.7%**, sin incremento apreciable del tiempo de entrenamiento por época.

### Integración productiva

Además de la arquitectura en sí, el trabajo incluyó tipado estático completo (compatible con `mypy`), docstrings en estilo Google, una suite de pruebas de integración, y un fichero de configuración [Hydra](https://hydra.cc/) que registra DSCNet como arquitectura seleccionable en la fábrica de modelos de VasoSeg — utilizable como *drop-in replacement* de las arquitecturas U-Net existentes sin modificar el resto del pipeline.

## Estructura del repositorio

```
├── dscnet/
│   ├── __init__.py  # Expone la clase DSCNet
│   ├── dscnet.py     # Arquitectura completa (encoder-decoder + bloques DCN)
│   └── dsconv.py      # Bloque de convolución estándar (Conv) y Dynamic Snake Convolution (DCN_Conv, DCN)
├── LICENSE
└── Implementacion_Integracion_DSCNet_Segmentacion_Vasculatura_Imagenes_Medicas_Tridimensionales.pdf
```

## Requisitos

```
torch
monai
```

## Uso

```python
from dscnet import DSCNet

model = DSCNet(input_channels=1, num_classes=4, kernel_size=9)
```

## Autor

Marcos Yordanov Marín
