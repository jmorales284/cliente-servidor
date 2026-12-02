# Entrenamiento distribuido de redes neuronales: de particiones a un *Parameter Server* por sockets

Tres etapas de un mismo trabajo. Cada una distribuye más el entrenamiento de una red neuronal que la anterior: primero en un solo proceso, después en varios procesos y al final en varias máquinas comunicadas por **sockets TCP**.

| Carpeta | Enfoque | Datos | Tecnologías |
|---|---|---|---|
| [`Separar-particiones/`](Separar-particiones) | Red neuronal escrita desde cero con NumPy. Los datos se parten en *k* particiones y se comparan dos estrategias: promediar los modelos al final o promediarlos en cada época | MNIST | NumPy, Matplotlib |
| [`paralelo/`](paralelo) | Las mismas particiones, pero cada una se entrena en un **proceso** distinto | MNIST | `multiprocessing` |
| [`Distribuido/`](Distribuido) | **Parameter Server** y *workers* en máquinas distintas que se comunican por **sockets TCP** | CIFAR-10 (CNN) | PyTorch, `socket`, `psutil` |

## Arquitectura del *Parameter Server*

```
              ┌──────────── Parameter Server (:5000) ────────────┐
              │ modelo global · agrega gradientes ponderados     │
              │ por tamaño de lote · aplica el paso del optimizer │
              └───────▲───────────────▲───────────────▲──────────┘
       gradientes │   │ pesos    │    │          │    │
              ┌───┴───┴──┐   ┌───┴────┴─┐   ┌────┴────┴┐
              │ worker 0 │   │ worker 1 │   │ worker N │   (cada uno con su
              └──────────┘   └──────────┘   └──────────┘    fragmento del dataset)
```

- **Protocolo propio sobre TCP:** cada mensaje lleva un prefijo de 8 bytes con su longitud (`struct "!Q"`) y después el objeto serializado. Así los mensajes se separan bien aunque TCP los fragmente.
- **Entrenamiento síncrono:** el servidor espera los gradientes de todos los *workers*, los promedia ponderando por tamaño de lote y devuelve los pesos nuevos.
- **Resincronización:** si un *worker* se queda atrás de la iteración global, el servidor le envía `resync` con el estado actual.
- **Métricas:** precisión, pérdida, tiempo por época y uso de RAM (`psutil`), con gráficas en `plots/`.

## Cómo ejecutar el modo distribuido

```bash
pip install torch torchvision matplotlib psutil

# Máquina servidor
python Distribuido/parameter_server.py --num-workers 2 --epochs 5 --port 5000

# Cada worker (rank 0..N-1), en la misma u otras máquinas de la red
python Distribuido/worker.py --server-host <ip_servidor> --server-port 5000 --rank 0 --world-size 2
python Distribuido/worker.py --server-host <ip_servidor> --server-port 5000 --rank 1 --world-size 2
```

> ⚠️ Los mensajes se serializan con `pickle`, así que solo es seguro en una red de confianza (laboratorio). En producción se usaría un formato sin ejecución de código, como Protocol Buffers o `safetensors`, sobre un canal autenticado y con TLS.

## Conceptos aplicados

Sistemas distribuidos · sockets TCP y diseño de protocolos · sincronización · paralelismo de datos · redes neuronales (MLP y CNN)
