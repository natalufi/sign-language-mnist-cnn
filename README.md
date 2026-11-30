# Sign Language MNIST con Redes Neuronales Convolucionales (CNN)

Proyecto de Deep Learning en PyTorch para la clasificación de lenguaje de señas utilizando el conjunto de datos **Sign Language MNIST**. Incluye la aplicación y visualización de técnicas de aumento de datos (*Data Augmentation*), análisis matemático de dimensiones de capas convolucionales y entrenamiento con validación.

---

## 1. Descripción del Problema

El conjunto de datos contiene representaciones de gestos manuales del alfabeto de lengua de señas estadounidense (ASL) en formato CSV, donde cada fila corresponde a una imagen en escala de grises de 28x28 píxeles (784 columnas de píxeles y 1 columna de etiqueta).

* **Formato de entrada:** Matrices numéricas de 28x28 píxeles en escala de grises (1 canal).
* **Clases:** 24 clases correspondientes a las letras del alfabeto (excluyendo J y Z por requerir movimiento gestual).

---

## 2. Metodología e Implementación

### Parte 1: Carga y Transformaciones de Imágenes
1. **Reconstrucción espacial:** Lectura del archivo CSV con Pandas y reformateo de los vectores planos de 784 píxeles a tensores tridimensionales de tamaño `(1, 28, 28)`.
2. **Data Augmentation:** Aplicación de 6 técnicas de transformación sobre una muestra con visualización comparativa en Matplotlib:
   * Rotación aleatoria (`RandomRotation`)
   * Traslación espacial (`RandomAffine`)
   * Escalado / Zoom (`RandomAffine`)
   * Inversión cromática (`RandomInvert`)
   * Adición de ruido gaussiano (`torch.randn_like`)
   * Recortes aleatorios con relleno (`RandomCrop`)

### Parte 2: Exploración de Parámetros Convolucionales
Análisis del impacto en las dimensiones espaciales de salida mediante la fórmula:
$$\text{Salida} = \left\lfloor \frac{W - K + 2P}{S} \right\rfloor + 1$$
* Evaluación de variaciones en **Padding** ($P=0$ vs. $P=1$), **Stride** ($S=1$ vs. $S=2$), **Kernel Size** ($K=3$ vs. $K=5$) y **Pooling** ($2\times 2$ vs. $4\times 4$).

### Parte 3: Arquitectura de la CNN
* **Capa Convolucional 1:** Entrada de 1 canal a 32 filtros ($3\times 3$, padding 1) + ReLU + MaxPool2d ($2\times 2$). Salida: 32x14x14.
* **Capa Convolucional 2:** 32 canales a 64 filtros ($3\times 3$, padding 1) + ReLU + MaxPool2d ($2\times 2$). Salida: 64x7x7.
* **Aplanado (*Flatten*):** Vector de 3,136 características.
* **Capa Densa (FC1):** 3,136 a 128 neuronas + ReLU + Dropout (0.25).
* **Capa de Salida:** 128 a 26 neuronas de clasificación lineal.

---

## 3. Configuración y Entrenamiento

* **División de datos:** 80% entrenamiento, 20% validación (estratificada).
* **DataLoader:** Lotes de tamaño 32 (`batch_size=32`) con 2 trabajadores (`num_workers=2`).
* **Función de Pérdida:** `CrossEntropyLoss`.
* **Optimizador:** `Adam` con `learning_rate = 0.001` y regularización `weight_decay = 1e-4`.
* **Épocas:** 5 épocas completas, monitoreando la pérdida (*Loss*) y precisión (*Accuracy*) en cada época para prevenir sobreajuste.

---

## 4. Estructura del Repositorio

* `solucion_sign_mnist.ipynb`: Cuaderno Jupyter con la carga de datos, transformaciones visuales, diseño de la red, entrenamiento y gráficas de aprendizaje.
* `README.md`: Documentación técnica del proyecto.

---

## 5. Requisitos de Ejecución

* Python 3.8+
* PyTorch
* torchvision
* pandas
* numpy
* matplotlib
* scikit-learn
