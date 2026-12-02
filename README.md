cat > README.md << 'MDEOF'
# Pre-entrega 1: Pipeline de entrenamiento, validación y clasificador base

# Arbol de estructura 
├── data/ # datasets (Iris se carga vía sklearn)
├── notebook/
│ ├── teoria_perceptron.ipynb # material teórico (perceptrón)
│ └── pipeline_base.ipynb # pipeline completo (entregable)
├── src/
│ └── pipeline_base.py # script ejecutable (entregable)
├── .gitignore
├── README.md
└── requirements.txt

## ⚙️ Configuración del Experimento
- **Versión de PyTorch:** `2.11.0+cpu`
- **Dispositivo utilizado:** `cpu`
- **Optimizador:** Adam
- **Learning Rate elegido:** `0.01`
- **Arquitectura:** MLP `4 -> 16 -> 16 -> 3` con activaciones `ReLU`.
- **Dataset:** Iris (4 features, 3 clases, split 80/20 estratificado)
- **Épocas:** 50
- **Semilla:** 42 (reproducibilidad)

## 📊 Resultados y Lectura de la Curva de Pérdida
- **Pérdida inicial (Época 1):** Train `1.0924` | Validación `1.0670`
- **Pérdida final (Época 50):** Train `0.0761` | Validación `0.1812`
- **Accuracy final en Validación:** `93.33%`


### Interpretación del experimento:
La pérdida (*loss*) descendió de manera consistente a lo largo de las 50 épocas tanto en el conjunto de entrenamiento como en el de validación. Ammbas curvas convergen de forma pareja sin que la pérdida de validación se dispare hacia arriba, lo que demuestra que el clasificador base aprende patrones generalizables y no presenta *over fitting* severo.

## ▶️ Ejecución

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Ejecutar el script
python src/pipeline_base.py

# 3. (Opcional) Abrir el notebook
jupyter notebook notebook/pipeline_base.ipynb

**## Datos tomados**
MLPClassifier(
  (net): Sequential(
    (0): Linear(in_features=4, out_features=16, bias=True)
    (1): ReLU()
    (2): Linear(in_features=16, out_features=16, bias=True)
    (3): ReLU()
    (4): Linear(in_features=16, out_features=3, bias=True)
  )
)
Época   1 | train_loss=1.0924 | val_loss=1.0670 | val_acc=0.4000
Época  10 | train_loss=0.7539 | val_loss=0.7342 | val_acc=0.7000
Época  20 | train_loss=0.3856 | val_loss=0.4173 | val_acc=0.8000
Época  30 | train_loss=0.2395 | val_loss=0.2848 | val_acc=0.8667
Época  40 | train_loss=0.1423 | val_loss=0.1812 | val_acc=0.9333
Época  50 | train_loss=0.0761 | val_loss=0.1060 | val_acc=0.9333

Resumen final
  Pérdida inicial (train): 1.0924
  Pérdida final   (train): 0.0761
  Pérdida final   (val):   0.1060
  Accuracy final  (val):   0.9333
  

