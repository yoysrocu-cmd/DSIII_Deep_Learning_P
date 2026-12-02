##cat > src/pipeline_base.py << 'PYEOF'
"""
Pre-entrega 1 - Pipeline base de entrenamiento y validación
Curso: Data Science III - NLP & Deep Learning

Dataset: Iris (4 features, 3 clases)
Arquitectura: MLP 4 -> 16 -> 16 -> 3 con ReLU
Optimizador: Adam, lr=0.01
"""

import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 1. Reproducibilidad y dispositivo (cubre 15% "configuración del dispositivo")
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = get_device()
print(f"[INFO] PyTorch version: {torch.__version__}")
print(f"[INFO] Dispositivo en uso: {DEVICE}")


# ---------------------------------------------------------------------------
# 2. Carga y preparación del dataset
# ---------------------------------------------------------------------------
def load_data():
    iris = load_iris()
    X = iris.data.astype(np.float32)
    y = iris.target.astype(np.int64)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)

    # ---- Tensores al dispositivo (evita mezclar CPU/GPU) ----
    X_tr = torch.from_numpy(X_tr).to(DEVICE)
    y_tr = torch.from_numpy(y_tr).to(DEVICE)
    X_val = torch.from_numpy(X_val).to(DEVICE)
    y_val = torch.from_numpy(y_val).to(DEVICE)

    return X_tr, y_tr, X_val, y_val


# ---------------------------------------------------------------------------
# 3. Arquitectura base (cubre 15% "arquitectura base")
# ---------------------------------------------------------------------------
class MLPClassifier(nn.Module):
    def __init__(self, n_features: int = 4, n_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# 4. Loop de entrenamiento + validación
#    (cubre 35% "autograd+Adam" y 10% "validación")
# ---------------------------------------------------------------------------
def train_model(model, X_tr, y_tr, X_val, y_val,
                epochs: int = 50, lr: float = 0.01):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        # ---- Entrenamiento ----
        model.train()
        optimizer.zero_grad()             # ← EVITA acumulación de gradientes
        logits = model(X_tr)
        loss = criterion(logits, y_tr)
        loss.backward()                   # ← torch.autograd
        optimizer.step()

        # ---- Validación (datos no vistos) ----
        model.eval()
        with torch.no_grad():
            v_logits = model(X_val)
            v_loss = criterion(v_logits, y_val)
            v_acc = (v_logits.argmax(1) == y_val).float().mean().item()

        history["train_loss"].append(loss.item())
        history["val_loss"].append(v_loss.item())
        history["val_acc"].append(v_acc)

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Época {epoch:3d} | "
                f"train_loss={loss.item():.4f} | "
                f"val_loss={v_loss.item():.4f} | "
                f"val_acc={v_acc:.4f}"
            )

    return history


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main():
    X_tr, y_tr, X_val, y_val = load_data()
    model = MLPClassifier().to(DEVICE)
    print(model)

    history = train_model(model, X_tr, y_tr, X_val, y_val,
                          epochs=50, lr=0.01)

    print("\nResumen final")
    print(f"  Pérdida inicial (train): {history['train_loss'][0]:.4f}")
    print(f"  Pérdida final   (train): {history['train_loss'][-1]:.4f}")
    print(f"  Pérdida final   (val):   {history['val_loss'][-1]:.4f}")
    print(f"  Accuracy final  (val):   {history['val_acc'][-1]:.4f}")


if __name__ == "__main__":
    main()
##PYEOF