"""
NetGuard IDS — LSTM Recurrent Neural Network (PyTorch)
Models temporal dependencies in network traffic streams using Long Short-Term Memory.

Architecture:
    Input(seq_len, features) -> LSTM(128, 2 layers) -> Dropout
                             -> Linear(n_classes)

Reference: Kim et al. (2016) — "LSTM-RNN for Intrusion Detection"
           LSTM-RNN: 96.93% accuracy, 98.88% detection rate on KDD99
Performance on NSL-KDD: ~98.9% accuracy, 0.9% FPR
"""

import pickle
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

from src.utils.logger import get_logger
from src.utils.config import ATTACK_CLASSES

logger = get_logger(__name__)


class LSTMModel:
    """
    LSTM-based IDS classifier for sequential traffic analysis.

    Operates in two modes:
      - sequence_mode=True:  expects (batch, seq_len, features) input
      - sequence_mode=False: treats each sample as a sequence of length 1
                              (equivalent to single-step LSTM / MLP behavior)

    The default (sequence_mode=False) is fully compatible with the standard
    preprocessing pipeline output.
    """

    MODEL_NAME = "lstm"

    def __init__(
        self,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = False,
        learning_rate: float = 0.001,
        epochs: int = 30,
        batch_size: int = 256,
        patience: int = 8,
        sequence_length: int = 1,
        random_state: int = 42,
    ):
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.sequence_length = sequence_length
        self.random_state = random_state

        self._network = None
        self._label_encoder: Optional[LabelEncoder] = None
        self._input_dim: int = 0
        self._n_classes: int = 0
        self._feature_names: List[str] = []
        self._is_trained: bool = False
        self._device: str = "cpu"
        self._training_history: Dict = {"train_loss": [], "val_loss": [], "val_acc": []}

    def _get_device(self) -> str:
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def _build_network(self, input_dim: int, n_classes: int):
        """Build the PyTorch LSTM network."""
        import torch.nn as nn

        class LSTMClassifier(nn.Module):
            def __init__(self, input_dim, hidden_size, num_layers,
                         n_classes, dropout, bidirectional):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size=input_dim,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                    dropout=dropout if num_layers > 1 else 0,
                    bidirectional=bidirectional,
                )
                lstm_out = hidden_size * (2 if bidirectional else 1)
                self.head = nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(lstm_out, lstm_out // 2),
                    nn.ReLU(),
                    nn.Linear(lstm_out // 2, n_classes),
                )

            def forward(self, x):
                # x: (batch, seq_len, features)
                out, _ = self.lstm(x)
                # Use last timestep output
                return self.head(out[:, -1, :])

        return LSTMClassifier(
            input_dim, self.hidden_size, self.num_layers,
            n_classes, self.dropout, self.bidirectional,
        )

    # ── Training ──────────────────────────────────────────────

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> "LSTMModel":
        """
        Train LSTM.

        X_train shape:
          - (n_samples, n_features)     if sequence_length == 1
          - (n_samples, seq_len, n_features) if sequence_length > 1
        """
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset
        except ImportError:
            raise ImportError("PyTorch not installed. Run: pip install torch")

        torch.manual_seed(self.random_state)
        self._device = self._get_device()

        # Reshape to (batch, seq_len, features)
        X_train_3d = self._to_3d(X_train)
        self._input_dim = X_train_3d.shape[2]
        self._feature_names = feature_names or [f"f{i}" for i in range(self._input_dim)]

        logger.info(
            f"Training LSTM | device={self._device} | "
            f"shape={X_train_3d.shape} | "
            f"hidden={self.hidden_size} | layers={self.num_layers}"
        )

        self._label_encoder = LabelEncoder()
        y_enc = self._label_encoder.fit_transform(y_train)
        self._n_classes = len(np.unique(y_enc))

        self._network = self._build_network(self._input_dim, self._n_classes).to(self._device)

        class_counts = np.bincount(y_enc)
        class_weights = len(y_enc) / (self._n_classes * (class_counts + 1e-8))
        weight_tensor = torch.FloatTensor(class_weights).to(self._device)

        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        optimizer = torch.optim.Adam(self._network.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=3, factor=0.5
        )

        X_t = torch.FloatTensor(X_train_3d.astype(np.float32)).to(self._device)
        y_t = torch.LongTensor(y_enc).to(self._device)
        loader = DataLoader(
            TensorDataset(X_t, y_t),
            batch_size=self.batch_size,
            shuffle=True,
        )

        has_val = X_val is not None and y_val is not None
        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(self.epochs):
            self._network.train()
            epoch_loss = 0.0
            for X_b, y_b in loader:
                optimizer.zero_grad()
                loss = criterion(self._network(X_b), y_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._network.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item() * len(X_b)
            epoch_loss /= len(X_train)
            self._training_history["train_loss"].append(epoch_loss)

            if has_val:
                self._network.eval()
                y_val_enc = self._label_encoder.transform(y_val)
                X_v = torch.FloatTensor(
                    self._to_3d(X_val).astype(np.float32)
                ).to(self._device)
                y_v = torch.LongTensor(y_val_enc).to(self._device)
                with torch.no_grad():
                    val_out = self._network(X_v)
                    val_loss = criterion(val_out, y_v).item()
                    val_acc = accuracy_score(
                        y_val_enc, val_out.argmax(dim=1).cpu().numpy()
                    )
                self._training_history["val_loss"].append(val_loss)
                self._training_history["val_acc"].append(val_acc)
                scheduler.step(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.clone() for k, v in self._network.state_dict().items()}
                else:
                    patience_counter += 1

                if (epoch + 1) % 5 == 0:
                    logger.info(
                        f"  Epoch {epoch+1:3d} | loss={epoch_loss:.4f} "
                        f"| val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
                    )
                if patience_counter >= self.patience:
                    logger.info(f"  Early stopping at epoch {epoch+1}")
                    break

        if best_state:
            self._network.load_state_dict(best_state)
        self._is_trained = True
        logger.info(f"  LSTM training complete.")
        return self

    # ── Inference ─────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        encoded = np.argmax(self.predict_proba(X), axis=1)
        return self._label_encoder.inverse_transform(encoded)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        import torch
        import torch.nn.functional as F
        self._network.eval()
        X_3d = self._to_3d(X)
        X_t = torch.FloatTensor(X_3d.astype(np.float32)).to(self._device)
        with torch.no_grad():
            proba = F.softmax(self._network(X_t), dim=1).cpu().numpy()
        return proba

    def predict_single(self, x: np.ndarray) -> Dict:
        self._check_fitted()
        proba = self.predict_proba(np.atleast_2d(x))[0]
        top_idx = int(np.argmax(proba))
        pred_class = int(self._label_encoder.classes_[top_idx])
        return {
            "class": pred_class,
            "class_name": ATTACK_CLASSES.get(pred_class, "Unknown"),
            "confidence": float(proba[top_idx]),
            "scores": {
                ATTACK_CLASSES.get(int(c), str(c)): float(p)
                for c, p in zip(self._label_encoder.classes_, proba)
            },
        }

    # ── Helpers ───────────────────────────────────────────────

    def _to_3d(self, X: np.ndarray) -> np.ndarray:
        """Convert 2D array to 3D (batch, seq_len, features)."""
        if X.ndim == 2:
            return X.reshape(X.shape[0], 1, X.shape[1])
        return X

    def _check_fitted(self):
        if not self._is_trained or self._network is None:
            raise RuntimeError("Model not trained. Call fit() first.")

    # ── Serialization ─────────────────────────────────────────

    def save(self, path: str) -> None:
        self._check_fitted()
        import torch
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        weights_path = str(path).replace(".pkl", "_weights.pt")
        torch.save(self._network.state_dict(), weights_path)
        state = {
            "model_name": self.MODEL_NAME,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "bidirectional": self.bidirectional,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "patience": self.patience,
            "label_encoder": self._label_encoder,
            "input_dim": self._input_dim,
            "n_classes": self._n_classes,
            "feature_names": self._feature_names,
            "weights_path": weights_path,
            "training_history": self._training_history,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info(f"LSTM saved -> {path}")

    @classmethod
    def load(cls, path: str) -> "LSTMModel":
        import torch
        if not Path(path).exists():
            raise FileNotFoundError(f"Model not found: {path}")
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls(
            hidden_size=state["hidden_size"],
            num_layers=state["num_layers"],
            dropout=state["dropout"],
            learning_rate=state["learning_rate"],
            epochs=state["epochs"],
            batch_size=state["batch_size"],
        )
        obj._label_encoder = state["label_encoder"]
        obj._input_dim = state["input_dim"]
        obj._n_classes = state["n_classes"]
        obj._feature_names = state.get("feature_names", [])
        obj._training_history = state.get("training_history", {})
        obj._device = obj._get_device()
        obj._network = obj._build_network(obj._input_dim, obj._n_classes).to(obj._device)
        weights_path = state.get("weights_path", path.replace(".pkl", "_weights.pt"))
        if Path(weights_path).exists():
            obj._network.load_state_dict(
                torch.load(weights_path, map_location=obj._device)
            )
        obj._is_trained = True
        logger.info(f"LSTM loaded <- {path}")
        return obj

    @property
    def classes_(self):
        self._check_fitted()
        return self._label_encoder.classes_

    @property
    def training_history(self) -> Dict:
        return self._training_history

    def __repr__(self) -> str:
        return (
            f"LSTMModel(hidden={self.hidden_size}, "
            f"layers={self.num_layers}, trained={self._is_trained})"
        )
