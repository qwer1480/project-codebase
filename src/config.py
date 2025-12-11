from dataclasses import dataclass

@dataclass
class Config:
    seed: int = 42
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 4096
    epochs: int = 30
    patience: int = 5
    hidden_dims: tuple = (128, 64)
    dropout: float = 0.2
    loss: str = "weighted_bce"   # one of: "weighted_bce", "focal"
    gamma: float = 2.0           # focal loss gamma
    calibrate: str | None = "platt"  # None, "platt", or "isotonic"
    precision_target: float = 0.90   # threshold tuning target on validation set
    train_frac: float = 0.7
    val_frac: float = 0.1           # test_frac implied as 1 - train - val
