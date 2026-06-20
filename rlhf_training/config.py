from dataclasses import dataclass


@dataclass
class RLHFDataConfig:
    dataset_name: str = "xinlai/Math-Step-DPO-10K"
    split: str = "train"
    max_train_samples: int = 0
    max_seq_length: int = 512
    seed: int = 3407
    cache_dir: str | None = None


@dataclass
class RLHFTrainConfig:
    model_path: str = "runs/sft/model_final.pt"
    out_dir: str = "runs/rlhf"
    seed: int = 3407
    max_steps: int = 0
    batch_size: int = 4
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-6
    min_lr_ratio: float = 0.1
    warmup_steps: int = 10
    weight_decay: float = 0.001
    grad_clip: float = 1.0
    beta: float = 0.05
    sft_loss_weight: float = 0.1
    logging_steps: int = 1
