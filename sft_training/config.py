from dataclasses import dataclass


@dataclass
class SFTDataConfig:
    reasoning_dataset: str = "unsloth/OpenMathReasoning-mini"
    reasoning_split: str = "cot"
    chat_dataset: str = "mlabonne/FineTome-100k"
    chat_split: str = "train"
    chat_percentage: float = 0.25
    max_train_samples: int = 0
    max_seq_length: int = 512
    seed: int = 3407
    cache_dir: str | None = None


@dataclass
class SFTTrainConfig:
    model_path: str = "runs/pretrain/model_final.pt"
    out_dir: str = "runs/sft"
    seed: int = 3407
    max_steps: int = 0
    batch_size: int = 8
    gradient_accumulation_steps: int = 2
    learning_rate: float = 5e-5
    min_lr_ratio: float = 0.1
    warmup_steps: int = 10
    weight_decay: float = 0.001
    grad_clip: float = 1.0
    logging_steps: int = 1
    hf_endpoint: str | None = "https://hf-mirror.com"
