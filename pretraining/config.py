from dataclasses import dataclass


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768


@dataclass
class DataConfig:
    parquet_path: str = "raw_data/000_00000.parquet"
    cache_dir: str = "data/pretrain_tokens"
    tokenizer_name: str = "gpt2"
    text_column: str = "text"
    train_split: float = 0.99
    shard_size: int = 10_000_000
    parquet_batch_size: int = 1024
    rebuild_cache: bool = False


@dataclass
class TrainConfig:
    out_dir: str = "runs/pretrain"
    seed: int = 1337
    total_batch_size: int = 16 * 1024
    batch_size: int = 16
    block_size: int = 1024
    max_steps: int = 1000
    warmup_steps: int = 100
    max_lr: float = 6e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_steps: int = 20
    pretrained_model_type: str = "gpt2"
