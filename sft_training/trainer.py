from __future__ import annotations

import csv
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pretraining.config import GPTConfig
from pretraining.model import GPT

from .config import SFTDataConfig, SFTTrainConfig
from .data import SFTCollator, create_sft_dataset


def configure_huggingface_endpoint(config: SFTTrainConfig) -> None:
    if config.hf_endpoint:
        os.environ["HF_ENDPOINT"] = config.hf_endpoint


def get_device() -> tuple[str, str]:
    if torch.cuda.is_available():
        return "cuda", "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", "mps"
    return "cpu", "cpu"


def autocast_context(device_type: str):
    if device_type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def load_pretrained_gpt(model_path: str, device: str) -> GPT:
    checkpoint = torch.load(model_path, map_location="cpu")
    config = GPTConfig(**checkpoint["config"])
    model = GPT(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    return model


def create_progress(total_steps: int):
    from tqdm.auto import tqdm

    return tqdm(total=total_steps, desc="sft", unit="step", dynamic_ncols=True)


def update_progress(progress, step: int, loss: float, lr: float) -> None:
    progress.update(1)
    progress.set_postfix(loss=f"{loss:.6f}", lr=f"{lr:.2e}", step=step)
    progress.refresh()


def close_progress(progress) -> None:
    progress.close()


def prepare_metrics_file(out_dir: Path) -> Path:
    metrics_path = out_dir / "metrics.csv"
    with open(metrics_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss", "learning_rate", "elapsed_seconds"])
    return metrics_path


def append_metric(metrics_path: Path, step: int, loss: float, lr: float, elapsed_seconds: float) -> None:
    with open(metrics_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([step, f"{loss:.6f}", f"{lr:.8f}", f"{elapsed_seconds:.2f}"])


def get_lr(step: int, config: SFTTrainConfig, total_steps: int) -> float:
    min_lr = config.learning_rate * config.min_lr_ratio
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(1, config.warmup_steps)
    decay_ratio = (step - config.warmup_steps) / max(1, total_steps - config.warmup_steps)
    decay_ratio = min(max(decay_ratio, 0.0), 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (config.learning_rate - min_lr)


def resolve_total_steps(config: SFTTrainConfig, dataloader: DataLoader) -> int:
    if config.max_steps and config.max_steps > 0:
        return config.max_steps
    micro_steps_per_epoch = len(dataloader)
    return max(1, math.ceil(micro_steps_per_epoch / config.gradient_accumulation_steps))


def save_final_model(model: GPT, out_dir: Path, step: int, final_loss: float) -> None:
    checkpoint = {
        "model": model.state_dict(),
        "config": model.config_dict(),
        "step": step,
        "loss": final_loss,
    }
    model_path = out_dir / "model_final.pt"
    torch.save(checkpoint, model_path)
    print(f"saved final SFT model to {model_path}", flush=True)


def train_sft(data_config: SFTDataConfig, train_config: SFTTrainConfig) -> None:
    configure_huggingface_endpoint(train_config)
    torch.manual_seed(train_config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(train_config.seed)
    torch.set_float32_matmul_precision("high")

    out_dir = Path(train_config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = prepare_metrics_file(out_dir)

    dataset, pad_token_id = create_sft_dataset(data_config)
    dataloader = DataLoader(
        dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        collate_fn=SFTCollator(pad_token_id=pad_token_id),
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    device, device_type = get_device()
    model = load_pretrained_gpt(train_config.model_path, device)
    optimizer = model.configure_optimizers(
        weight_decay=train_config.weight_decay,
        learning_rate=train_config.learning_rate,
        device_type=device_type,
        verbose=True,
    )

    total_steps = resolve_total_steps(train_config, dataloader)
    print(f"SFT dataset size: {len(dataset)} examples", flush=True)
    print(f"SFT total optimizer steps: {total_steps}", flush=True)
    progress = create_progress(total_steps)
    start_time = time.time()
    final_loss = float("nan")
    data_iter = iter(dataloader)

    for step in range(total_steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = torch.tensor(0.0, device=device)

        for _ in range(train_config.gradient_accumulation_steps):
            try:
                input_ids, labels = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                input_ids, labels = next(data_iter)

            input_ids = input_ids.to(device)
            labels = labels.to(device)
            with autocast_context(device_type):
                _, loss = model(input_ids, labels)
            loss = loss / train_config.gradient_accumulation_steps
            loss_accum += loss.detach()
            loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
        lr = get_lr(step, train_config, total_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()

        if device_type == "cuda":
            torch.cuda.synchronize()

        final_loss = float(loss_accum.item())
        if step % train_config.logging_steps == 0 or step == train_config.max_steps - 1:
            append_metric(metrics_path, step, final_loss, lr, time.time() - start_time)
            update_progress(progress, step, final_loss, lr)

    close_progress(progress)
    save_final_model(model, out_dir, total_steps - 1, final_loss)
