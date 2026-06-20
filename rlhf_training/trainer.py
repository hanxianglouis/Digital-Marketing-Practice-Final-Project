from __future__ import annotations

import csv
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from pretraining.config import GPTConfig
from pretraining.model import GPT

from .config import RLHFDataConfig, RLHFTrainConfig
from .data import DPOCollator, create_dpo_dataset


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


def load_gpt_checkpoint(model_path: str, device: str) -> GPT:
    checkpoint = torch.load(model_path, map_location="cpu")
    config = GPTConfig(**checkpoint["config"])
    model = GPT(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    return model


def create_progress(total_steps: int):
    from tqdm.auto import tqdm

    return tqdm(total=total_steps, desc="rlhf", unit="step", dynamic_ncols=True)


def prepare_metrics_file(out_dir: Path) -> Path:
    metrics_path = out_dir / "metrics.csv"
    with open(metrics_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss", "chosen_reward", "rejected_reward", "accuracy", "learning_rate", "elapsed_seconds"])
    return metrics_path


def append_metric(
    metrics_path: Path,
    step: int,
    loss: float,
    chosen_reward: float,
    rejected_reward: float,
    accuracy: float,
    lr: float,
    elapsed_seconds: float,
) -> None:
    with open(metrics_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                step,
                f"{loss:.6f}",
                f"{chosen_reward:.6f}",
                f"{rejected_reward:.6f}",
                f"{accuracy:.6f}",
                f"{lr:.8f}",
                f"{elapsed_seconds:.2f}",
            ]
        )


def get_lr(step: int, config: RLHFTrainConfig, total_steps: int) -> float:
    min_lr = config.learning_rate * config.min_lr_ratio
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(1, config.warmup_steps)
    decay_ratio = (step - config.warmup_steps) / max(1, total_steps - config.warmup_steps)
    decay_ratio = min(max(decay_ratio, 0.0), 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (config.learning_rate - min_lr)


def resolve_total_steps(config: RLHFTrainConfig, dataloader: DataLoader) -> int:
    if config.max_steps and config.max_steps > 0:
        return config.max_steps
    return max(1, math.ceil(len(dataloader) / config.gradient_accumulation_steps))


def sequence_log_probs(model, input_ids: torch.Tensor, labels: torch.Tensor, device_type: str) -> torch.Tensor:
    with autocast_context(device_type):
        logits, _ = model(input_ids)
        log_probs = F.log_softmax(logits, dim=-1)

    safe_labels = labels.clamp_min(0)
    token_log_probs = torch.gather(log_probs, dim=2, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    mask = labels.ne(-100)
    token_log_probs = token_log_probs * mask
    lengths = mask.sum(dim=1).clamp_min(1)
    return token_log_probs.sum(dim=1) / lengths


def dpo_loss(policy_model, ref_model, batch: dict, config: RLHFTrainConfig, device: str, device_type: str) -> tuple[torch.Tensor, dict]:
    chosen_input_ids = batch["chosen_input_ids"].to(device)
    chosen_labels = batch["chosen_labels"].to(device)
    rejected_input_ids = batch["rejected_input_ids"].to(device)
    rejected_labels = batch["rejected_labels"].to(device)

    policy_chosen_logps = sequence_log_probs(policy_model, chosen_input_ids, chosen_labels, device_type)
    policy_rejected_logps = sequence_log_probs(policy_model, rejected_input_ids, rejected_labels, device_type)

    with torch.no_grad():
        ref_chosen_logps = sequence_log_probs(ref_model, chosen_input_ids, chosen_labels, device_type)
        ref_rejected_logps = sequence_log_probs(ref_model, rejected_input_ids, rejected_labels, device_type)

    policy_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = policy_logratios - ref_logratios
    dpo_losses = -F.logsigmoid(config.beta * logits)

    with autocast_context(device_type):
        _, chosen_sft_loss = policy_model(chosen_input_ids, chosen_labels)

    loss = dpo_losses.mean() + config.sft_loss_weight * chosen_sft_loss
    chosen_rewards = config.beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = config.beta * (policy_rejected_logps - ref_rejected_logps)
    stats = {
        "loss": float(loss.detach().item()),
        "chosen_reward": float(chosen_rewards.mean().detach().item()),
        "rejected_reward": float(rejected_rewards.mean().detach().item()),
        "accuracy": float((chosen_rewards > rejected_rewards).float().mean().detach().item()),
    }
    return loss, stats


def save_final_model(model: GPT, out_dir: Path, step: int, final_loss: float) -> None:
    checkpoint = {
        "model": model.state_dict(),
        "config": model.config_dict(),
        "step": step,
        "loss": final_loss,
    }
    model_path = out_dir / "model_final.pt"
    torch.save(checkpoint, model_path)
    print(f"saved final RLHF model to {model_path}", flush=True)


def train_rlhf(data_config: RLHFDataConfig, train_config: RLHFTrainConfig) -> None:
    torch.manual_seed(train_config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(train_config.seed)
    torch.set_float32_matmul_precision("high")

    out_dir = Path(train_config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = prepare_metrics_file(out_dir)

    dataset, pad_token_id = create_dpo_dataset(data_config)
    dataloader = DataLoader(
        dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        collate_fn=DPOCollator(pad_token_id=pad_token_id),
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    device, device_type = get_device()
    policy_model = load_gpt_checkpoint(train_config.model_path, device)
    ref_model = load_gpt_checkpoint(train_config.model_path, device)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    optimizer = policy_model.configure_optimizers(
        weight_decay=train_config.weight_decay,
        learning_rate=train_config.learning_rate,
        device_type=device_type,
        verbose=True,
    )

    total_steps = resolve_total_steps(train_config, dataloader)
    print(f"RLHF dataset size: {len(dataset)} preference pairs", flush=True)
    print(f"RLHF total optimizer steps: {total_steps}", flush=True)
    progress = create_progress(total_steps)
    start_time = time.time()
    final_loss = float("nan")
    data_iter = iter(dataloader)

    for step in range(total_steps):
        policy_model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = torch.tensor(0.0, device=device)
        stat_accum = {"loss": 0.0, "chosen_reward": 0.0, "rejected_reward": 0.0, "accuracy": 0.0}

        for _ in range(train_config.gradient_accumulation_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            loss, stats = dpo_loss(policy_model, ref_model, batch, train_config, device, device_type)
            scaled_loss = loss / train_config.gradient_accumulation_steps
            loss_accum += scaled_loss.detach()
            scaled_loss.backward()
            for key in stat_accum:
                stat_accum[key] += stats[key] / train_config.gradient_accumulation_steps

        torch.nn.utils.clip_grad_norm_(policy_model.parameters(), train_config.grad_clip)
        lr = get_lr(step, train_config, total_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()

        if device_type == "cuda":
            torch.cuda.synchronize()

        final_loss = float(loss_accum.item())
        if step % train_config.logging_steps == 0 or step == total_steps - 1:
            append_metric(
                metrics_path,
                step,
                final_loss,
                stat_accum["chosen_reward"],
                stat_accum["rejected_reward"],
                stat_accum["accuracy"],
                lr,
                time.time() - start_time,
            )
            progress.update(1)
            progress.set_postfix(loss=f"{final_loss:.6f}", acc=f"{stat_accum['accuracy']:.3f}", lr=f"{lr:.2e}", step=step)
            progress.refresh()

    progress.close()
    save_final_model(policy_model, out_dir, total_steps - 1, final_loss)
