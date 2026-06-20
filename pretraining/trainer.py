import csv
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from .config import DataConfig, TrainConfig
from .data import ParquetTokenCacheBuilder, TokenShardDataLoader
from .model import GPT


def get_device() -> tuple[str, str]:
    if torch.cuda.is_available():
        return "cuda", "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", "mps"
    return "cpu", "cpu"


class PretrainingTrainer:
    def __init__(self, model: GPT, data_config: DataConfig, train_config: TrainConfig):
        self.model = model
        self.data_config = data_config
        self.train_config = train_config
        self.device, self.device_type = get_device()
        self.out_dir = Path(train_config.out_dir)

    def run(self) -> None:
        torch.manual_seed(self.train_config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.train_config.seed)
        torch.set_float32_matmul_precision("high")

        ParquetTokenCacheBuilder(self.data_config).build_if_needed()
        train_loader = self._create_loader("train")
        val_loader = self._create_loader("val")

        self.model.to(self.device)
        raw_model = self.model

        optimizer = raw_model.configure_optimizers(
            self.train_config.weight_decay,
            self.train_config.max_lr,
            self.device_type,
        )
        grad_accum_steps = self._grad_accum_steps()
        log_file, metrics_file = self._prepare_output_files()
        self._save_raw_model(raw_model)

        start_time = time.time()
        progress = self._create_progress_bar()

        for step in range(self.train_config.max_steps):
            last_step = step == self.train_config.max_steps - 1

            if step % self.train_config.eval_interval == 0 or last_step:
                progress.set_postfix(stage="val", step=step)
                val_loss = self._estimate_loss(val_loader)
                self._append_log(log_file, f"{step} val {val_loss:.4f}\n")
                self._append_metric(metrics_file, step, "val", val_loss, time.time() - start_time)

            progress.set_postfix(stage="train", step=step)
            train_loss = self._train_step(train_loader, optimizer, grad_accum_steps, step)
            lr = self._get_lr(step)
            self._append_log(log_file, f"{step} train {train_loss:.6f}\n")
            self._append_metric(metrics_file, step, "train", train_loss, time.time() - start_time)

            progress.update(1)
            progress.set_postfix(stage="train", loss=f"{train_loss:.4f}", lr=f"{lr:.2e}", step=step)

        progress.close()
        self._save_checkpoint(raw_model, optimizer, self.train_config.max_steps - 1, val_loss)

    def _create_loader(self, split: str) -> TokenShardDataLoader:
        return TokenShardDataLoader(
            self.data_config.cache_dir,
            self.train_config.batch_size,
            self.train_config.block_size,
            0,
            1,
            split,
        )

    def _prepare_output_files(self) -> tuple[Path, Path]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        log_file = self.out_dir / "log.txt"
        metrics_file = self.out_dir / "metrics.csv"
        log_file.write_text("", encoding="utf-8")
        with open(metrics_file, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(["step", "split", "loss", "elapsed_seconds"])
        return log_file, metrics_file

    def _create_progress_bar(self):
        from tqdm.auto import tqdm

        return tqdm(
            total=self.train_config.max_steps,
            desc="pretraining",
            unit="step",
            dynamic_ncols=True,
        )

    def _grad_accum_steps(self) -> int:
        tokens_per_micro_step = self.train_config.batch_size * self.train_config.block_size
        grad_accum_steps = self.train_config.total_batch_size // tokens_per_micro_step
        print(f"using device: {self.device}")
        print(f"total desired batch size: {self.train_config.total_batch_size}")
        print(f"=> gradient accumulation steps: {grad_accum_steps}")
        return grad_accum_steps

    def _autocast_context(self):
        if self.device_type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _estimate_loss(self, val_loader: TokenShardDataLoader) -> float:
        self.model.eval()
        val_loader.reset()
        loss_accum = 0.0
        with torch.no_grad():
            for _ in range(self.train_config.eval_steps):
                x, y = val_loader.next_batch()
                x, y = x.to(self.device), y.to(self.device)
                with self._autocast_context():
                    _, loss = self.model(x, y)
                loss_accum += loss.item()
        self.model.train()
        return loss_accum / self.train_config.eval_steps

    def _train_step(self, train_loader, optimizer, grad_accum_steps: int, step: int) -> float:
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0

        for _ in range(grad_accum_steps):
            x, y = train_loader.next_batch()
            x, y = x.to(self.device), y.to(self.device)
            with self._autocast_context():
                _, loss = self.model(x, y)
            loss = loss / grad_accum_steps
            loss_accum += loss.item()
            loss.backward()

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_config.grad_clip)
        lr = self._get_lr(step)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        optimizer.step()
        if self.device_type == "cuda":
            torch.cuda.synchronize()
        return loss_accum

    def _get_lr(self, step: int) -> float:
        max_lr = self.train_config.max_lr
        min_lr = max_lr * self.train_config.min_lr_ratio
        if step < self.train_config.warmup_steps:
            return max_lr * (step + 1) / self.train_config.warmup_steps
        decay_ratio = (step - self.train_config.warmup_steps) / max(1, self.train_config.max_steps - self.train_config.warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return min_lr + coeff * (max_lr - min_lr)

    def _save_checkpoint(self, raw_model: GPT, optimizer, step: int, val_loss: float) -> None:
        checkpoint = {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": raw_model.config_dict(),
            "step": step,
            "val_loss": val_loss,
        }
        model_path = self.out_dir / "model_final.pt"
        torch.save(checkpoint, model_path)
        print(f"saved final pretraining model to {model_path}")

    def _save_raw_model(self, raw_model: GPT) -> None:
        checkpoint = {
            "model": raw_model.state_dict(),
            "config": raw_model.config_dict(),
            "step": 0,
        }
        torch.save(checkpoint, self.out_dir / "raw_model.pt")

    @staticmethod
    def _append_log(log_file: Path, line: str) -> None:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(line)

    @staticmethod
    def _append_metric(metrics_file: Path, step: int, split: str, loss: float, elapsed_seconds: float) -> None:
        with open(metrics_file, "a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow([step, split, f"{loss:.6f}", f"{elapsed_seconds:.2f}"])
