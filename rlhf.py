import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import argparse

from rlhf_training.config import RLHFDataConfig, RLHFTrainConfig
from rlhf_training.trainer import train_rlhf


def parse_args():
    parser = argparse.ArgumentParser(description="Preference optimization for the locally SFT model.")
    parser.add_argument("--model-path", default="runs/sft/model_final.pt")
    parser.add_argument("--out-dir", default="runs/rlhf")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--dataset-name", default="xinlai/Math-Step-DPO-10K")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-6)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--sft-loss-weight", type=float, default=0.1)
    parser.add_argument("--logging-steps", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_config = RLHFDataConfig(
        dataset_name=args.dataset_name,
        split=args.split,
        max_train_samples=args.max_train_samples,
        max_seq_length=args.max_seq_length,
        cache_dir=args.cache_dir,
    )
    train_config = RLHFTrainConfig(
        model_path=args.model_path,
        out_dir=args.out_dir,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        beta=args.beta,
        sft_loss_weight=args.sft_loss_weight,
        logging_steps=args.logging_steps,
    )
    train_rlhf(data_config, train_config)


if __name__ == "__main__":
    main()
