import argparse

from sft_training.config import SFTDataConfig, SFTTrainConfig
from sft_training.trainer import train_sft


def parse_args():
    parser = argparse.ArgumentParser(description="Supervised fine-tuning for the locally pretrained GPT model.")
    parser.add_argument("--model-path", default="runs/pretrain/model_final.pt")
    parser.add_argument("--out-dir", default="runs/sft")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--chat-percentage", type=float, default=0.25)
    parser.add_argument("--hf-endpoint", default="https://hf-mirror.com")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_config = SFTDataConfig(
        chat_percentage=args.chat_percentage,
        max_train_samples=args.max_train_samples,
        max_seq_length=args.max_seq_length,
        cache_dir=args.cache_dir,
    )
    train_config = SFTTrainConfig(
        model_path=args.model_path,
        out_dir=args.out_dir,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        logging_steps=args.logging_steps,
        hf_endpoint=args.hf_endpoint,
    )
    train_sft(data_config, train_config)


if __name__ == "__main__":
    main()
