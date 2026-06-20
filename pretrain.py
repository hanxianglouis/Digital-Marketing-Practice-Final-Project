import argparse

from pretraining.config import DataConfig, GPTConfig, TrainConfig
from pretraining.model import GPT
from pretraining.trainer import PretrainingTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Pretrain a GPT-2 style language model.")
    parser.add_argument("--parquet-path", default="raw_data/000_00000.parquet")
    parser.add_argument("--cache-dir", default="data/pretrain_tokens")
    parser.add_argument("--out-dir", default="runs/pretrain")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--total-batch-size", type=int, default=16 * 1024)
    parser.add_argument("--n-layer", type=int, default=12)
    parser.add_argument("--n-head", type=int, default=12)
    parser.add_argument("--n-embd", type=int, default=768)
    parser.add_argument("--vocab-size", type=int, default=50304)
    parser.add_argument("--max-lr", type=float, default=6e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=20)
    parser.add_argument("--shard-size", type=int, default=10_000_000)
    parser.add_argument("--train-split", type=float, default=0.99)
    parser.add_argument("--rebuild-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_config = DataConfig(
        parquet_path=args.parquet_path,
        cache_dir=args.cache_dir,
        train_split=args.train_split,
        shard_size=args.shard_size,
        rebuild_cache=args.rebuild_cache,
    )
    train_config = TrainConfig(
        out_dir=args.out_dir,
        total_batch_size=args.total_batch_size,
        batch_size=args.batch_size,
        block_size=args.block_size,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        max_lr=args.max_lr,
        eval_interval=args.eval_interval,
        eval_steps=args.eval_steps,
    )

    model_config = GPTConfig(
        block_size=args.block_size,
        vocab_size=args.vocab_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
    )

    model = GPT(model_config)
    # To start from OpenAI GPT-2 weights instead of random initialization, use:
    # model = GPT.from_pretrained(train_config.pretrained_model_type, vocab_size=args.vocab_size)

    trainer = PretrainingTrainer(model, data_config, train_config)
    trainer.run()


if __name__ == "__main__":
    main()
