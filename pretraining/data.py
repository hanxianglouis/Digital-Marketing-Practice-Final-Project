import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tiktoken
import torch

from .config import DataConfig


def load_tokens(filename: str | Path) -> torch.Tensor:
    npt = np.load(filename).astype(np.int32)
    return torch.tensor(npt, dtype=torch.long)


class ParquetTokenCacheBuilder:
    def __init__(self, config: DataConfig):
        self.config = config
        self.cache_dir = Path(config.cache_dir)
        self.encoder = tiktoken.get_encoding(config.tokenizer_name)
        self.eot = self.encoder._special_tokens["<|endoftext|>"]

    def has_cache(self) -> bool:
        train = list(self.cache_dir.glob("train_*.npy"))
        val = list(self.cache_dir.glob("val_*.npy"))
        return bool(train and val and (self.cache_dir / "metadata.json").exists())

    def build_if_needed(self) -> None:
        if self.has_cache() and not self.config.rebuild_cache:
            print(f"Using cached token shards from {self.cache_dir}")
            return
        self.build()

    def build(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for shard in self.cache_dir.glob("*.npy"):
            shard.unlink()

        parquet_file = pq.ParquetFile(self.config.parquet_path)
        val_every = max(1, math.ceil(1.0 / max(1e-8, 1.0 - self.config.train_split)))
        buffers = {"train": [], "val": []}
        shard_ids = {"train": 0, "val": 0}
        total_docs = {"train": 0, "val": 0}
        total_tokens = {"train": 0, "val": 0}
        doc_index = 0

        for batch in parquet_file.iter_batches(
            batch_size=self.config.parquet_batch_size,
            columns=[self.config.text_column],
        ):
            texts = batch.column(0).to_pylist()
            for text in texts:
                if not text:
                    continue
                split = "val" if doc_index % val_every == 0 else "train"
                tokens = self.encoder.encode_ordinary(text)
                tokens.append(self.eot)
                buffers[split].extend(tokens)
                total_docs[split] += 1
                total_tokens[split] += len(tokens)
                doc_index += 1

                while len(buffers[split]) >= self.config.shard_size:
                    shard_tokens = buffers[split][: self.config.shard_size]
                    self._write_shard(split, shard_ids[split], shard_tokens)
                    shard_ids[split] += 1
                    buffers[split] = buffers[split][self.config.shard_size :]

        for split in ("train", "val"):
            if buffers[split]:
                self._write_shard(split, shard_ids[split], buffers[split])

        metadata = {
            "data_config": asdict(self.config),
            "total_docs": total_docs,
            "total_tokens": total_tokens,
        }
        with open(self.cache_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        print(f"Token cache is ready at {self.cache_dir}")

    def _write_shard(self, split: str, shard_id: int, tokens: list[int]) -> None:
        filename = self.cache_dir / f"{split}_{shard_id:06d}.npy"
        arr = np.asarray(tokens, dtype=np.int32)
        np.save(filename, arr)
        print(f"wrote {filename} with {len(arr):,} tokens")


class TokenShardDataLoader:
    def __init__(
        self,
        cache_dir: str | Path,
        batch_size: int,
        block_size: int,
        process_rank: int,
        num_processes: int,
        split: str,
    ):
        assert split in {"train", "val"}
        self.cache_dir = Path(cache_dir)
        self.B = batch_size
        self.T = block_size
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.split = split
        self.shards = sorted(self.cache_dir.glob(f"{split}_*.npy"))
        assert self.shards, f"no shards found for split {split} in {cache_dir}"
        print(f"found {len(self.shards)} {split} shards")
        self.reset()

    def reset(self) -> None:
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position + B * T + 1]
        if len(buf) < B * T + 1:
            self._advance_shard()
            buf = self.tokens[self.current_position : self.current_position + B * T + 1]
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self.current_position += B * T * self.num_processes
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self._advance_shard()
        return x, y

    def _advance_shard(self) -> None:
        self.current_shard = (self.current_shard + 1) % len(self.shards)
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank

