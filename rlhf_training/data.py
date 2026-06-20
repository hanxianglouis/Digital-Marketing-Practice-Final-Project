from __future__ import annotations

from dataclasses import dataclass

import tiktoken
import torch
from torch.utils.data import Dataset

from .config import RLHFDataConfig


@dataclass
class DPOExample:
    chosen_input_ids: list[int]
    chosen_labels: list[int]
    rejected_input_ids: list[int]
    rejected_labels: list[int]


class DPODataset(Dataset):
    def __init__(self, examples: list[DPOExample]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        example = self.examples[index]
        return {
            "chosen_input_ids": torch.tensor(example.chosen_input_ids, dtype=torch.long),
            "chosen_labels": torch.tensor(example.chosen_labels, dtype=torch.long),
            "rejected_input_ids": torch.tensor(example.rejected_input_ids, dtype=torch.long),
            "rejected_labels": torch.tensor(example.rejected_labels, dtype=torch.long),
        }


class DPOCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict]) -> dict:
        return {
            "chosen_input_ids": self._pad_input(batch, "chosen_input_ids"),
            "chosen_labels": self._pad_labels(batch, "chosen_labels"),
            "rejected_input_ids": self._pad_input(batch, "rejected_input_ids"),
            "rejected_labels": self._pad_labels(batch, "rejected_labels"),
        }

    def _pad_input(self, batch: list[dict], key: str) -> torch.Tensor:
        max_len = max(item[key].numel() for item in batch)
        output = torch.full((len(batch), max_len), self.pad_token_id, dtype=torch.long)
        for row, item in enumerate(batch):
            seq_len = item[key].numel()
            output[row, :seq_len] = item[key]
        return output

    @staticmethod
    def _pad_labels(batch: list[dict], key: str) -> torch.Tensor:
        max_len = max(item[key].numel() for item in batch)
        output = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for row, item in enumerate(batch):
            seq_len = item[key].numel()
            output[row, :seq_len] = item[key]
        return output


def encode_pair(row: dict, encoder, eot_id: int, max_seq_length: int) -> DPOExample:
    prompt = f"{row['prompt']}\n{row['initial_reason_steps']}".strip()
    chosen = str(row["chosen"]).strip()
    rejected = str(row["rejected"]).strip()

    prompt_text = f"User: {prompt}\nAssistant:"
    prompt_ids = encoder.encode_ordinary(prompt_text)
    chosen_response_ids = encoder.encode_ordinary(f" {chosen}\n") + [eot_id]
    rejected_response_ids = encoder.encode_ordinary(f" {rejected}\n") + [eot_id]

    chosen_input_ids, chosen_labels = combine_prompt_response(prompt_ids, chosen_response_ids, max_seq_length)
    rejected_input_ids, rejected_labels = combine_prompt_response(prompt_ids, rejected_response_ids, max_seq_length)
    return DPOExample(
        chosen_input_ids=chosen_input_ids,
        chosen_labels=chosen_labels,
        rejected_input_ids=rejected_input_ids,
        rejected_labels=rejected_labels,
    )


def combine_prompt_response(prompt_ids: list[int], response_ids: list[int], max_seq_length: int) -> tuple[list[int], list[int]]:
    max_prompt_len = max(1, max_seq_length - len(response_ids))
    prompt_ids = prompt_ids[-max_prompt_len:]
    token_ids = (prompt_ids + response_ids)[:max_seq_length]
    response_start = len(prompt_ids)
    labels = []
    for index, token_id in enumerate(token_ids):
        next_index = index + 1
        if next_index < len(token_ids) and next_index >= response_start:
            labels.append(token_ids[next_index])
        else:
            labels.append(-100)
    return token_ids, labels


def create_dpo_dataset(config: RLHFDataConfig) -> tuple[DPODataset, int]:
    from datasets import load_dataset

    encoder = tiktoken.get_encoding("gpt2")
    eot_id = encoder._special_tokens["<|endoftext|>"]

    dataset = load_dataset(
        config.dataset_name,
        split=config.split,
        cache_dir=config.cache_dir,
    ).shuffle(seed=config.seed)
    if config.max_train_samples and config.max_train_samples > 0:
        dataset = dataset.select(range(min(config.max_train_samples, len(dataset))))

    examples = []
    for row in dataset:
        examples.append(encode_pair(row, encoder, eot_id, config.max_seq_length))
    return DPODataset(examples), eot_id
