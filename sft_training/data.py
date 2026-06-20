from __future__ import annotations

from dataclasses import dataclass

import tiktoken
import torch
from torch.utils.data import Dataset

from .config import SFTDataConfig


def normalize_chat_messages(conversation) -> list[dict]:
    messages = []
    for turn in conversation:
        role = turn.get("role") or turn.get("from")
        content = turn.get("content") or turn.get("value")

        if role in {"human", "user"}:
            role = "user"
        elif role in {"gpt", "assistant"}:
            role = "assistant"
        elif role == "system":
            role = "system"
        else:
            continue
        messages.append({"role": role, "content": str(content)})
    return messages


def reasoning_to_messages(batch: dict) -> dict:
    messages = []
    for problem, solution in zip(batch["problem"], batch["generated_solution"]):
        messages.append(
            [
                {"role": "user", "content": str(problem)},
                {"role": "assistant", "content": str(solution)},
            ]
        )
    return {"messages": messages}


def chat_to_messages(batch: dict) -> dict:
    return {"messages": [normalize_chat_messages(conversation) for conversation in batch["conversations"]]}


@dataclass
class SFTExample:
    input_ids: list[int]
    labels: list[int]


class SFTDataset(Dataset):
    def __init__(self, examples: list[SFTExample]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        example = self.examples[index]
        return {
            "input_ids": torch.tensor(example.input_ids, dtype=torch.long),
            "labels": torch.tensor(example.labels, dtype=torch.long),
        }


class SFTCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(item["input_ids"].numel() for item in batch)
        input_ids = torch.full((len(batch), max_len), self.pad_token_id, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for row, item in enumerate(batch):
            seq_len = item["input_ids"].numel()
            input_ids[row, :seq_len] = item["input_ids"]
            labels[row, :seq_len] = item["labels"]
        return input_ids, labels


def format_messages(messages: list[dict], encoder, eot_id: int, max_seq_length: int) -> SFTExample | None:
    token_ids = []
    train_mask = []

    for message in messages:
        role = message.get("role")
        content = str(message.get("content", "")).strip()

        if role == "assistant":
            text = f"Assistant: {content}\n"
            ids = encoder.encode_ordinary(text) + [eot_id]
            token_ids.extend(ids)
            train_mask.extend([True] * len(ids))
        elif role == "user":
            text = f"User: {content}\n"
            ids = encoder.encode_ordinary(text)
            token_ids.extend(ids)
            train_mask.extend([False] * len(ids))
        elif role == "system":
            text = f"System: {content}\n"
            ids = encoder.encode_ordinary(text)
            token_ids.extend(ids)
            train_mask.extend([False] * len(ids))

    token_ids = token_ids[:max_seq_length]
    train_mask = train_mask[:max_seq_length]
    labels = []
    for index in range(len(token_ids)):
        next_index = index + 1
        if next_index < len(token_ids) and train_mask[next_index]:
            labels.append(token_ids[next_index])
        else:
            labels.append(-100)

    return SFTExample(input_ids=token_ids, labels=labels)


def create_sft_dataset(config: SFTDataConfig) -> tuple[SFTDataset, int]:
    from datasets import concatenate_datasets, load_dataset

    encoder = tiktoken.get_encoding("gpt2")
    eot_id = encoder._special_tokens["<|endoftext|>"]

    reasoning = load_dataset(
        config.reasoning_dataset,
        split=config.reasoning_split,
        cache_dir=config.cache_dir,
    )
    chat = load_dataset(
        config.chat_dataset,
        split=config.chat_split,
        cache_dir=config.cache_dir,
    )

    if config.max_train_samples and config.max_train_samples > 0:
        reasoning_count = max(1, int(config.max_train_samples * (1.0 - config.chat_percentage)))
        chat_count = max(1, config.max_train_samples - reasoning_count)
    else:
        reasoning_count = len(reasoning)
        chat_count = int(reasoning_count * (config.chat_percentage / (1.0 - config.chat_percentage)))

    reasoning = reasoning.shuffle(seed=config.seed).select(range(min(reasoning_count, len(reasoning))))
    chat = chat.shuffle(seed=config.seed).select(range(min(chat_count, len(chat))))

    reasoning = reasoning.map(
        reasoning_to_messages,
        batched=True,
        remove_columns=reasoning.column_names,
        desc="Formatting reasoning SFT data",
    )
    chat = chat.map(
        chat_to_messages,
        batched=True,
        remove_columns=chat.column_names,
        desc="Formatting chat SFT data",
    )
    combined = concatenate_datasets([reasoning, chat]).shuffle(seed=config.seed)

    examples = []
    for row in combined:
        example = format_messages(row["messages"], encoder, eot_id, config.max_seq_length)
        examples.append(example)

    return SFTDataset(examples), eot_id
