import argparse

import tiktoken
import torch
from torch.nn import functional as F
import os

from pretraining.config import GPTConfig
from pretraining.model import GPT


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_path: str, device: str) -> GPT:
    checkpoint = torch.load(model_path, map_location=device)
    config = GPTConfig(**checkpoint["config"])
    model = GPT(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


def generate_text(
    model_path: str,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
) -> str:
    device = get_device()
    print("Using device:", device)
    model = load_model(model_path, device)
    encoder = tiktoken.get_encoding("gpt2")
    tokenizer_vocab_size = encoder.n_vocab
    tokens = encoder.encode(prompt)
    x = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            x_cond = x[:, -model.config.block_size :]
            logits, _ = model(x_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            logits[:, tokenizer_vocab_size:] = -float("inf")
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            x = torch.cat((x, next_token), dim=1)

    return encoder.decode(x[0].tolist())

def test_model(phase: str, model_name: str) -> None:

    model_path = f"runs/{phase}/{model_name}.pt"
    prompt = "Solve the equation (x + 2)^2 = 0. Give me the answer."
    output = generate_text(
        model_path=model_path,
        prompt=prompt,
    )
    print(output)

    result_folder = "test_results"
    os.makedirs(result_folder, exist_ok=True)
    


    save_path = os.path.join(result_folder, f"{phase}_{model_name}.txt")
    with open(save_path, "w") as f :
        f.write(output)
    
    print(f"The result is saved to {save_path}")

def main() :
    phases_models = [("pretrain", "raw_model"),
              ("pretrain", "model_final"),
              ("sft", "model_final"),
              ("rlhf", "model_final")]
    
    for phase, model in phases_models :
        test_model(phase=phase, model_name=model)

if __name__ == "__main__":
    main()
