import argparse
import json
import torch
from torch.utils.data import DataLoader, Subset

from weird_ai.model import WeirdAIModel
from weird_ai.tokenizer import SimpleCharacterTokenizer
from weird_ai.config import PROJECT_ROOT, SAMPLE_LYRICS_FILE
from weird_ai.dataset import LyricsDataset
from weird_ai.trainer import train_model_simple, save_checkpoint, load_checkpoint
from weird_ai.evaluate import evaluate_parody
from weird_ai.grpo import (
    mini_grpo_update,
    selected_token_logprobs,
    sequence_logprob_from_token_logprobs,
    summarize_mini_grpo_result
)

CONTEXT_LENGTH = 128
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "lesson-05-pretrained" / "checkpoint.pt"
OUTPUT_DIR = PROJECT_ROOT / "models" / "weird-ai-final"
GRPO_PROMPTS = [
    "Topic: broken computers\nFinal Parody:\n",
    "Topic: drinking coffee\nFinal Parody:\n",
    "Topic: late homework\nFinal Parody:\n",
    "Topic: video games\nFinal Parody:\n"
]
GRPO_ROLLOUTS = 4
GRPO_NEW_TOKENS = 80


def train_grpo(model, tokenizer, device):
    # Disable dropout so generation and log-probability calculation match.
    # Evaluation mode does not disable gradients.
    model.eval()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.00001,
        weight_decay=0.01
    )

    # Generate one sampled rollout from the current model.
    def generation_func(prompt, temperature=1.0, top_p=None,
                        max_new_tokens=GRPO_NEW_TOKENS):
        # Use unfiltered sampling so the policy matches the log probabilities.
        if temperature != 1.0 or top_p is not None:
            raise ValueError("Mini-GRPO uses temperature=1.0 and top_p=None.")

        prompt_ids = tokenizer.encode(prompt)
        if not prompt_ids or len(prompt_ids) + max_new_tokens > CONTEXT_LENGTH:
            raise ValueError("Prompt and rollout must fit the context window.")

        generated = torch.tensor(
            [prompt_ids], dtype=torch.long, device=device
        )

        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = model(generated)[:, -1, :]
                probabilities = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probabilities, 1)
                generated = torch.cat((generated, next_token), dim=1)

        # Return only the generated lyrics, not the original prompt.
        return tokenizer.decode(generated[0, len(prompt_ids):].tolist())

    # Evaluate each rollout using the Lesson 10 verifier.
    def evaluation_func(text):
        return evaluate_parody(text, target_line_count=4)

    # Recalculate log probabilities with gradients enabled.
    def logprob_func(prompt, text):
        prompt_ids = tokenizer.encode(prompt)
        response_ids = tokenizer.encode(text)
        if not prompt_ids or not response_ids:
            raise ValueError("Prompt and rollout must contain tokens.")

        token_ids = torch.tensor(
            [prompt_ids + response_ids], dtype=torch.long, device=device
        )

        # Predict each response token from the preceding tokens.
        logits = model(token_ids[:, :-1])
        response_logits = logits[:, len(prompt_ids) - 1:, :]
        targets = token_ids[:, len(prompt_ids):]

        token_logprobs = selected_token_logprobs(
            response_logits, targets
        )

        return sequence_logprob_from_token_logprobs(
            token_logprobs, reduction="mean"
        )

    # Run one Mini-GRPO update for each prompt.
    history = []

    for step, prompt in enumerate(GRPO_PROMPTS, start=1):
        result = mini_grpo_update(
            prompt=prompt,
            model=model,
            optimizer=optimizer,
            generation_func=generation_func,
            evaluation_func=evaluation_func,
            logprob_func=logprob_func,
            num_rollouts=GRPO_ROLLOUTS,
            temperature=1.0,
            top_p=None,
            max_new_tokens=GRPO_NEW_TOKENS,
            gradient_clip_norm=1.0
        )

        print(f"\nMini-GRPO step {step}/{len(GRPO_PROMPTS)}")
        print(summarize_mini_grpo_result(result))

        history.append({
            "step": step,
            "prompt": prompt,
            "loss": result.loss,
            "average_reward": result.reward_average,
            "rewards": [rollout.reward for rollout in result.rollouts],
            "advantages": [rollout.advantage for rollout in result.rollouts],
            "optimizer_step_completed": result.optimizer_step_completed
        })

        if not any(abs(r.advantage) > 1e-8 for r in result.rollouts):
            print("Warning: equal rewards; no advantage-based learning signal.")

    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--grpo-only", action="store_true",
        help="Reuse the existing Lesson 5 checkpoint instead of pretraining."
    )
    args = parser.parse_args()

    print("Starting training...")

    torch.manual_seed(123)

    text = SAMPLE_LYRICS_FILE.read_text(encoding="utf-8")
    tokenizer = SimpleCharacterTokenizer(text)

    vocab_size = len(tokenizer.stoi)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = WeirdAIModel(vocab_size=vocab_size).to(device)

    print(f"Training on {device}")

    if args.grpo_only:
        if not CHECKPOINT_PATH.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

        # Check the saved vocabulary if available before reusing weights.
        tokenizer_path = OUTPUT_DIR / "character_tokenizer.json"
        if tokenizer_path.is_file():
            saved_chars = json.loads(
                tokenizer_path.read_text(encoding="utf-8")
            )["chars"]
            if tokenizer.chars != saved_chars:
                raise ValueError("Saved tokenizer does not match the current corpus.")
        else:
            print("Use the same training corpus as the original checkpoint.")

        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004)
        metadata = load_checkpoint(model, optimizer, CHECKPOINT_PATH, device)
        num_epochs = metadata["epoch"]
        train_losses = metadata["train_losses"]
        val_losses = metadata["val_losses"]
        print(f"Restored pretraining checkpoint: {CHECKPOINT_PATH}")

    else:
        # 1. Load training data

        split_idx = int(0.90 * len(text))

        train_data = LyricsDataset(
            tokenizer.encode(text[:split_idx]),
            CONTEXT_LENGTH
        )

        val_data = LyricsDataset(
            tokenizer.encode(text[split_idx:]),
            CONTEXT_LENGTH
        )

        train_data = Subset(
            train_data,
            range(0, len(train_data), CONTEXT_LENGTH)
        )

        val_data = Subset(
            val_data,
            range(0, len(val_data), CONTEXT_LENGTH)
        )

        train_loader = DataLoader(
            train_data,
            batch_size=16,
            shuffle=True,
            drop_last=True
        )

        val_loader = DataLoader(
            val_data,
            batch_size=16,
            shuffle=False
        )

        # 2. Create optimizer

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.0004,
            weight_decay=0.01
        )

        # 3. Implement training loop

        num_epochs = 3

        train_losses, val_losses, tokens_seen = train_model_simple(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=device,
            num_epochs=num_epochs,
            eval_freq=100,
            eval_iter=5,
            start_context="love is",
            tokenizer=tokenizer,
            context_size=CONTEXT_LENGTH
        )

        # 4. Save checkpoints

        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

        save_checkpoint(
            model,
            optimizer,
            num_epochs,
            train_losses,
            val_losses,
            tokens_seen,
            CHECKPOINT_PATH
        )

        print(f"Checkpoint saved to {CHECKPOINT_PATH}")

    # 5. Perform Mini-GRPO reinforcement training

    print("Starting Mini-GRPO training...")
    grpo_history = train_grpo(model, tokenizer, device)

    # 6. Prepare model for deployment

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save model weights

    torch.save(
        model.state_dict(),
        OUTPUT_DIR / "model_state.pt"
    )

    # Save model configuration

    model_config = {
        "vocab_size": vocab_size,
        "context_length": CONTEXT_LENGTH,
        "emb_dim": 128,
        "num_layers": 2,
        "dropout": 0.1
    }

    with open(
        OUTPUT_DIR / "model_config.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(model_config, file, indent=4)

    # Save tokenizer

    with open(
        OUTPUT_DIR / "character_tokenizer.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            {"chars": tokenizer.chars},
            file,
            indent=4
        )

    # Save training metadata

    training_metadata = {
        "model_name": "Weird AI",
        "developer": "Adam Abbadusky",
        "course": "Artificial Intelligence Engineering",
        "training_stage": "Pretraining + Mini-GRPO",
        "grpo_steps": len(grpo_history),
        "grpo_history": grpo_history,
        "epochs": num_epochs,
        "train_losses": train_losses,
        "val_losses": val_losses
    }

    with open(
        OUTPUT_DIR / "training_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(training_metadata, file, indent=4)

    print(f"Deployment saved to {OUTPUT_DIR}")
    print("Training complete.")


if __name__ == "__main__":
    main()