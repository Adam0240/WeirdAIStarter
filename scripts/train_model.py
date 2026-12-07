import json
import torch
from torch.utils.data import DataLoader, Subset

from weird_ai.model import WeirdAIModel
from weird_ai.tokenizer import SimpleCharacterTokenizer
from weird_ai.config import PROJECT_ROOT, SAMPLE_LYRICS_FILE
from weird_ai.dataset import LyricsDataset
from weird_ai.trainer import train_model_simple, save_checkpoint

CONTEXT_LENGTH = 128
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "lesson-05-pretrained" / "checkpoint.pt"
OUTPUT_DIR = PROJECT_ROOT / "models" / "weird-ai-final"


def main():
    print("Starting training...")

    torch.manual_seed(123)

    text = SAMPLE_LYRICS_FILE.read_text(encoding="utf-8")
    tokenizer = SimpleCharacterTokenizer(text)

    vocab_size = len(tokenizer.stoi)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = WeirdAIModel(vocab_size=vocab_size).to(device)

    print(f"Training on {device}")

    # TODO:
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

    # 5. Prepare model for deployment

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
        "training_stage": "Pretraining",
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