"""Train Weird AI and write the deployment package loaded by app/gradio_app.py."""

import json
import re
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader, Subset

from weird_ai.config import PROJECT_ROOT, SAMPLE_LYRICS_FILE
from weird_ai.dataset import LyricsDataset
from weird_ai.evaluate import evaluate_parody
from weird_ai.grpo import (
    mini_grpo_update, selected_token_logprobs, sequence_logprob_from_token_logprobs,
)
from weird_ai.instruction_collate import custom_collate_fn
from weird_ai.instruction_data import validate_instruction_entry
from weird_ai.losses import calc_loss_batch
from weird_ai.model import WeirdAIModel
from weird_ai.reward_diagnostics import build_diagnostic_report, summarize_diagnostic_report
from weird_ai.tokenizer import SimpleCharacterTokenizer
from weird_ai.trainer import save_checkpoint, train_model_simple


MODELS = PROJECT_ROOT / "models"
CHECKPOINT = MODELS / "lesson-05-pretrained" / "checkpoint.pt"
OUTPUT = MODELS / "weird-ai-final"
INSTRUCTIONS = PROJECT_ROOT / "data" / "instruction" / "weird_ai_instruction_data.json"
BASE_CONTEXT = 128
FINAL_CONTEXT = 512
SFT_EPOCHS = 30
STYLE = "comic rock parody"

# Topic, target lyrics. First two verses come from Notebooks 15 and 12.
# The remaining verses are additional supervised examples.
VERSES = [
    ("Debugging a program", "My code cried tonight\nThe bugs all took flight\nMy loops felt right\nIn pale moonlight"),
    ("A database query", "My database cried tonight\nEvery index lost the fight\nBroken queries filled the air\nDeadlocks whispered everywhere"),
    ("A failed test at midnight", "One red test at half past two\nI blamed the build and blamed the queue\nMy coffee cooled, I checked the spec\nI'd typed a plus where tests expect\nA minus sign. I fixed the line\nAnd watched the whole suite turn out fine\nI pushed my patch and went to bed\nMy phone lit up: the build was red"),
    ("Forgetting a semicolon", "My compiler wailed at line sixteen\nThe cleanest loop I'd ever seen\nOne tiny mark had skipped the show\nI typed it in and off we go"),
    ("A printer with a paper jam", "My printer chewed my last report\nThen swore the paper tray was short\nI pulled one page out of its jaw\nIt printed twelve I never saw"),
    ("The Wi-Fi goes down", "My router blinked a lonely light\nMy packets vanished out of sight\nI held the plug and counted ten\nThe cat unplugged the thing again"),
    ("A password reset", "I changed my password after tea\nThe login page remembered me\nIt asked which street I called my own\nThen sent the answer to my phone"),
    ("A merge conflict", "I merged my branch on Friday night\nTwo versions picked a silly fight\nI kept both sides and ran the test\nNow both my bugs are manifest"),
]
# Keep this prompt out of the fine-tuning examples for a visible comparison.
DEMO_TOPIC = "A programmer debugging at 2:00am."


def prompt_for(topic, lines):
    # Same text as build_parody_prompt() in app/gradio_app.py.
    return (
        "Write a parody song with the following requirements:\n"
        f"Topic: {topic.strip()}\nStyle: {STYLE}\nLength: approximately {lines} lines\n"
        "Use clear line breaks and return only the finished lyrics.\n\nFinal Parody:\n"
    )


def get_base_model(lyrics, tokenizer, device):
    base = WeirdAIModel(vocab_size=len(tokenizer.chars), context_length=BASE_CONTEXT)
    if CHECKPOINT.is_file():
        saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        base.load_state_dict(saved["model_state_dict"], strict=True)
        print(f"Restored Lesson 5 epoch {saved['epoch']} from {CHECKPOINT}", flush=True)
        return base

    print("No Lesson 5 checkpoint found. Running Lesson 5 pretraining once.", flush=True)
    base.to(device)
    def loader(text, shuffle):
        tokens = tokenizer.encode(text)
        if len(tokens) <= BASE_CONTEXT:
            raise ValueError("Each lyrics split must be longer than the context window.")
        dataset = LyricsDataset(tokens, BASE_CONTEXT)
        windows = Subset(dataset, range(0, len(dataset), BASE_CONTEXT))
        return DataLoader(windows, batch_size=32, shuffle=shuffle)

    split = int(len(lyrics) * 0.9)
    optimizer = torch.optim.AdamW(base.parameters(), lr=0.0004)
    losses, val_losses, counts = train_model_simple(
        base, loader(lyrics[:split], True), loader(lyrics[split:], False),
        optimizer, device, num_epochs=1, eval_freq=100, eval_iter=5,
        start_context="love is", tokenizer=tokenizer, context_size=BASE_CONTEXT,
    )
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(base, optimizer, 1, losses, val_losses, counts, CHECKPOINT)
    return base.cpu()


def extend_context(base):
    # The full Gradio prompt alone exceeds 128 characters. Retain all trained
    # layers; initialize the extra position rows by repeating the original ones.
    config = dict(vocab_size=base.vocab_size, emb_dim=base.emb_dim,
                  context_length=FINAL_CONTEXT, num_layers=len(base.transformer_blocks),
                  dropout=0.1)
    model = WeirdAIModel(**config)
    learned = dict(base.named_parameters())
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            source = learned[name]
            if name == "position_embedding.weight":
                source = source.repeat((FINAL_CONTEXT + base.context_length - 1) // base.context_length, 1)
                source = source[:FINAL_CONTEXT]
            parameter.copy_(source)
    # The constructor already built the causal mask for the new context length.
    return model, config


def training_pairs():
    entries = json.loads(INSTRUCTIONS.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not all(map(validate_instruction_entry, entries)):
        raise ValueError(f"Invalid instruction dataset: {INSTRUCTIONS}")
    verses = list(VERSES)
    for entry in entries:
        topic = " ".join(filter(None, (entry["instruction"].strip(), entry["input"].strip())))
        verses.append((topic, entry["output"].strip()))
    return [(prompt_for(topic, len(answer.splitlines())), answer) for topic, answer in verses]


def fine_tune(model, tokenizer, device):
    examples = []
    for prompt, answer in training_pairs():
        text = prompt + answer + "\n"
        ids = tokenizer.encode(text)
        if tokenizer.decode(ids) != text or len(ids) > model.context_length:
            raise ValueError(f"Example exceeds the context or uses an unknown character: {prompt}")
        examples.append((ids, len(tokenizer.encode(prompt))))

    def collate(batch):
        tokens = [ids for ids, _ in batch]
        x, y = custom_collate_fn(tokens, device=device)
        for row, (ids, prefix) in enumerate(batch):
            y[row, :prefix - 1] = -100  # shifted prompt targets
            y[row, len(ids) - 1:] = -100  # artificial padding; real newlines remain learnable
        return x, y

    loader = DataLoader(examples, batch_size=2, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    model.train()
    for epoch in range(1, SFT_EPOCHS + 1):
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(x, y, model, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        if epoch == 1 or epoch % 5 == 0:
            print(f"Instruction epoch {epoch}/{SFT_EPOCHS}, mean batch loss {total / len(loader):.3f}")
    model.eval()


@torch.no_grad()
def generate(model, tokenizer, prompt, device, count, greedy=False):
    ids = torch.tensor([tokenizer.encode(prompt)], device=device, dtype=torch.long)
    prefix = ids.size(1)
    for _ in range(count):
        logits = model(ids[:, -model.context_length:])[:, -1, :]
        token = logits.argmax(-1, keepdim=True) if greedy else torch.multinomial(logits.softmax(-1), 1)
        ids = torch.cat((ids, token), dim=1)
    return tokenizer.decode(ids[0, prefix:].tolist())


def reinforce(model, tokenizer, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00001)
    model.eval()  # Same dropout-free policy for sampling and differentiable scoring.
    tasks = [
        ("Debugging a program", {"bug", "bugs", "code", "loop", "test", "tests"}),
        ("A database query", {"database", "query", "queries", "index", "table", "rows"}),
        ("The Wi-Fi goes down", {"router", "packets", "wifi", "network", "signal"}),
        ("A printer with a paper jam", {"printer", "paper", "page", "tray", "jam"}),
    ]

    def sample(prompt, *, temperature, top_p, max_new_tokens):
        if temperature != 1.0 or top_p is not None:
            raise ValueError("The log-probability scorer assumes unrestricted sampling.")
        if len(tokenizer.encode(prompt)) + max_new_tokens > model.context_length:
            raise ValueError("Rollout exceeds the context used by the log-probability scorer.")
        return generate(model, tokenizer, prompt, device, max_new_tokens)

    def logprob(prompt, completion):
        prefix = tokenizer.encode(prompt)
        ids = torch.tensor([prefix + tokenizer.encode(completion)], device=device)
        scores = selected_token_logprobs(model(ids[:, :-1]), ids[:, 1:])
        return sequence_logprob_from_token_logprobs(scores[:, len(prefix) - 1:])

    averages = []
    for topic, terms in tasks:
        def evaluate(text):
            result = evaluate_parody(text, target_line_count=4)
            words = set(re.findall(r"[a-z]+", text.lower()))
            topic_hit = bool(terms & words)
            result["training_reward"] = 0.8 * result["overall_score"] + 0.2 * topic_hit
            return result

        result = mini_grpo_update(
            prompt=prompt_for(topic, 4), model=model, optimizer=optimizer,
            generation_func=sample, evaluation_func=evaluate, logprob_func=logprob,
            score_key="training_reward", num_rollouts=4, max_new_tokens=160,
            normalize_advantages=True, gradient_clip_norm=1.0,
        )
        averages.append(result.reward_average)
        report = build_diagnostic_report(
            [r.reward for r in result.rollouts], [r.advantage for r in result.rollouts],
            [r.text for r in result.rollouts],
        )
        print(f"Mini-GRPO: {topic}, mean reward {result.reward_average:.3f}")
        print(summarize_diagnostic_report(report))
    return averages


def export_model(model, config, tokenizer, metadata):
    # Verify the whole new package before replacing a previous demo.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as temp:
        package = Path(temp) / "package"
        package.mkdir()
        torch.save(model.state_dict(), package / "model_state.pt")
        for name, value in [("model_config.json", config),
                            ("character_tokenizer.json", {"chars": tokenizer.chars}),
                            ("training_metadata.json", metadata)]:
            (package / name).write_text(json.dumps(value, indent=2), encoding="utf-8")

        restored = WeirdAIModel(**json.loads((package / "model_config.json").read_text()))
        restored.load_state_dict(torch.load(package / "model_state.pt", map_location="cpu", weights_only=True))
        restored.eval()
        chars = json.loads((package / "character_tokenizer.json").read_text())["chars"]
        restored_tokenizer = SimpleCharacterTokenizer("".join(chars))
        if restored_tokenizer.chars != tokenizer.chars:
            raise ValueError("Exported character vocabulary changed.")
        generate(restored, restored_tokenizer, prompt_for(DEMO_TOPIC, 4), "cpu", 1, greedy=True)

        backup = OUTPUT.with_name(f"{OUTPUT.name}-backup-{datetime.now():%Y%m%d-%H%M%S-%f}")
        if OUTPUT.exists():
            OUTPUT.rename(backup)
        try:
            package.rename(OUTPUT)
        except OSError:
            if backup.exists():
                backup.rename(OUTPUT)
            raise
        if backup.exists():
            print(f"Previous deployment saved at {backup}")
    print(f"Verified deployment: {OUTPUT}")


def main():
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}", flush=True)
    lyrics = SAMPLE_LYRICS_FILE.read_text(encoding="utf-8")
    tokenizer = SimpleCharacterTokenizer(lyrics)  # same sorted vocabulary as Lesson 5
    model, config = extend_context(get_base_model(lyrics, tokenizer, device))
    model.to(device).eval()

    def preview(stage):
        text = generate(model, tokenizer, prompt_for(DEMO_TOPIC, 4), device, 160, greedy=True)
        print(f"\n{stage} | {DEMO_TOPIC}\n{text}\n", flush=True)
        return text

    baseline = preview("Checkpoint with extended context")
    fine_tune(model, tokenizer, device)
    supervised = preview("After instruction training")
    rewards = reinforce(model, tokenizer, device)
    final = preview("After Mini-GRPO")
    export_model(model, config, tokenizer, {
        "model_name": "Weird AI", "developer": "Adam Abbadusky",
        "course": "Artificial Intelligence Engineering", "training_stage": "Mini-GRPO",
        "base_checkpoint": str(CHECKPOINT.relative_to(PROJECT_ROOT)),
        "instruction_epochs": SFT_EPOCHS, "instruction_examples": len(training_pairs()),
        "grpo_steps": len(rewards), "mean_rewards": rewards,
        "comparison_prompt": DEMO_TOPIC,
        "samples": {"before": baseline, "instruction": supervised, "final": final},
        "training_run": datetime.now().astimezone().isoformat(timespec="seconds"),
    })


if __name__ == "__main__":
    main()
