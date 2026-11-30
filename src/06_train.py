import os
import math
import time
import torch
import matplotlib.pyplot as plt

from model import GPT, GPTConfig
from dataloader import get_batch


# =========================
# Configuration
# =========================

batch_size = 32
block_size = 128

max_iters = 5000
eval_interval = 500
eval_iters = 100

learning_rate = 3e-4
min_lr = 3e-5
warmup_iters = 200

grad_accumulation_steps = 4
weight_decay = 0.1
grad_clip = 1.0

device = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)


# =========================
# Model Initialization
# =========================

config = GPTConfig(
    vocab_size=50257,
    block_size=block_size,
    n_layer=6,
    n_head=6,
    n_embd=384,
    dropout=0.1,
    bias=True
)

model = GPT(config).to(device)

print("Device:", device)
print("Parameters:", sum(p.numel() for p in model.parameters()))


# =========================
# Optimizer
# =========================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=weight_decay
)


# =========================
# Learning Rate Scheduler
# =========================

def get_lr(iteration):
    if iteration < warmup_iters:
        return learning_rate * (iteration + 1) / warmup_iters

    if iteration >= max_iters:
        return min_lr

    decay_ratio = (iteration - warmup_iters) / (
        max_iters - warmup_iters
    )

    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))

    return min_lr + coeff * (learning_rate - min_lr)


# =========================
# Loss Evaluation
# =========================

@torch.no_grad()
def estimate_loss():
    model.eval()

    losses = {}

    for split in ["train", "validation"]:
        split_losses = torch.zeros(eval_iters)

        for k in range(eval_iters):
            X, Y = get_batch(split)

            _, loss = model(X, Y)

            split_losses[k] = loss.item()

        losses[split] = split_losses.mean().item()

    model.train()

    return losses


# =========================
# Training Loop
# =========================

train_losses = []
val_losses = []

start_time = time.time()

for iteration in range(max_iters):

    lr = get_lr(iteration)

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    if iteration % eval_interval == 0 or iteration == max_iters - 1:

        losses = estimate_loss()

        train_losses.append(losses["train"])
        val_losses.append(losses["validation"])

        print(
            f"Step {iteration}: "
            f"Train Loss {losses['train']:.4f}, "
            f"Val Loss {losses['validation']:.4f}, "
            f"LR {lr:.6f}"
        )

    optimizer.zero_grad(set_to_none=True)

    for micro_step in range(grad_accumulation_steps):

        X, Y = get_batch("train")

        _, loss = model(X, Y)

        loss = loss / grad_accumulation_steps

        loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    optimizer.step()


# =========================
# Save Model
# =========================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "config": config,
    },
    "models/tinystorygpt_checkpoint.pt"
)

print(f"\nTraining completed in {(time.time() - start_time) / 60:.2f} minutes")


# =========================
# Plot Loss
# =========================

plt.figure(figsize=(10, 5))

plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")

plt.xlabel("Evaluation Steps")
plt.ylabel("Loss")
plt.title("TinyStoryGPT Training Loss")

plt.legend()
plt.grid(True)

plt.savefig("outputs/training_loss.png")

plt.show()