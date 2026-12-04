import torch
import tiktoken

from model import GPT


# Configuration
device = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint_path = "models/tinystorygpt_checkpoint.pt"

# Load tokenizer
enc = tiktoken.get_encoding("gpt2")

# Load trained checkpoint
checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=False
)

config = checkpoint["config"]

# Initialize model
model = GPT(config).to(device)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("TinyStoryGPT loaded successfully!")


# Generate story
prompt = "Once upon a time there was a little girl"

input_ids = enc.encode_ordinary(prompt)

context = torch.tensor(
    [input_ids],
    dtype=torch.long,
    device=device
)

with torch.no_grad():
    output = model.generate(
        context,
        max_new_tokens=200
    )

story = enc.decode(output[0].tolist())

print("\nGenerated Story:\n")
print(story)