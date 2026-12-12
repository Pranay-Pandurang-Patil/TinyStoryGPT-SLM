TinyStoryGPT-SLM

Building a Small GPT-Based Language Model for Story Generation

TinyStoryGPT-SLM is a learning-oriented AI/ML project focused on understanding, implementing, and experimenting with Small Language Models (SLMs) for creative text generation.

The project aims to build a GPT-style decoder-only Transformer from scratch using PyTorch, train it on the TinyStories dataset, and explore fine-tuning small pretrained language models using parameter-efficient techniques.

The primary objective is to gain practical experience with the internal working of modern language models, covering everything from tokenization and embeddings to self-attention, Transformer architecture, model training, and autoregressive text generation.

---

Project Objectives

- Understand the fundamentals of Deep Learning and Natural Language Processing.
- Implement a GPT-style decoder-only Transformer using PyTorch.
- Explore tokenization, embeddings, positional encoding, and self-attention.
- Prepare and process the TinyStories dataset for language model training.
- Train a small language model from scratch.
- Experiment with autoregressive text generation.
- Understand model evaluation using training and validation loss.
- Explore fine-tuning pretrained small language models.
- Implement parameter-efficient fine-tuning techniques such as LoRA.
- Investigate efficient and memory-friendly SLM architectures.

---

Project Architecture

The project is divided into two major implementation phases.

Phase 1: GPT From Scratch

Build a small GPT-style language model while understanding its internal architecture.

Implementation components:

1. PyTorch fundamentals and tensor operations.
2. TinyStories dataset preparation.
3. Text tokenization using tiktoken.
4. Token and positional embeddings.
5. Self-attention mechanism.
6. Multi-head attention.
7. Feed-forward neural network.
8. Transformer blocks.
9. GPT model architecture.
10. Model training and evaluation.
11. Autoregressive text generation.

Dataset: "TinyStories – Hugging Face" (https://huggingface.co/datasets/roneneldan/TinyStories)

Tokenizer: GPT-2 tokenizer using tiktoken (50,257-token vocabulary).

Phase 2: Small LLM Fine-Tuning

Explore fine-tuning existing small pretrained language models and compare their performance with the custom GPT model.

Planned components:

- Hugging Face Transformers.
- Dataset preparation and preprocessing.
- Supervised fine-tuning (SFT).
- LoRA (Low-Rank Adaptation).
- Parameter-Efficient Fine-Tuning (PEFT).
- Model evaluation and comparison.
- Text generation and inference.

---

Technology Stack

Category| Technologies
Programming Language| Python
Deep Learning| PyTorch
NLP| Tokenization, Embeddings, Language Modeling
Model Architecture| GPT, Transformer
Dataset| TinyStories
Tokenization| tiktoken
Fine-Tuning| Hugging Face Transformers, PEFT, LoRA
Experimentation| Jupyter Notebook, Google Colab
Development| VS Code
Version Control| Git & GitHub

---

Current Implementation Progress

The project has moved beyond the initial planning stage. Development is progressing incrementally, beginning with PyTorch fundamentals and moving toward building and training a GPT model.

Completed / Implemented

- Created the GitHub repository and initial project structure.
- Started learning and implementing PyTorch fundamentals.
- Prepared the TinyStories dataset.
- Implemented text tokenization using the GPT-2 tokenizer through tiktoken.
- Generated tokenized binary training and validation datasets.
- Developed the GPT model training code.
- Performed initial model execution and forward-pass testing.
- Verified model output dimensions and initial loss calculation.

Dataset Preparation

The TinyStories dataset has been processed into binary token files for efficient training.

Dataset| Stories / Samples| Tokens| Approx. Size
Training| 2,119,719| 471,872,517| 900.03 MB
Validation| 21,990| 4,743,928| 9.05 MB

Tokenization details:

- Tokenizer: GPT-2
- Library: tiktoken
- Vocabulary size: 50,257

Initial Model Testing

The initial GPT model execution has been tested with the following configuration:

Parameter| Value
Total Parameters| 29,995,392
Batch Size| 32
Sequence Length| 128
Vocabulary Size| 50,257
Initial Test Loss| 10.9025

The model successfully produced logits with the expected output shape of "(32, 128, 50257)".

These results represent initial execution and forward-pass validation, not completed model training.

---

Training Environment and Workflow

The project uses local development alongside cloud-based GPU resources.

Local Development – VS Code

- Python implementation and debugging.
- Project organization and code management.
- Notebook management.
- Git and GitHub version control.

Cloud Execution – Google Colab

- GPU-based model training.
- Experiments with different model configurations.
- Training and validation.
- Model evaluation and generation experiments.

Google Colab's free GPU availability and session limits may vary.

Development Workflow

1. Implement and organize project code locally.
2. Execute GPU-intensive experiments in Google Colab.
3. Save completed notebooks and necessary training artifacts.
4. Download completed ".ipynb" notebooks.
5. Add notebooks to the local project's "notebooks/" directory.
6. Commit and push the relevant code and notebooks to GitHub.

Repository management: Large datasets, generated binary files, model checkpoints, and other training artifacts are kept outside GitHub to maintain a lightweight repository.

---

Learning Outcomes

Through this project, the following concepts are being explored practically:

- Neural Networks and Backpropagation.
- PyTorch and Deep Learning workflows.
- Natural Language Processing.
- Tokenization and Embeddings.
- Positional Encoding.
- Scaled Dot-Product Attention.
- Multi-Head Self-Attention.
- Transformer Architecture.
- GPT Model Implementation.
- Language Model Training.
- Autoregressive Text Generation.
- Model Evaluation.
- Fine-Tuning and Parameter-Efficient Fine-Tuning.

---

Future Enhancements

- Complete training of the custom GPT model.
- Experiment with different model configurations and hyperparameters.
- Improve text-generation quality.
- Analyze training and validation loss.
- Implement and experiment with LoRA-based fine-tuning.
- Compare the custom GPT model with pretrained small language models.
- Explore memory-efficient training and inference.
- Evaluate the models on story-generation tasks.

---

Project Status

Status: Implementation and Experimentation in Progress 🚧

The project is currently progressing through the first phase of GPT development.

Dataset preparation, tokenization, initial model implementation, and forward-pass testing have been completed. Further work focuses on model training, evaluation, and text generation.

The second phase, involving pretrained SLM fine-tuning and LoRA, is planned for a later stage.

---

Author

Pranay Pandurang Patil

Computer Science and Engineering Student
KLS Gogte Institute of Technology, Belagavi

GitHub: "Pranay-Pandurang-Patil" (https://github.com/Pranay-Pandurang-Patil)

---

An ongoing learning project exploring the architecture, implementation, and practical development of Small Language Models from the ground up.
