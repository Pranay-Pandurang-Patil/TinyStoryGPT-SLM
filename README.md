TinyStoryGPT-SLM

Building a GPT-Based Small Language Model for Story Generation

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Architecture-Decoder--Only%20Transformer-purple" />
  <img src="https://img.shields.io/badge/Status-In%20Development-orange" />
</p>TinyStoryGPT-SLM is an experimental Small Language Model (SLM) project focused on implementing a GPT-style decoder-only Transformer from scratch using PyTorch.

The project explores the complete language modeling pipeline, including dataset preprocessing, tokenization, embedding layers, self-attention, Transformer blocks, model training, and autoregressive text generation.

Using the "TinyStories dataset" (https://huggingface.co/datasets/roneneldan/TinyStories), the project aims to develop a lightweight language model capable of generating coherent, short-form stories while providing practical insights into the architecture and training of modern language models.

A second phase extends the project toward fine-tuning pretrained small language models using Parameter-Efficient Fine-Tuning (PEFT) techniques such as LoRA.

---

Table of Contents

- "Overview" (#overview)
- "Project Objectives" (#project-objectives)
- "Architecture" (#architecture)
- "Dataset" (#dataset)
- "Technology Stack" (#technology-stack)
- "Implementation Progress" (#implementation-progress)
- "Project Structure" (#project-structure)
- "Development Environment" (#development-environment)
- "Installation" (#installation)
- "Execution" (#execution)
- "Evaluation Metrics" (#evaluation-metrics)
- "Roadmap" (#roadmap)
- "Learning Outcomes" (#learning-outcomes)
- "Author" (#author)

---

Overview

The project is organized into two major phases:

Phase 1 — GPT From Scratch

Implementation of a custom GPT-style language model using PyTorch.

Key components:

- Dataset preprocessing and tokenization.
- Token and positional embeddings.
- Causal self-attention.
- Multi-head attention.
- Feed-forward neural networks.
- Residual connections and layer normalization.
- Decoder-only Transformer blocks.
- Autoregressive language modeling.
- Training, validation, and text generation.

Phase 2 — Pretrained SLM Fine-Tuning

Exploration of fine-tuning existing small pretrained language models.

Key components:

- Hugging Face Transformers.
- Supervised Fine-Tuning (SFT).
- Parameter-Efficient Fine-Tuning (PEFT).
- LoRA-based adaptation.
- Model evaluation and comparison.
- Inference and text generation.

---

Architecture

Phase 1: Custom GPT Architecture

The first phase follows a decoder-only Transformer architecture inspired by GPT.

             Input Text
                 |
                 v
          GPT-2 Tokenizer
                 |
                 v
          Token IDs
                 |
                 v
          Token Embeddings
                 +
        Positional Embeddings
                 |
                 v
        Transformer Blocks
                 |
          +------+------+
          |             |
          v             |
     Causal Self-       |
       Attention        |
          |             |
          v             |
     Feed-Forward       |
       Network          |
          |             |
          +-------------+
                 |
                 v
          Final Layer Norm
                 |
                 v
           Linear Head
                 |
                 v
           Logits Output
                 |
                 v
        Next Token Prediction
                 |
                 v
       Autoregressive Generation

Model Configuration

The initial model implementation has approximately 30 million trainable parameters.

Configuration| Value
Architecture| Decoder-only Transformer
Parameters| 29,995,392
Vocabulary Size| 50,257
Batch Size (initial test)| 32
Context Length (initial test)| 128
Framework| PyTorch

The above describes the initial implementation and testing configuration, not a finalized training configuration.

---

Dataset

TinyStories is the primary dataset used for training the custom GPT model.

Source: "roneneldan/TinyStories – Hugging Face" (https://huggingface.co/datasets/roneneldan/TinyStories)

The dataset contains short, simple stories designed for language model training and experimentation.

Dataset Statistics

Split| Number of Stories| Tokens| Size
Training| 2,119,719| 471,872,517| 900.03 MB
Validation| 21,990| 4,743,928| 9.05 MB

Preprocessing Pipeline

1. Load the TinyStories dataset.
2. Extract and preprocess story text.
3. Tokenize text using the GPT-2 tokenizer.
4. Convert token sequences into numerical representations.
5. Store tokenized data in binary files for efficient training.

Tokenizer: "tiktoken" (https://github.com/openai/tiktoken)
Encoding: GPT-2
Vocabulary Size: 50,257

---

Technology Stack

Component| Technology
Language| Python
Deep Learning Framework| PyTorch
NLP| Natural Language Processing
Model Architecture| GPT / Transformer
Dataset| TinyStories
Tokenization| tiktoken
Fine-Tuning| Hugging Face Transformers
Parameter-Efficient Fine-Tuning| PEFT / LoRA
Experimentation| Jupyter Notebook
GPU Training| Google Colab
Development Environment| VS Code
Version Control| Git / GitHub

---

Implementation Progress

Component| Status
Repository and project setup| Completed
PyTorch fundamentals| In Progress
TinyStories dataset preparation| Completed
GPT-2 tokenization| Completed
Binary dataset generation| Completed
Initial GPT model implementation| Implemented
Forward-pass validation| Completed
Full model training| Pending
Training and validation analysis| Pending
Text generation| Pending
Pretrained SLM fine-tuning| Planned
LoRA implementation| Planned
Model comparison| Planned

Initial Model Validation

The initial forward-pass test successfully generated the expected output dimensions.

Metric| Result
Model Parameters| 29,995,392
Batch Size| 32
Sequence Length| 128
Output Shape| "(32, 128, 50257)"
Initial Loss| 10.9025

Initial loss is recorded for implementation validation. It is not a final model performance metric.

---

Project Structure

The repository is organized to separate source code, experiments, and documentation.

TinyStoryGPT-SLM/
│
├── data/
│   └── .gitkeep
│
├── notebooks/
│   └── TinyStoryGPT_Training.ipynb
│
├── src/
│   └── 06_train.py
│
├── checkpoints/
│   └── .gitkeep
│
├── README.md
├── requirements.txt
└── .gitignore

The structure represents the current working organization and can expand as additional model components are implemented.

Large datasets, generated binary files, and model checkpoints are excluded from version control.

---

Development Environment

The project uses a hybrid development and experimentation workflow.

Environment| Purpose
Local VS Code| Implementation, debugging, and project management
Google Colab| GPU-based training and experimentation
GitHub| Source code and notebook version control

GPU availability in Google Colab depends on the available runtime and usage limits.

Development Workflow

1. Develop and organize code locally.
2. Execute GPU-intensive experiments in Google Colab.
3. Save completed notebooks.
4. Download notebooks and integrate them into the local project.
5. Commit and push source code and notebooks to GitHub.

---

Installation

Clone the repository:

git clone https://github.com/Pranay-Pandurang-Patil/TinyStoryGPT-SLM.git

cd TinyStoryGPT-SLM

Create a virtual environment:

python -m venv venv

Activate the environment on Windows:

venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

GPU-enabled PyTorch installation should be configured according to the available hardware and CUDA compatibility.

---

Execution

Model development and GPU-intensive experimentation are currently performed using Google Colab notebooks.

Open:

notebooks/TinyStoryGPT_Training.ipynb

Run the notebook cells in sequence after setting up the required dataset and environment.

For local source-code execution, use the corresponding scripts under "src/" once their dependencies and data paths are configured.

---

Evaluation Metrics

The following metrics and evaluation approaches are intended for model analysis:

- Training Loss: Measures prediction error on training data.
- Validation Loss: Evaluates generalization on unseen validation data.
- Perplexity: Measures language model prediction uncertainty.
- Generation Quality: Evaluates coherence, relevance, and consistency of generated stories.
- Model Efficiency: Analyzes parameter count, memory consumption, and inference performance.

---

Roadmap

- [x] Initialize repository and development environment.
- [x] Prepare TinyStories dataset.
- [x] Implement GPT-2 tokenization pipeline.
- [x] Generate binary tokenized datasets.
- [x] Implement initial GPT model training code.
- [x] Validate model forward pass.
- [ ] Complete custom GPT training.
- [ ] Implement and evaluate autoregressive text generation.
- [ ] Analyze training and validation performance.
- [ ] Fine-tune a pretrained small language model.
- [ ] Experiment with LoRA and PEFT.
- [ ] Compare custom GPT and pretrained SLM performance.
- [ ] Explore memory-efficient training and inference.

---

Learning Outcomes

This project provides practical exposure to:

- Deep Learning and Neural Networks.
- PyTorch model development.
- Natural Language Processing.
- Tokenization and embedding representations.
- Self-attention and Transformer architecture.
- GPT-based language modeling.
- Model optimization and training.
- Autoregressive text generation.
- Fine-tuning and parameter-efficient adaptation.
- Evaluation of small language models.

---

Author

Pranay Pandurang Patil

Computer Science and Engineering
KLS Gogte Institute of Technology, Belagavi

- GitHub: "Pranay Pandurang Patil" (https://github.com/Pranay-Pandurang-Patil)

---

License

This project is intended for educational and research purposes. A formal open-source license can be added when the repository's licensing terms are finalized.
