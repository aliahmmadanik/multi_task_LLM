# README.md

# Multi-Task Large Language Model (LLM) from Scratch

🤖 A comprehensive implementation of a multi-task Large Language Model built from scratch using PyTorch, featuring advanced architectures like RoPE, Mixture of Experts (MoE), and unsupervised learning.

## 🌟 Features

- **Multi-Task Capabilities**: Math solving, code generation, conversation, summarization, and general Q&A
- **Advanced Architecture**: 
  - Decoder-only Transformer with RoPE (Rotary Position Embedding)
  - Mixture of Experts (MoE) for efficient scaling
  - Custom tokenization with tiktoken
- **Three Model Sizes**: 1B, 3B, and 7B parameters
- **Unsupervised Learning**: Training on diverse text datasets without explicit supervision
- **Automatic Task Detection**: Intelligent inference that detects task type automatically
- **Comprehensive Evaluation**: Extensive benchmarking and evaluation suite
- **Memory Management**: Conversation history and context-aware responses
- **Visualization**: WandB integration for training monitoring and result visualization

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/aliahmmadanik/multi_task_LLM
cd llm_project

# Install dependencies
pip install -r requirements.txt

# Install wandb for logging (optional)
wandb login