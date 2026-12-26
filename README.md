# Mini DeepSeek-Inspired Mixture of Experts (MoE) Language Model

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-TinyStories-yellow.svg)](https://huggingface.co/datasets/roneneldan/TinyStories)
[![Hardware](https://img.shields.io/badge/GPU-Colab%20Tesla%20T4%20(16GB)-green.svg)](https://colab.research.google.com/)

**Repository:** [https://github.com/rajadityaaa/DEEPSEEK](https://github.com/rajadityaaa/DEEPSEEK)

This project implements a compact, decoder-only Transformer language model with a **DeepSeek-inspired Mixture of Experts (MoE)** architecture in PyTorch. Trained from randomly initialized weights on the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset using a single Google Colab Tesla T4 GPU (16 GB), the codebase demonstrates core modern LLM building blocks—RoPE, RMSNorm, SwiGLU, hybrid sliding-window/causal attention, sparse Top-2 routing with a shared expert, and auxiliary load-balancing loss—in a clean, readable implementation.

> **Scope Note:** This is an educational implementation inspired by DeepSeek's MoE design, not a reproduction of DeepSeek-V3 or DeepSeek-V4. The GPT-2 BPE tokenizer is used solely for text-to-ID conversion; no pretrained GPT-2 weights are loaded.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Architecture Overview](#architecture-overview)
3. [Technical Architecture](#technical-architecture)
4. [Model Specifications](#model-specifications)
5. [Training and Evaluation](#training-and-evaluation)
6. [Installation and Execution](#installation-and-execution)
7. [Results and Demonstration](#results-and-demonstration)
8. [Limitations and Future Improvements](#limitations-and-future-improvements)
9. [Credits and Acknowledgements](#credits-and-acknowledgements)

---

## Project Structure

```text
DEEPSEEK/
├── model.py                     # RMSNorm, RoPE, CausalSelfAttention, SwiGLUExpert, SparseMoE, MiniDeepSeekMoE
├── train.py                     # TinyStories tokenization, FP16 training loop, validation, checkpointing
├── generate.py                  # Autoregressive text generation (temperature + top-k sampling)
├── inspect_router.py            # Per-layer, per-token Top-K expert routing inspection
├── Mini_DeepSeek_MoE_T4.ipynb   # Google Colab notebook for end-to-end execution
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## Architecture Overview

The model (`MiniDeepSeekMoE` in `model.py`) is a 6-layer pre-norm decoder-only Transformer. Each layer pairs causal self-attention (alternating between local sliding-window attention and full causal attention) with a sparse Mixture-of-Experts feed-forward block.

```mermaid
flowchart TD
    A["Input Tokens [B, T]"] --> B["Token Embeddings [B, T, 256] (Weight-Tied)"]
    B --> C["Transformer Layers (6x Pre-Norm Blocks)"]

    subgraph Block ["Inside Each Transformer Block"]
        direction TB
        N1["RMSNorm"] --> ATT["Causal Self-Attention + RoPE<br/>(Even layers: 64-token window | Odd layers: full causal)"]
        ATT --> R1["Residual Add"]
        R1 --> N2["RMSNorm"]
        N2 --> MOE["MoE Routing: Linear (256 → 4) → sqrt(softplus(logits))"]
        MOE --> TOP2["Top-2 Routed SwiGLU Experts<br/>(Sparse Dispatch + Weighted Sum)"]
        N2 --> SH["1 Shared SwiGLU Expert<br/>(Always Active)"]
        TOP2 --> SUM["Combine Outputs"]
        SH --> SUM
        SUM --> R2["Residual Add"]
    end

    C --> Block
    Block --> FN["Final RMSNorm"]
    FN --> OP["Output Projection (LM Head, Tied with Embeddings) [B, T, 50257]"]
    OP --> NTP["Next Token Prediction (Logits + Mean Aux Loss)"]
```

---

## Technical Architecture

### 1. Decoder-Only Transformer
The backbone (`MiniDeepSeekMoE`) embeds token IDs into 256-dimensional vectors, passes them through 6 `TransformerBlock` layers using pre-norm residual connections (`x = x + sublayer(RMSNorm(x))`), applies a final `RMSNorm`, and projects back to the vocabulary logits. Input embeddings and `lm_head` share weights (`lm_head.weight = token_embedding.weight`), saving 12.87M parameters.

### 2. RMSNorm
`RMSNorm` normalizes hidden states by their root-mean-square without subtracting the mean or adding a bias term, reducing computation compared to LayerNorm. Calculations are cast to FP32 internally (`x.float()`) for numerical stability under FP16 mixed precision.

### 3. Rotary Positional Embeddings (RoPE)
`apply_rope` encodes relative token positions by rotating pairs of query and key dimensions by position-dependent angles (base `10000`, computed in FP32). This eliminates the need for learned positional embedding tables.

### 4. Sliding-Window and Full Causal Attention
`CausalSelfAttention` projects `x` into Q, K, and V across 8 heads (`head_dim = 32`), applies RoPE to Q and K, and computes attention via `F.scaled_dot_product_attention`. Layers alternate attention patterns:
- **0-indexed even layers (0, 2, 4):** Sliding-window causal attention (`window_size = 64`), restricting each token to itself and the preceding 63 tokens via an explicit boolean mask.
- **0-indexed odd layers (1, 3, 5):** Full causal attention (`is_causal=True`) over the entire context window.

### 5. SwiGLU Activation
Each expert (`SwiGLUExpert`) uses a gated feed-forward network with no biases:
$$\text{Expert}(x) = W_{\text{down}}\big(\text{SiLU}(W_{\text{gate}}x) \odot W_{\text{up}}x\big)$$
mapping `256 → 512 → 256`.

### 6. Mixture of Experts (MoE) & Top-2 Routing
`SparseMoE` replaces the standard dense FFN in every Transformer block:
- A bias-free linear router (`256 → 4`) scores each token across 4 routed experts.
- Logits are transformed via an affinity function `torch.sqrt(F.softplus(router_logits.float()))`, and `torch.topk(..., k=2)` selects the top 2 experts per token.
- The top-2 affinity values are normalized to sum to 1 (`top_weights`).

### 7. Shared Expert
Alongside the 4 routed experts, `SparseMoE` includes 1 always-active `shared_expert` (`SwiGLUExpert`) that processes every token. Its output is summed with the weighted routed expert outputs, allowing the shared expert to capture common syntactic/linguistic patterns while routed experts specialize.

### 8. Sparse Expert Computation
Rather than running all experts on all tokens and masking, `SparseMoE` groups tokens by assigned expert using `torch.where(top_indices == expert_id)` and `index_select`. Experts with zero assigned tokens are skipped, and outputs are accumulated back via `index_add`.

### 9. Auxiliary Load-Balancing Loss
To prevent router collapse (where all tokens route to a single expert), each `SparseMoE` layer computes a Switch-Transformer-style auxiliary loss:
$$\mathcal{L}_{\text{aux}} = N \sum_{i=1}^{N} f_i \cdot P_i$$
where $N = 4$ is the number of routed experts, $f_i$ is the fraction of Top-K slots assigned to expert $i$, and $P_i$ is the mean router softmax probability for expert $i$. The mean auxiliary loss across all 6 layers is added to the language modeling loss with coefficient `0.01`.

---

## Model Specifications

All values below are verified directly against `model.py` and `train.py`:

| Parameter / Component | Value |
|---|---|
| Architecture | Decoder-only Transformer with Sparse MoE |
| Total Parameters | 26,244,608 (~26.24M) |
| Active Parameters per Token | ~21.53M (embeddings + attention + 2 routed + 1 shared expert) |
| Transformer Layers (`n_layers`) | 6 |
| Embedding Dimension (`d_model`) | 256 |
| Attention Heads (`n_heads`) | 8 (`head_dim = 32`) |
| Expert FFN Hidden Dimension (`d_ff`) | 512 (SwiGLU) |
| Routed Experts per Layer (`num_experts`) | 4 |
| Active Routed Experts per Token (`top_k`) | 2 |
| Shared Experts per Layer | 1 (always active) |
| Context Length (`max_seq_len`) | 256 tokens |
| Sliding Window Size | 64 tokens (alternating layers) |
| Vocabulary Size | 50,257 (GPT-2 BPE tokenizer, weight-tied) |
| Dropout | 0.0 |
| Training Dataset | `roneneldan/TinyStories` (first 100,000 stories) |
| Training Environment | Google Colab Tesla T4 (16 GB VRAM) |

---

## Training and Evaluation

### Training Pipeline (`train.py`)
1. **Dataset Preprocessing & Tokenization:** Loads the first `100,000` stories from `roneneldan/TinyStories`, tokenizes each with the GPT-2 tokenizer (`max_length=512`, appending `eos_token_id`), and concatenates them into a flat `int32` token stream (`21,621,154` tokens in the recorded run) to halve host RAM usage. The stream is split **95% train / 5% validation**.
2. **Optimizer & Learning Rate:** `AdamW` with a constant learning rate of `3e-4`, $\beta_1 = 0.9$, $\beta_2 = 0.95$, and weight decay `0.1`.
3. **Gradient Accumulation:** Micro-batch size of `4` sequences (`seq_len = 256`) with `4` gradient accumulation steps, yielding an effective batch size of `16` sequences (`4,096` tokens per optimizer step) for `2,000` steps (~8.19M tokens seen).
4. **Mixed Precision & Memory Optimization:** Uses `torch.autocast` (`float16`) with `GradScaler`, gradient clipping at max norm `1.0`, TF32 matmul enabled, and PyTorch gradient checkpointing (`use_reentrant=False`) across Transformer blocks.
5. **Loss Function:** Cross-entropy loss (computed in FP32) plus `0.01 * aux_loss`.
6. **Validation Process:** Every `250` steps, `evaluate()` averages the total loss (`lm_loss + 0.01 * aux_loss`) over `20` random batches from both train and validation splits and computes validation perplexity (`exp(val_loss)`).

### Evaluation Metrics
- **Validation Loss (`2.53`):** Measures cross-entropy prediction error on held-out validation tokens (plus the ~0.01 auxiliary balancing term). Lower values indicate more accurate next-token probability distributions.
- **Validation Perplexity (`12.5`):** Defined as $\exp(\text{validation loss})$. A perplexity of `12.5` means the model's average uncertainty per next token is equivalent to choosing uniformly among roughly 12–13 candidate tokens out of the 50,257-token vocabulary.

---

## Installation and Execution

### 1. Clone the Repository
```bash
git clone https://github.com/rajadityaaa/DEEPSEEK.git
cd DEEPSEEK
```

### 2. Install Dependencies
From `requirements.txt` (`torch>=2.2`, `transformers>=4.45`, `datasets>=2.20`, `numpy`, `tqdm`):
```bash
pip install -r requirements.txt
```

### 3. Train the Model
> **Note:** `train.py` requires a CUDA-capable GPU and defaults `--save_dir` to `/content/drive/MyDrive/mini_deepseek_checkpoints` (for Google Colab). For local runs, specify `--save_dir ./checkpoints`.

```bash
# Quick smoke test
python train.py --num_stories 10000 --max_steps 50 --eval_interval 25 --save_dir ./checkpoints

# Full training run (default hyperparameters)
python train.py --num_stories 100000 --max_steps 2000 --batch_size 4 --grad_accum 4 --seq_len 256 --save_dir ./checkpoints
```

### 4. Generate Text
```bash
python generate.py \
  --checkpoint ./checkpoints/mini_deepseek_moe_t4.pt \
  --prompt "Once upon a time" \
  --max_new_tokens 100 \
  --temperature 0.8 \
  --top_k 40
```

### 5. Inspect Expert Routing
```bash
python inspect_router.py \
  --checkpoint ./checkpoints/mini_deepseek_moe_t4.pt \
  --text "I am learning machine learning and Python."
```

You can also run the full workflow in Google Colab using `Mini_DeepSeek_MoE_T4.ipynb`.

---

## Results and Demonstration

### Training Results (Tesla T4, 2,000 Steps)

| Step | Train Loss | Validation Loss | Validation Perplexity |
|---:|---:|---:|---:|
| 250 | 3.779 | 3.824 | 45.76 |
| 500 | 3.300 | 3.278 | 26.53 |
| 750 | 3.005 | 2.844 | 17.18 |
| 1000 | 2.838 | 2.824 | 16.85 |
| 1250 | 2.747 | 2.734 | 15.39 |
| 1500 | 2.608 | 2.530 | 12.55 |
| 1750 | 2.568 | 2.554 | 12.85 |
| **2000** | **2.539** | **2.529** | **12.54** |

- **No Overfitting:** Train (`2.539`) and validation (`2.529`) losses remain closely aligned, as the 2,000-step run covers ~8.19M tokens (~0.4 epochs of the 20.5M-token training split).
- **Balanced Routing:** The auxiliary loss remained near `1.00–1.01` throughout training, indicating even token distribution across all 4 experts without router collapse.

### Sample Text Generation
*Pending: Run `generate.py` against a saved checkpoint and record actual generated story samples here.*

### Expert Routing Visualization
*Pending: Run `inspect_router.py` against a saved checkpoint and record actual per-layer Top-2 expert assignments and gate weights here.*

---

## Limitations and Future Improvements

### Current Limitations
- **Small Model Capacity:** At 26.24M parameters (nearly half in the GPT-2 embedding table), representational capacity is limited.
- **Narrow Dataset & Short Training:** Trained on 100k TinyStories examples for 2,000 steps (~8.19M tokens), limiting generalization outside simple narrative text.
- **No Production Inference Optimization:** Autoregressive generation in `generate.py` recomputes the full context window at each step without a KV cache.
- **Simplified Architecture:** Does not implement DeepSeek-V3/V4 features such as Multi-head Latent Attention (MLA), Multi-Token Prediction (MTP), auxiliary-loss-free bias-based load balancing, or distributed expert parallelism.

### Future Improvements
- **Dense vs. MoE Baseline:** Train a parameter-matched or FLOP-matched dense Transformer on the same data to quantify MoE efficiency gains.
- **Learning Rate Scheduling:** Add linear warmup and cosine decay to reduce step-to-step loss variance and improve final convergence.
- **Expert Specialization Analysis:** Systematically analyze token-to-expert assignments across parts of speech, punctuation, and syntactic roles.
- **Training Curve Visualization:** Log step-level metrics and plot loss/perplexity/auxiliary loss curves.
- **Expanded Evaluation & Scaling:** Evaluate generation quality across diverse prompts and scale training duration and expert counts (e.g., 8 routed experts, Top-2).

---

## Credits and Acknowledgements

- **Repository Maintainer:** [rajadityaaa](https://github.com/rajadityaaa) — repository hosting, organization, and technical documentation ([github.com/rajadityaaa/DEEPSEEK](https://github.com/rajadityaaa/DEEPSEEK)).
- **Original Implementation & Inspiration:** Based on the educational `mini_deepseek_moe_t4` PyTorch implementation (original upstream repository/author not specified in the source files) and inspired by DeepSeek-AI's *DeepSeekMoE* and *DeepSeek-V3* architectures.
- **Dataset & Tooling:** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (Eldan & Li, 2023), [PyTorch](https://pytorch.org/), and [Hugging Face Transformers & Datasets](https://huggingface.co/).
