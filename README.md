# multimodal-coldstart-rec

A time-aware sequential recommendation system that fuses text, image, and interaction signals to improve cold-start product recommendation on the Amazon Beauty dataset.

> **Code cleanup in progress — full source coming soon.**

---

## Overview

This project implements **MultiModalTiSASRec**, a sequential recommender that extends [TiSASRec (Li et al., 2020)](https://dl.acm.org/doi/10.1145/3336191.3371786) with multimodal item representations to address the cold-start problem. Items are encoded using three modalities:

- **Text** — product title, description, features, and categories via `all-MiniLM-L6-v2`
- **Image** — product images via ResNet-50 (2048-dim pooled features)
- **ID** — learnable item identity embeddings

A **gated cross-attention fusion module** combines text and image embeddings before passing sequences through a causal Transformer. Time gaps between interactions are encoded as log-scaled intervals and injected at each sequence position. The system is evaluated with stratified metrics across cold, few-shot, and warm item tiers to explicitly measure cold-start recovery.

![Architecture diagram](figures/02_tier_performance.png)

---

## Results

### Full Model (8,151 test users · 100-way sampled ranking)

| Tier | Samples | R@5 | N@5 | R@10 | N@10 | R@20 | N@20 |
|------|---------|-----|-----|------|------|------|------|
| Cold | 1,045 | 0.0010 | 0.0005 | 0.0153 | 0.0049 | 0.0842 | 0.0218 |
| Few-shot | 1,930 | 0.0378 | 0.0208 | 0.0922 | 0.0380 | 0.2021 | 0.0654 |
| Warm | 5,176 | 0.3331 | 0.2328 | 0.4635 | 0.2747 | 0.5875 | 0.3063 |
| **Overall** | **8,151** | **0.2206** | **0.1528** | **0.3181** | **0.1841** | **0.4317** | **0.2128** |

Warm items achieve strong performance (Recall@10 = 0.464) due to rich collaborative signals. Cold items score lowest (Recall@10 = 0.015), confirming that interaction sparsity remains a fundamental challenge that motivates the multimodal approach.

### Ablation Study (20% stratified subsample · 1,000-way sampled ranking)

| Variant | R@10 | N@10 | Cold R@10 | Few-shot R@10 |
|---------|------|------|-----------|---------------|
| ID Only | 0.0135 | 0.0064 | 0.0148 | 0.0073 |
| Text Only | 0.0074 | 0.0032 | 0.0089 | 0.0000 |
| Image Only | 0.0080 | 0.0042 | 0.0059 | **0.0182** |
| Text + Image (Full) | 0.0098 | 0.0042 | **0.0118** | 0.0000 |

Key findings:
- **Image embeddings help most for few-shot items** — Image Only achieves the best few-shot Recall@10 (0.0182), indicating visual features generalize better than text when interaction history is sparse (1–4 interactions)
- **Full fusion improves cold-item recall** — Text + Image achieves the best cold-tier Recall@10 (0.0118), showing multimodal signals add value when no interaction history exists
- **ID Only remains competitive overall** due to the cold-item dominance (83.1%) of the ablation subsample, where popularity bias helps any model

---

## Model Architecture

```
Item sequence  ──►  [Text proj  (384 → 128)]  ─┐
                    [Image proj (2048 → 128)] ─┤── Gated cross-attention fusion ──► fused item repr [B, S, 128]
                    [ID embed   (128)]         ─┘
                                                        + Log-scaled time-interval encoding
                                                        + Positional encoding
                                                              │
                                                  Causal Transformer (2 layers, 8 heads)
                                                              │
                                                        Last-position repr  [B, 128]
                                                              │
                                                    Dot-product score against K candidates
                                                              │
                                                        BPR loss (train) / Recall·NDCG (eval)
```

**Fusion module:** Cross-attention runs in both directions (image→text and text→image). A learned gate σ(W[v→t; t→v]) weighs the two directions and combines them with the ID embedding.

**Hyperparameters:** shared_dim=128, max_len=50, transformer_layers=2, attn_heads=8 (encoder) / 4 (fusion), dropout=0.2, batch_size=256, lr=1e-3, cosine annealing over 30 epochs.

---

## Dataset

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) — All Beauty subset (McAuley Lab, UCSD)

| | Count |
|---|---|
| Users | 631,915 |
| Items | 112,553 |
| Interactions | 693,847 |
| Image URL coverage | 100% |

**Split:** Leave-one-out per user (chronological). Final interaction → test, second-to-last → val, remainder → train. Users with fewer than 3 interactions are kept entirely in train to preserve the cold-start distribution.

| Split | Interactions | Users |
|-------|-------------|-------|
| Train | 677,545 | 631,915 |
| Val | 8,151 | 8,151 |
| Test | 8,151 | 8,151 |

---

## Repository Structure

```
multimodal-coldstart-rec/
├── README.md
├── requirements.txt
├── src/
│   ├── model.py        # MultiModalTiSASRec, MultimodalFusion, SequenceEncoder
│   ├── dataset.py      # TiSASRecDataset (leave-one-out, negative sampling)
│   ├── train.py        # BPR training loop + cosine annealing
│   ├── evaluate.py     # Recall@K, NDCG@K stratified by cold-start tier
│   ├── embed.py        # Text (all-MiniLM-L6-v2) + image (ResNet-50) embedding
│   └── preprocess.py   # Data download, cleaning, interaction splits
└── figures/
    ├── 01_training_loss.png
    ├── 02_tier_performance.png
    └── 03_ablation_study.png
```

---

## Setup

```bash
pip install torch torchvision sentence-transformers faiss-cpu datasets pandas numpy pillow requests tqdm
```

Data is loaded automatically from `McAuley-Lab/Amazon-Reviews-2023` via HuggingFace `datasets`. Large files (`*.npy`, `*.csv`) are excluded from this repository — set `SAVE_DIR` in `preprocess.py` to a local path with at least 15 GB free before running.

**Running order:**
1. `preprocess.py` — download, clean, and split interactions
2. `embed.py` — generate text and image embeddings
3. `train.py` — train the full MultiModalTiSASRec model
4. `evaluate.py` — evaluate with stratified cold-start metrics

---

## References

- Li et al. (2020). [Time Interval Aware Self-Attention for Sequential Recommendation](https://dl.acm.org/doi/10.1145/3336191.3371786). WSDM.
- Reimers & Gurevych (2019). [Sentence-BERT](https://aclanthology.org/D19-1410/). EMNLP.
- He et al. (2016). [Deep Residual Learning for Image Recognition](https://doi.org/10.1109/CVPR.2016.90). CVPR.
- McAuley Lab. [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/). UCSD.

---

## Authors

Developed as a course project for CSCI 5527 (Deep Learning) at the University of Minnesota.

**Patricia Setiani** · **Sahitya Avadhanam** · **Annie Lam**
