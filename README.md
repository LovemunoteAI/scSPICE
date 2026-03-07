# scSPICE

**scSPICE** (**S**ingle-cell & **S**patial **P**rofile **I**ntegration for **C**ell-State **E**mbeddings) is a large-language-model–inspired, training-free framework for **zero-shot integration of single-cell and spatial transcriptomic data**.

Built on **frozen attention backbones** with lightweight **task-adaptive fusion layers**, scSPICE aligns dissociated single-cell profiles with spatial transcriptomic spots through **semantic similarity constraints**, enabling robust generalization to **unseen tissues, cell types, and platforms without retraining**.

---

## Overview

Integrating dissociated single-cell profiles with spatial transcriptomic data remains challenging because of domain shifts, platform differences, and the absence of paired supervision across datasets. scSPICE addresses this problem with a **training-free, zero-shot framework** that leverages frozen attention-based backbones and lightweight fusion modules to align the two modalities in a shared embedding space.

The framework is designed to preserve biologically meaningful cell-state structure while remaining robust to **technical batch effects**, **cross-platform variation**, and **unseen tissue contexts**.

---

## Method Summary

scSPICE proceeds in three stages:

### 1. Sparse spot-to-cell alignment
scSPICE first constructs **sparse alignments** between spatial transcriptomic spots and dissociated single-cell profiles in a universal embedding space. These alignments are used to initialize latent representations.

### 2. Iterative embedding refinement
The initialized embeddings are then iteratively refined to mitigate **domain and platform shifts** while enforcing **spatial smoothness** and **neighborhood consistency**.

### 3. Dense cross-modality alignment
Finally, scSPICE applies **dense cross-modality alignment constraints** to reconcile **biological variation** and **technical batch effects** while preserving **local spatial structure**.

---

## Key Features

- **Training-free** framework for zero-shot integration
- **LLM-inspired architecture** with frozen attention backbones
- Supports **cross-tissue, cross-cell-type, and cross-platform generalization**
- Preserves **local spatial organization**
- Reduces **domain shift** and **technical batch effects**
- Enables **semantic alignment** between single-cell and spatial transcriptomic profiles

---

## Installation

Clone the repository:

```bash
git clone https://github.com/LovemunoteAI/scSPICE.git
cd scSPICE
```

## Usage

Run the main script with:

```bash
python run_train.py
```
