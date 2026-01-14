# CLaRa Latent Space Traversal Experiments

Exploring whether learned MLP operations on [CLaRa](https://huggingface.co/apple/CLaRa-7B-Instruct)'s compressed document vectors can find semantically related concepts.

**Result:** A tiny MLP achieves **50% accuracy** at finding WordNet hypernyms from vector pairs, vs **16% for naive averaging** — a **3.1x improvement** that generalizes to held-out test data.

![Training Curve](training_curve.png)

---

## What This Actually Means

- You can take two document vectors from a RAG-style compression system
- Apply a tiny learned MLP (788K params)
- Get a third vector that decodes to something semantically related ~50% of the time
- With degraded output quality (garbled names, artifacts)

**Not hierarchical structure:** CLaRa was trained on QA pairs, not taxonomy. Results likely reflect general semantic similarity + regression toward common words, not true hierarchy.

**But still noteworthy:** The embedding space IS navigable with learned operations. You can do crude "vector arithmetic" on compressed documents and get related concepts out. It generalizes to unseen inputs.

---

## Quick Start

```bash
# Clone and install dependencies
git clone https://github.com/jochiang/clara-latent-traversal
cd clara-latent-traversal
pip install torch transformers numpy tqdm nltk

# Download CLaRa model (requires ~14GB)
# The notebook handles this automatically via HuggingFace
```

Open `clara_latent_space_experiments.ipynb` in Jupyter to run the experiments.

**Requirements:**
- CUDA GPU with ~16GB VRAM (for CLaRa inference)
- Python 3.10+
- PyTorch 2.0+

---

## Key Results

### Progression of Approaches

| Approach | Accuracy | Notes |
|----------|----------|-------|
| Naive midpoint (full 65K dims) | ~20% | Attractor snapping, hallucination |
| Naive midpoint (PCA-64) | 0-10% | Too lossy — decoder produces garbage |
| Naive midpoint (PCA-128) | 20% | Still degraded |
| Naive midpoint (PCA-512) | ~20% | Coherent output preserved |
| Learned MLP in PCA-512 (400 pairs) | 4% | Severe overfitting (34% train) |
| **Learned MLP in PCA-512 (5K pairs)** | **50%** | **Generalizes to holdout!** |

### Final Comparison (same 100-sample holdout)

| Method | Accuracy |
|--------|----------|
| Naive PCA-512 midpoint | 16% |
| **Learned MLP** | **50%** |
| **Improvement** | **+34 points (3.1x)** |

---

## How It Works

### The Pipeline

1. **Compress** two input sentences with CLaRa → 65,536-dim vectors
2. **Project** to PCA-512 space (86.7% variance preserved)
3. **MLP traversal** predicts output vector from concatenated inputs
4. **Reconstruct** to full space, **decode** with CLaRa

### Key Finding: PCA Dimensionality Sweet Spot

| PCA Components | Variance Preserved | Output Quality |
|----------------|-------------------|----------------|
| 64 | 56.6% | Degraded, garbled artifacts |
| 128 | ~75% | Still degraded |
| **512** | **86.7%** | **Coherent output preserved** |

CLaRa's decoder is sensitive — it needs most latent dimensions to produce coherent output.

---

## The Null Hypothesis

**CLaRa was trained on QA pairs, not taxonomic relationships.** There's no reason hierarchical structure would be explicitly encoded.

The 50% accuracy likely reflects:
- General semantic similarity (related words cluster together)
- Co-occurrence patterns from training data
- Regression toward a centroid containing common/abstract words

### 3rd-Order Hypernym Test

We tested whether predictions extrapolate to 3rd-order hypernyms (never seen in training):

| Finding | Result |
|---------|--------|
| Model closer to 3rd-order than naive | 68% |
| Direction cosine (learned direction) | **0.52** |
| Centroid closer to 3rd-order than prediction | 86% |

**Conclusion:** The model learns the right DIRECTION toward abstraction but predictions cluster near centroid — both regression artifacts AND learned directional structure are present.

---

## Files

```
.
├── README.md
├── clara_latent_space_experiments.ipynb  # Main notebook
├── clara_utils.py                        # CLaRa loading/inference utilities
├── training_curve.png                    # Visualization
└── data/
    ├── medium_train.json                 # 5K training pairs
    ├── medium_test.json                  # 1K test pairs
    └── simple_test.json                  # 100 sample pairs for quick testing
```

---

## Technical Details

- **Model:** apple/CLaRa-7B-Instruct (16x compression)
- **Vector shape:** [16, 4096] = 65,536 dimensions
- **PCA reduction:** 512 components
- **Consolidator:** 2-layer MLP (788K params)
- **Training data:** WordNet-generated "I have a {noun}" pairs
- **Loss:** MSE against CLaRa-compressed hypernym targets

---

## Limitations

1. **Co-occurrence vs hierarchy** — Haven't isolated taxonomic relationships from corpus co-occurrence
2. **50% accuracy** — Plenty of room for improvement
3. **Only simple templates** — Tested on "I have a {noun}" format only
4. **Decoder entanglement** — Hard to separate embedding quality from decoder limitations

---

## What Would Actually Test This

This experiment poked at an off-the-shelf model trained for QA. To properly test whether compression models can encode navigable semantic structure:

1. **Train a compression model explicitly on taxonomic relationships** — not QA pairs
2. **Use a larger base model** — Mistral-7B is small by 2026 standards
3. **Requires significant compute** — training a 7B+ compression model isn't cheap

---

## Future Directions

**Control for co-occurrence** — design train/test splits that isolate taxonomic relationships from corpus statistics.

**Other semantic operations:**
- **Negation** — "like A but not B" as learned vector subtraction
- **Summarization** — compress N related vectors into one gist
- **Analogy** — "A is to B as C is to ?" in latent space

---

## Citation

If you use this code or findings:

```bibtex
@misc{clara-latent-traversal-2026,
  title={CLaRa Latent Space Traversal Experiments},
  author={Jonathan Chiang},
  year={2026},
  url={https://github.com/jochiang/clara-latent-traversal}
}
```

---

## License

MIT

---

*Research conducted using Apple's CLaRa model. The embedding space is navigable with learned operations — though whether that reflects semantic hierarchy or co-occurrence proximity remains to be determined.*
