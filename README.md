# SATPool

Official implementation for **SATPool: Spectral Attention Token Pooling for holistic
long-document representation**. SATPool pools token representations from independently
encoded chunks with linear attention followed by spectral token compression (STC). The
encoder stays frozen; only the pooling module and task-specific head are trained.

The code supports the four evaluation settings used in the submission:

- Long-document classification: 20 Newsgroups and EURLEX
- Text RAG: Natural Questions (NQ) and HotpotQA
- Multimodal RAG: OKVQA and EVQA
- Long-context factuality consistency

## Installation

Use Python 3.10 or later. Install a PyTorch build appropriate for your CUDA runtime,
then install the project dependencies:

```bash
pip install -r requirements.txt
```

## Quick start

```bash
# Classification
python run_classification.py --dataset 20news --model bert --mode sat --K 4

# Build NQ/HotpotQA Wikipedia subsets, then train a text retriever
python wiki_id.py
python run_rag.py --dataset nq --model bert --mode sat --K 4

# Multimodal retrieval (after downloading the image data)
python run_multimodal_rag.py --dataset okvqa --model clip --mode sat --K 4 \
  --image_root /path/to/coco/images
```

`--mode sat` selects the complete method. `stc`, `mean`, `cls`, `maxp`, and `lc`
select the corresponding ablations/baselines where supported. Add `--wandb` only if
Weights & Biases has been configured.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | SATPool, STC, retrievers, classifier, generator, factuality model |
| `run_classification.py` | Long-document classification |
| `run_rag.py` | Text retrieval-augmented generation |
| `run_multimodal_rag.py` | Vision-language retrieval-augmented generation |
| `run_factuality.py` | Factual consistency evaluation |
| `wiki_id.py` | NQ/HotpotQA Wikipedia-subset preparation |
| `preprocessing_summarizer.py` | Passage summarization/cache preparation |

No datasets, checkpoints, caches, or experiment logs are committed. See
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the paper-oriented configurations and
data/runtime notes.

## Citation

```bibtex
@inproceedings{jung2026satpool,
  title={SATPool: Spectral Attention Token Pooling for Holistic Long-Document Representation},
  author={Hoin Jung and Xiaoqian Wang},
  year={2026}
}
```

Please update the venue and bibliographic key when the final publication details are available.
