# Step 3 Report (Template)

## Dataset
- Number of PDFs: …
- Number of pages: …
- Train/Val/Test: …

## Methods
- Visual: CLIP ViT-L/14 (OpenCLIP)
- Text: all-MiniLM-L6-v2
- Fusion: alpha=0.7, beta=0.25, gamma=0.05
- Index: FAISS IVFFlat + HNSW quantizer

## Metrics (Test)
| Metric | Value |
|---|---|
| Recall@1 | … |
| Recall@5 | … |
| Recall@10 | … |

## Qualitative Examples
- True Positive cases: …
- Hard Negatives: …

## Notes & Next Steps
- Threshold tuning, title-block anchors, reranking…
