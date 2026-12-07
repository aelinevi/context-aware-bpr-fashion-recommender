# Context-Aware Bayesian Personalized Ranking for Fashion Product Recommendation

Research notebooks and aggregate results for the undergraduate thesis *Context-Aware Bayesian Personalized Ranking untuk Rekomendasi Produk Fashion*. The study uses H&M Personalized Fashion Recommendations to evaluate contextual scoring, temporal adaptation, and item similarity for ranking products from implicit purchases.

The Rule-Based Context Module maps product material to season and product types to activity categories. Season and activity are proxies, rather than observations of weather or what a customer is doing. CA-BPR adds contextual embeddings and compatibility terms to latent-factor scores. The selected V5 configuration uses half embedding (gamma 0.5) and a rule multiplier of 1. BPR Control V5 is an additional matched comparator.

Recent90 fine-tunes latent factors and item biases with recency-aware sampling and gradients while retaining older history and freezing context parameters. The train-only Item-KNN graph uses binary interactions and cosine similarity, with up to 64 neighbors per product. KNN8 is the weight of the prior. Tail-6 uses up to six most recent distinct purchases as sources for that prior. The final model is **CA-BPR Recent90 + KNN8 + Tail-6**.

## Final evaluation

The locked evaluation uses 5,000 users, 6,819 eligible user-months, and 91,731 warm items before masking. It reports macro ranking metrics at K = 5, 10, and 20 and aggregate exposure at K = 10. Inference-only ablation and user-clustered inference use the same cohort, with 1,999 replications and Holm correction across 12 comparisons. No retraining, retuning, or test access occurred for this run. It reuses historical validation and is not an independent blind holdout.

| Model | Precision@10 | Recall@10 | F1@10 | NDCG@10 | HitRate@10 |
|---|---:|---:|---:|---:|---:|
| Pure BPR V4 | 0.002478 | 0.005631 | 0.003036 | 0.004310 | 0.023757 |
| CA-BPR V5 Joint | 0.003417 | 0.008073 | 0.004232 | 0.005658 | 0.031530 |
| CA-BPR Recent90 | 0.003916 | 0.009152 | 0.004869 | 0.006077 | 0.036222 |
| CA-BPR V5 Joint + KNN8 | 0.003740 | 0.010256 | 0.004859 | 0.007454 | 0.034902 |
| CA-BPR Recent90 + KNN8 | 0.004150 | 0.011357 | 0.005386 | 0.008093 | 0.037835 |
| CA-BPR Recent90 + KNN8 + Tail-6 | 0.004751 | 0.014318 | 0.006331 | 0.010244 | 0.042382 |

The final model has average train popularity 13,728.69, exposure Gini 0.993257, and catalog coverage 5.2839% (4,847 products). Values above are rounded from the [archived CSV](results/final_evaluation/CA_BPR_FINAL_6MODEL_ABLATION/01_6MODEL_SAME_COHORT.csv), where coverage is a proportion. Absolute accuracy remains low and aggregate coverage does not measure within-list diversity. The historical four-season backtest uses a different cutoff, fitted models, and catalog.

## Running the notebooks

Obtain the H&M data through its authorized distribution and place it outside this repository. Install the dependencies from [requirements.txt](requirements.txt), then follow data preparation, V4, V5, Item-KNN, temporal validation and Recent90, Tail-6, and final evaluation in that order. User, context, and backtest audits use the corresponding artifacts described in the [reproduction guide](docs/REPRODUCIBILITY.md). The [source mapping](docs/SOURCE_MAPPING.md) and [verification report](docs/VERIFICATION_REPORT.md) describe provenance and gaps.

The repository contains sanitized copies of original notebooks. Model checkpoint files, raw data, and individual-level results are excluded. The verification was static and did not rerun training.
