# Methodology

The primary global temporal split selects users with at least five pre-validation transactions. It deduplicates interactions and encodes users and products, then constructs a warm catalog and novel warm targets. V4 optimizes pairwise BPR loss with stochastic updates. The V5 contextual model and BPR Control V5 warm-start from V4. The contextual branch uses season and activity compatibility and contextual negative sampling. Its final validation scoring uses v5_ca_half_embedding.

The temporal audit compares popularity windows using Top-100 overlap, Jensen–Shannon divergence, and Spearman correlation. Uniform continuation, Recent90 and Recent180 are separate runs. Recent90 reweights recency while retaining older history and updates latent factors and item biases with context parameters frozen.

The hybrid standardizes candidate CA-BPR scores after masking and adds the normalized train-only Item-KNN prior at weight 8. Tail-6 obtains the prior from at most six latest distinct purchased products. Tuning of original and Tail-4/6/8/10/12 uses a locked multiobjective guardrail before confirmation. Rankings mask previously consumed items and use Top-K after fusion.

The final evaluation compares six models and same-parameter context ablations on the same validation cohort. Accuracy and exposure metrics, paired significance, and month-level summaries are archived. The historical four-season backtest trains a separate baseline, matched control, and contextual model with the 2019-03-01 cutoff and evaluates through February 2020.
