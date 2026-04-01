# Response to Reviewers

The editorial and reviewer comments are sincerely appreciated. The revised submission has been updated to address the methodological, theoretical, and reporting issues raised during review. The principal changes include:

1. correction of the block-height normalisation leakage issue in both code and manuscript text
2. addition of a real standalone NOS heuristic baseline
3. revision of the statistical-comparison language to remove overstatement
4. clarification of baseline configuration, storage-engine parity, and data availability
5. tempering of claims regarding optimality, generalisation, and sparsity-driven collapse

The point-by-point responses are provided below.

## Reviewer: Study Design

### Comment 1: Missing NOS-as-heuristic standalone baseline

Response:

A standalone NOS heuristic baseline has now been implemented and evaluated directly on the released benchmark pipeline. For this baseline, the score for a candidate pair is computed from the train-only graph using the Dice-style neighbourhood overlap, and a fixed threshold of 0.5 is applied for threshold-dependent metrics. The resulting performance is at chance level on both datasets:

- Elliptic: AUC 0.500, F1 0.000, AUPRC 0.500
- Custom Bitcoin dataset: AUC 0.500, F1 0.000, AUPRC 0.500

This result has been added to the revised manuscript tables and discussion. The revised text now makes the intended claim more precisely: NOS is useful as an internal structural prior for message aggregation, but it is not a competitive standalone final predictor under the temporal hold-out protocol used in this study.

Revision implemented in:

- Section VI, Elliptic and custom benchmark result tables
- Section VII-A, discussion of standalone NOS versus NOS-weighted message passing

### Comment 2: Possible confounding in CSV versus Parquet benchmarking

Response:

The manuscript has been revised to state explicitly that both CSV and Parquet benchmarks are queried through DuckDB 0.9.2, so that the execution engine is held constant. The revised text now clarifies that the CSV benchmark uses DuckDB's native CSV scanner and that the reported differences therefore reflect storage-format I/O and decoding effects rather than a comparison between different execution paradigms.

Revision implemented in:

- Section III-A, immediately before Table I

### Comment 3: Proposition 2 overstates variance-optimality

Response:

The proposition has been rewritten as a conditional result. The revised statement now makes clear that NOS-proportional weighting is variance-optimal only under the modelling assumption that neighbour-message variance is inversely proportional to structural overlap. An explicit remark has been added stating that this relationship is theoretically motivated for sparse UTXO graphs but is not directly measured in the present study. The wording has therefore been narrowed from universal optimality to conditional optimality.

Revision implemented in:

- Section IV, Proposition 2 and accompanying remark

### Comment 4: Cross-dataset generalisation was overstated

Response:

The manuscript now states explicitly that both datasets originate from the same underlying Bitcoin blockchain ledger. The revised interpretation is that the results support robustness across different Bitcoin UTXO graph constructions, temporal sampling windows, and node granularities, rather than broad cross-network or cross-domain generalisation. The conclusion and discussion have been updated accordingly.

Revision implemented in:

- Section VII-B
- Conclusion
- Abstract

### Comment 5: Sparse-regime explanation not causally validated

Response:

This concern is accepted. The manuscript now states clearly that the sparsity-based explanation for baseline collapse is an analytical and correlational interpretation rather than a causal demonstration. A limitation has been added stating that confirmation would require evaluation on denser Bitcoin subgraphs or artificially densified UTXO graphs and observing whether baseline performance recovers.

Revision implemented in:

- Section VII-D, limitations

## Reviewer: Reproducibility

### Comment 1: Wilcoxon signed-rank testing across seeds was overstated

Response:

The manuscript no longer presents the paired Wilcoxon results as formal cross-dataset significance evidence. The revised text states that the test is included only as descriptive paired-seed evidence across repeated random initialisations on a fixed temporal split. The table caption and interpretation have been updated accordingly. In the revised five-seed summaries, Holm-adjusted values are not presented as confirmatory significance claims.

Revision implemented in:

- Section VI-B
- Table IV

### Comment 2: Baseline hyperparameter tuning and configuration were not disclosed

Response:

A dedicated baseline-configuration paragraph has been added. The revised text now states the hidden dimensionality, learning-rate convention, dropout, early-stopping protocol, and the use of the same temporal split and negative-sampling procedure across all baselines. The manuscript also states that no additional baseline-specific hyperparameter search was conducted beyond the final released benchmark settings.

Revision implemented in:

- Section VI-A

### Comment 3: Custom dataset used fewer seeds than the primary benchmark

Response:

The revised manuscript now uses the same five-seed protocol for both the Elliptic and custom Bitcoin benchmarks, namely seeds 42, 52, 62, 72, and 82. This removes the earlier asymmetry between benchmark sections and yields a consistent reporting protocol across datasets.

Revision implemented in:

- Section VI-A
- Table V
- Table VI
- Abstract

### Comment 4: Independence assumption in Proposition 2 was unstated

Response:

An explicit assumption paragraph has been added after the proof sketch of Proposition 2. The revised text now states that the variance decomposition assumes zero covariance among neighbour representations, and it explains that positive covariance in real UTXO subgraphs weakens strict minimum-variance optimality. This issue is now presented as an approximation rather than as an implicit hidden condition.

Revision implemented in:

- Section IV, immediately after Proposition 2 proof sketch

### Comment 5: Data availability statement was inconsistent

Response:

The appendix wording has been corrected. The revised text now states that the repository is publicly available and includes the sampled custom-dataset identifiers, temporal strata boundaries, constructed graph artefacts, feature-engineering scripts, and seeded model artefacts reported in the revision.

Revision implemented in:

- Appendix A

## Reviewer: Additional Methodological Concerns

### Comment 1: Parquet was overclaimed as a scientific novelty

Response:

The contribution claim has been reframed. The revised manuscript now describes the Parquet-based storage layer as an engineering contribution that operationalises a known database principle within a blockchain graph-learning pipeline, rather than as a novel scientific discovery in itself.

Revision implemented in:

- Section III-A

### Comment 2: Temporal leakage in F01 block-height normalisation

Response:

This issue has been corrected in both the code and the manuscript. The benchmark pipeline now derives the F01 block-height normalisation bounds from the training split only, and validation and test values are clipped using those training-derived bounds. The corrected run log confirms this behaviour with the messages:

- "Feature standardisation fitted on training rows only"
- "F01 norm_block_height derived from training-split min/max and clipped to [0,1]"

The manuscript has also been updated to reflect this corrected preprocessing procedure.

Revision implemented in:

- `2. run_benchmark.py`
- Section III-C
- Appendix A, feature F01 description

### Comment 3: Findings were overgeneralised to broad financial transaction networks

Response:

The abstract, discussion, and conclusion now limit the claim to Bitcoin UTXO transaction graphs. The revised wording explicitly states that generalisation to account-based blockchains such as Ethereum, or to traditional financial transaction networks, is not established by the present evidence.

Revision implemented in:

- Abstract
- Section VII-B
- Conclusion

### Comment 4: Self-loop handling for sparse baselines was not clarified

Response:

The revised manuscript now states explicitly that self-loops were not added to the baseline adjacency matrices. The reason is also provided: the evaluation is intended to test the published architectures on the target UTXO graph as constructed, rather than after structural augmentation that could partially compensate for the sparsity regime being studied.

Revision implemented in:

- Section VI-A

## Additional Clarification on Mathematical Formulation

In addition to the reviewer-specific changes above, the mathematical exposition has been strengthened for clarity. The revised manuscript now:

- defines the neighbourhood sets and overlap numerator and denominator directly after Equation 1
- explains the purpose of the smoothed fallback in Equation 2
- distinguishes between the internal smoothed NOS definition used for support-graph construction and the standalone heuristic baseline used in the new experiment
- clarifies the interpretation of the top-m support graph in Equation 3
- explains the convex normalisation in Equation 4
- expands Proposition 2 with the optimisation objective, simplex constraints, and Lagrangian proof sketch

These revisions were made to improve reviewer-facing interpretability and to make each formula operationally transparent rather than only symbolically stated.

## Summary of Implemented Changes

The revised submission now includes:

- corrected train-only preprocessing for F01
- a real standalone NOS heuristic baseline
- revised Elliptic and custom benchmark tables using a consistent five-seed protocol
- descriptive rather than overstated Wilcoxon language
- clarified baseline configuration
- clarified storage-engine parity
- tempered claims regarding generalisation and theoretical optimality
- expanded mathematical explanation and explicit assumptions

The reviewer comments materially strengthened the submission, and the revised version has been updated accordingly.
