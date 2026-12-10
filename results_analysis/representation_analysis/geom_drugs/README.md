# GEOM-Drugs representation analysis

Use the [shared analysis entry point](../../../README.md#representation-analysis) with `task` set to `geom_drugs`. Run the following command from the repository root:

```bash
python results_analysis/run_analysis.py analysis_config.json --stage all
```

The source ID is the position of a conformer block in `geom_drugs_1.npy`. The first 10% of the permutation forms the validation split and the next 10% forms the test split, rounding each count down. Training uses the remainder.

The denoiser receives the full structure including hydrogen. Analysis reads raw features for C, N, O, F, P, S, Cl and Br and for ordered pairs of distinct atoms in that set. Each eligible molecule must contain at least two such atoms. The atom probe predicts atomic number. The bond probe uses positive bond orders inferred from clean coordinates after pair sampling.

The `targets` stage encodes the selected test molecules with UniMol2 for CKNNA. Use the same extraction batch size across models because the noise depends on batch order. Use a fresh output directory for each run. The final `metrics/results.json` records sample counts, model provenance, individual scores and summaries across noise seeds.
