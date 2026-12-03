# SCOPE-FD standalone submission

This is an anonymized, self-contained slice of the SCOPE simulator. It contains the runtime needed for SCOPE-FD, its principal comparison methods, the canonical experiment entry point, and the experiment setup files used for the recent Fashion-MNIST, CIFAR-100, and T4 campaigns.

The default layout is:

```
code/
  csfl_simulator/       Python package
  presets/methods.yaml  method registry
  experiments/          runners and experiment setup files
  requirements.txt
  colab_experiment.ipynb
  SCOPE_FD_FINAL_29Nov_results.zip
```

The recent CIFAR-100 matrix is `experiments/resubmission_jobs.csv`. Run one row at a time with `experiments/run_seed_bundle.py`; it resumably writes one JSON result per method and `bundle_summary.json` into the requested output directory. The CSV carries the complete setup parameters. The direct Colab notebook uses the simpler one-row entry point.

The earlier Fashion-MNIST/T4 matrices are `experiments/t4_campaign_jobs.csv` and `experiments/t4_mechanism_jobs.csv`. `T4_campaign.md`, `run_pair.py`, `t4_bundle.py`, `t4_job.py`, and `t4_report.py` are retained for their setup and verification details.

To use it on Colab without cloning the repository, upload this entire `code` directory, install `requirements.txt`, then run `colab_experiment.ipynb`. The notebook's `--repo` default is this package directory containing `csfl_simulator`; it is not an external URL or repository.
