The implementation is a public GitHub repository, https://github.com/VritikaMalhotra/CMPE_295A, with every member's work on named branches merged through pull requests. The work described in this report is on the branch *m3-damage-runs*, to be merged into *main* at the end of the milestone. Every result file records the commit of the code that produced it, so any number in this report can be traced to the code version and the run directory it came from.

The repository is organized by function:

- **testbed/**: the measurement system of Chapter 2: benchmark adapters (C1), the episode runner (C2), the llama.cpp backends and repairs (C3, C7), the simulated-user cache (C4), the step logger (C5), the failure classifier (C6), the cost profiler (C9), statistics (C10), and the experiment registry with its one-command entry point (C11).
- **configs/**: one YAML file per experiment. The registry expands a file into run specifications, each with a stable identifier, and hashes the set; the hashes of the confirmatory experiments are recorded in the pre-registration.
- **slurm/** and **apptainer/**: cluster jobs (llama.cpp builds, model conversion, array runs with walltime requeue, the simulated-user service, QAD training) and the container recipes.
- **train/**: the QAD training pipeline (C8) and the export of trained models to GGUF files with a code-level check.
- **scripts/** and **analysis/**: submission helpers, model and calibration checks, the labeling kit, damage tables, figures and the registered statistical tests.
- **results/**: machine-readable outputs (model manifests with checksums, KL checks, damage previews, test results). Figures and tables in the reports are generated from these files.
- **tests/**: unit and property tests, run in continuous integration on every push together with a small end-to-end episode on the CPU backend.
- **docs/**: the cluster guide, decision log, pre-registration, milestone tracking and result notes; **meetings/**: advisor and team meeting notes; **labels/**: the blank rater sheets for the failure-label study.

To reproduce a run, a member clones the repository on the CoE HPC login node, builds the pinned llama.cpp commit and the model files with the jobs in *slurm/* (as listed in *docs/cluster.md*), and submits an experiment with *python -m testbed.run +experiment=<name>*, which writes a Slurm array job and a report job. Runs are resumable: an episode counts as finished only when its record exists, so resubmitting the same command continues where a job stopped.
