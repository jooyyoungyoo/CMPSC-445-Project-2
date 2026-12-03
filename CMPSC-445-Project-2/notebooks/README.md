# Notebooks

Scratch work and exploration go here (Colab notebooks are fine: download as `.ipynb` and commit).

- Prefix each notebook with its owner so you never edit the same one:
  `A_01_explore_election.ipynb`, `B_01_explore_features.ipynb`
- Charts you want in the report: save them to `report/figures/`.
- Anything the final pipeline needs belongs in `src/`, not in a notebook, so
  `python -m src.<script>` can rebuild every file from the raw data.
