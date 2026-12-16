# Band Gap Predictor

Predicting the electronic band gap of inorganic materials from their chemical formula alone, using machine learning on 32,553 stable materials from the Materials Project.

## Why this matters

The band gap decides whether a material is a metal, a semiconductor or an insulator. Computing it with DFT takes hours per material. A model that predicts it from the formula in milliseconds can screen thousands of candidates before anyone runs a simulation.

## Results

| Model | MAE (eV) |
|:--|:--|
| Baseline (always predict the mean) | 1.40 |
| Random forest | 0.30 |
| Two stage (metal classifier + gap regressor) | 0.29 |

Metal vs non metal classification accuracy: 93.7%.

![Parity plot](parity_plot.png)

## Error analysis

| True gap range | Test materials | MAE (eV) |
|:--|:--|:--|
| 0 eV (metals) | 3,333 | 0.12 |
| 0 to 1 eV | 654 | 0.60 |
| 1 to 3 eV | 1,408 | 0.37 |
| 3 to 5 eV | 865 | 0.50 |
| 5 to 6 eV | 158 | 0.50 |
| above 6 eV | 93 | 0.84 |

Key findings:

1. Half the dataset are metals with a gap of exactly 0, which makes the overall MAE look better than it is. For non metals alone the error is closer to 0.45 eV.
2. The hardest materials are small gap semiconductors (0 to 1 eV), which sit on the border with metals and are sometimes misclassified. These are also the most useful for electronics.
3. Wide gap insulators (above 6 eV) are underpredicted because there are few training examples.

![Band gap distribution](gap_histogram.png)

## Feature importance

The most important feature was the melting point of the most common element in the formula. This is not causal: it acts as a proxy for having a non metal anion such as O, F, N or Cl, which usually means an ionic compound with a large gap. The second was the average number of d electrons, which flags transition metals.

## Comparison with published benchmarks

| Benchmark (Matbench v0.1) | Input | Data | Best MAE (eV) |
|:--|:--|:--|:--|
| mp_gap | Crystal structure | 106,113 DFT gaps | 0.156 |
| expt_gap | Formula only | 4,604 experimental gaps | 0.287 |
| This project | Formula only | 32,553 stable DFT gaps | 0.29 |

Structure based models do better because they can tell polymorphs apart, which a formula cannot. These numbers are not directly comparable: this project uses only stable materials and a single 80/20 split, while Matbench uses all materials and 5 fold cross validation. Source: matbench.materialsproject.org

## Limitations

1. Labels are DFT (PBE) band gaps, which underestimate experimental gaps. For example silicon is 0.61 eV in PBE versus 1.12 eV in experiment.
2. Only the formula is used, so polymorphs with the same formula but different structures cannot be told apart. I kept only stable materials to reduce this label noise.

## How to run

1. Create a virtual environment and install packages: `pip install -r requirements.txt`
2. Put your Materials Project API key in a `.env` file as `MP_API_KEY=...`
3. `python download_data.py` downloads the dataset to `data/materials.csv`
4. `python featurize.py` builds 132 Magpie composition features
5. `python train.py` runs the baseline, random forest, feature importances and parity plot
6. `python two_stage.py` runs the two stage model and the error analysis

## Tools

Python, pandas, scikit-learn, matminer, pymatgen, mp-api, matplotlib
