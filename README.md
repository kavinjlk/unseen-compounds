# Can a model predict adsorption for a new compound?

A model can fill in missing points on a familiar curve and still struggle with an entirely new one. This Python benchmark tests both tasks with **the same 300 synthetic observations and the same training budget**.

![Mean absolute error increased for all four models when tested on unseen compounds.](results/comparison.png)

In this run, support vector regression led on random rows. Its mean absolute error rose from **0.0264 to 0.0960** when each compound was withheld in full. Boosted trees then had the lowest error at **0.0916**. If the intended use is screening new compounds, the second test is the relevant one.

## Explore the result

Download and open [the interactive report](results/adsorption-explorer.html) locally in a browser. It runs offline. Select a model, click **Show largest increase**, then switch compounds to see whether the gap persists. Each dot is a synthetic observation. Hover over a dot to read both predictions.

| Model | Random row MAE | Unseen compound MAE | Error ratio |
| --- | ---: | ---: | ---: |
| Boosted trees | 0.0379 | 0.0916 | 2.42× |
| Random forest | 0.0461 | 0.0927 | 2.01× |
| Support vector regression | 0.0264 | 0.0960 | 3.63× |
| Neural network | 0.0449 | 0.1121 | 2.50× |

The ratio divides unseen-compound MAE by random-row MAE using unrounded values. Lower MAE is better. These values describe one simulation with seed 71. With just twelve artificial compounds, small differences in rank could easily change under another draw.

## Why the split matters

Each compound has an unobserved contribution to its saturation capacity. On a random split, the model can use nearby points with the same two descriptors to infer that contribution. On the unseen-compound split, that evidence disappears. The simulator deliberately creates this difficulty.

| Outer test | Training data per fold | Test data per fold |
| --- | --- | --- |
| Shuffled 12-fold | 275 observations across all 12 compounds | 25 observations from familiar compounds |
| Leave one compound out | 275 observations across 11 compounds | All 25 observations for the remaining compound |

For both tests, three inner folds keep compounds together and select between two settings per model using mean absolute error. A scikit-learn pipeline refits the scaler inside each split. The selected pipeline then fits the outer training set and predicts the held-out rows. This gives each observation exactly one prediction per model per protocol.

The table compares models on the same outer folds. An independent test set would be needed to evaluate a final model chosen from this table.

## Where the data come from

[benchmark.py](benchmark.py) generates all data from scratch. Each artificial compound has two independent descriptors drawn uniformly from −1 to 1, called a and b. The model receives these descriptors and the natural log of concentration. Compound IDs are used for splitting and reporting only.

The simulator uses the Langmuir saturation curve with dimensionless quantities.

```text
capacity Q = 1.4 + 0.35 a + uniform(−0.38, 0.38)   drawn once per compound
affinity K = exp(1.1 b)
uptake q   = Q K c / (1 + K c)
observed   = q × exp(normal(mean=0, standard deviation=0.035))
```

Each compound has 25 evenly spaced log concentrations from −3 to 3. The coefficients, descriptor distributions and noise are illustrative choices. All observations, including the noise, are generated from a seed. There are no experimental records, real molecular descriptors or pretrained weights. The predictions have no intended use in chemical design.

## Reproduce

Use Python 3.12 and run these commands from the project directory.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python run.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. To compare another simulation without replacing the default report, run `python run.py --seed 72 --out results-72`. Numerical results may vary slightly across platforms.

- [scores.csv](results/scores.csv) gives mean absolute error and root mean squared error over all 300 predictions per test.
- [predictions.csv](results/predictions.csv) pairs every synthetic point with the eight predictions used in the comparison.
- [selection.csv](results/selection.csv) records all 96 outer-fold hyperparameter choices.
- [test_benchmark.py](test_benchmark.py) checks coverage, separation of groups, reproducibility and whether changing held-out targets affects predictions.

## Public references

- [Langmuir (1918), The Adsorption of Gases on Plane Surfaces of Glass, Mica and Platinum](https://doi.org/10.1021/ja02242a004) provides the classical saturation model used to generate the curves.
- [Zhang, Zhong and Zhang (2020), Environmental Science & Technology](https://doi.org/10.1021/acs.est.0c02526) grouped data by adsorbent–adsorbate pair when training models on aqueous adsorption measurements.
- [Speksnijder et al. (2026), Journal of Hazardous Materials](https://doi.org/10.1016/j.jhazmat.2026.143508) evaluated whole-compound holdouts for a related task, predicting breakthrough in biochar columns.
- The implementation follows the public scikit-learn interfaces for [LeaveOneGroupOut](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneGroupOut.html), [GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html), [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html) and [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html). The [nested validation example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) explains the separation between tuning and evaluation.

The papers motivate the methods. All reported scores are generated by this demonstration.
