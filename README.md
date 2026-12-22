# Unseen compounds

**How much harder is it to predict adsorption for a compound the model has never seen?**

I ran one regression model under two validation protocols. Holding out entire compounds increased mean absolute error (MAE) from **1.30 to 2.23 mg/g**. Error rose for 21 of 24 compounds. Those are simulated results for seed 42. All data are generated locally.

![One pair of errors per synthetic compound. The unseen-compound error is higher for 21 of 24 compounds.](results/validation.png)

## Why the split matters

Imagine measuring one compound at eight concentrations and six pH levels. A random split can put 47 measurements in training and leave the last one for testing. The compound's properties give the model a way to recognize it, even without its name.

The experiment uses 24 compounds and 48 observations per compound. Both protocols fit 24 extra-trees regressors with 64 trees each. Each fit uses 1,104 training rows and 48 test rows. Every row gets one out-of-fold prediction.

| Split | What the error estimates |
| --- | --- |
| Shuffled rows | Performance at new conditions for compounds represented in training |
| Leave one compound out | Performance when every measurement of the test compound is withheld |

## How the data work

Each compound gets a simulated pKa, logP and a hidden capacity factor. A saturating response curve maps concentration and pH to uptake. The model sees pH, concentration, pKa and logP. The hidden factor creates variation between compounds that those features cannot fully explain.

The size of the gap depends on that assumption. To test it, change the lognormal spread in [measurements](experiment.py) from 0.22 to 0 and rerun with the same seed. The curves are illustrative and have no calibration to laboratory observations.

## Reproduce the figure

Use Python 3.12. From this directory run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py
python experiment.py --seed 17 --out results-17
```

[Read the code](experiment.py) · [Compare all 24 errors](results/mae.csv) · [Inspect split and leakage tests](test_experiment.py)
