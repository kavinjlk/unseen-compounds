# Reading the results

Start with [the interactive report](adsorption-explorer.html). Use **Download raw file** on GitHub, then open the HTML file in your browser. It works offline.

![Comparison of random-row and unseen-compound errors](comparison.png)

- [scores.csv](scores.csv) compares four regressors under both validation protocols. Lower errors are better.
- [predictions.csv](predictions.csv) contains 300 synthetic observations and out-of-fold predictions for each model and protocol.
- [selection.csv](selection.csv) records the hyperparameter selected in each of 96 outer fits.

To regenerate these files, run `python run.py` from the [project root](../). The default simulation uses seed 71.
