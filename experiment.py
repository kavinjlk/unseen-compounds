"""Compare two validation questions on the same simulated adsorption measurements."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold, LeaveOneGroupOut


def measurements(seed=42, compounds=24):
    """Return predictors, simulated uptake and compound IDs. IDs are split keys only."""
    rng = np.random.default_rng(seed)
    ph, concentration = np.meshgrid([3, 4, 5, 6, 7, 8], np.geomspace(0.05, 12, 8))
    ph, concentration = ph.ravel(), concentration.ravel()
    features, targets = [], []
    for _ in range(compounds):
        pka = rng.uniform(3, 6)
        logp = rng.uniform(-1, 3)
        # An unmeasured property affects every observation of the same compound.
        capacity = (38 + 5 * logp) * rng.lognormal(0, 0.22)
        neutral = 1 / (1 + 10 ** (ph - pka))
        affinity = np.exp(0.45 * logp) * (0.15 + neutral)
        ratio = affinity * concentration
        uptake = capacity * ratio / (1 + ratio) + rng.normal(0, 0.65, ph.size)
        features.append(np.column_stack([ph, concentration, np.full(ph.size, pka),
                                         np.full(ph.size, logp)]))
        targets.append(np.maximum(0, uptake))
    return np.vstack(features), np.concatenate(targets), np.repeat(np.arange(compounds), ph.size)


def folds(groups, holdout, seed):
    if holdout:
        return LeaveOneGroupOut().split(groups, groups=groups)
    # Equal training-set sizes for both protocols because groups are balanced.
    return KFold(len(np.unique(groups)), shuffle=True, random_state=seed).split(groups)


def predict_oof(x, y, groups, holdout, seed, trees=64):
    """Every observation receives exactly one out-of-fold prediction."""
    predictions = np.full(len(y), np.nan)
    for train, test in folds(groups, holdout, seed):
        model = ExtraTreesRegressor(n_estimators=trees, random_state=seed, n_jobs=1)
        model.fit(x[train], y[train])
        predictions[test] = model.predict(x[test])
    if not np.isfinite(predictions).all():
        raise ValueError("Missing or non-finite prediction")
    return predictions


def run(seed=42):
    x, y, groups = measurements(seed)
    errors = []
    for holdout in (False, True):
        pred = predict_oof(x, y, groups, holdout, seed)
        errors.append([np.abs(pred[groups == g] - y[groups == g]).mean()
                       for g in np.unique(groups)])
    return np.array(errors).T


def plot(errors, path):
    import matplotlib.pyplot as plt

    colors = ['#00746b', '#b94620']
    fig, ax = plt.subplots(figsize=(10, 4.9), facecolor='white')
    fig.subplots_adjust(left=.08, right=.96, top=.73, bottom=.18)
    fig.text(.075, .90, 'What changes when the compound is new?', fontsize=19,
             weight='bold', color='#152b42')
    fig.text(.076, .815, 'Mean absolute error by compound   /   1,152 synthetic measurements',
             fontsize=11, color='#43566a')
    order = np.argsort(errors[:, 1])
    ix = np.arange(len(errors))
    ax.vlines(ix, errors[order, 0], errors[order, 1], color='#b9cad5', linewidth=2)
    for i, name in enumerate(['Random rows', 'Unseen compounds']):
        ax.scatter(ix, errors[order, i], s=42, zorder=3, color=colors[i],
                   label=f'{name}   {errors[:, i].mean():.2f} mg/g')
    ax.set_xticks(ix, [f'{k+1:02d}' for k in order], fontsize=8)
    ax.set_xlabel('Compound ID, ordered by error on unseen compounds', labelpad=10)
    ax.set_ylabel('MAE (mg/g)')
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', color='#e1e9ec')
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, colors='#43566a')
    ax.spines[:].set_visible(False)
    ax.legend(frameon=False, loc='upper left')
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path, default=Path('results'))
    args = parser.parse_args()
    errors = run(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'mae.csv').open('w', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['compound', 'random_row_mae', 'unseen_compound_mae'])
        for i, (random, held) in enumerate(errors, 1):
            writer.writerow([i, f'{random:.6f}', f'{held:.6f}'])
    plot(errors, args.out / 'validation.png')
    a, b = errors.mean(axis=0)
    print(f'Random rows: {a:.3f} mg/g | Unseen: {b:.3f} mg/g | Ratio: {b/a:.2f}x')
    print(f'Unseen error was higher for {int((errors[:,1]>errors[:,0]).sum())} compounds.')


if __name__ == '__main__':
    main()
