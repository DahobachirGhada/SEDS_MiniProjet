"""Log the loss curves of the final XGBoost model to W&B.

    python -m src.model.loss_curve

For each of the 5 cross-validation folds (grouped by country), the model is
trained with the final hyperparameters and its log loss is recorded after every
tree. The averages over the folds are logged. The test set is not used and the
saved model does not change.
"""
from __future__ import annotations

import numpy as np
import wandb
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from src.features import GROUP, TARGET
from src.model.monitoring import ENTITY, PROJECT
from src.model.predict import load_model, reference


def loss_curves() -> tuple[np.ndarray, np.ndarray]:
    """Average training and validation log loss after each tree."""
    saved = load_model()
    prepare, model = saved["model"][0], saved["model"][-1]
    df = reference()

    # Same split as in the notebook: the first part is the test set.
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_rows, _ = next(splitter.split(df, df[TARGET], groups=df[GROUP]))
    train = df.iloc[train_rows]

    train_losses, valid_losses = [], []
    for fit_rows, valid_rows in splitter.split(train, train[TARGET], groups=train[GROUP]):
        fit, valid = train.iloc[fit_rows], train.iloc[valid_rows]
        fold_prepare = clone(prepare)
        x_fit = fold_prepare.fit_transform(fit[saved["features"]])
        x_valid = fold_prepare.transform(valid[saved["features"]])
        fold_model = clone(model).set_params(eval_metric="logloss")
        fold_model.fit(x_fit, fit[TARGET], verbose=False,
                       eval_set=[(x_fit, fit[TARGET]), (x_valid, valid[TARGET])])
        history = fold_model.evals_result()
        train_losses.append(history["validation_0"]["logloss"])
        valid_losses.append(history["validation_1"]["logloss"])
    return np.mean(train_losses, axis=0), np.mean(valid_losses, axis=0)


def main() -> None:
    train_loss, valid_loss = loss_curves()
    params = {k: v for k, v in load_model()["model"][-1].get_params().items() if v is not None}
    with wandb.init(entity=ENTITY, project=PROJECT, name="xgboost-loss-curve",
                    job_type="loss-curve", config=params) as run:
        run.define_metric("trees")
        run.define_metric("*", step_metric="trees")
        for tree, (train_value, valid_value) in enumerate(zip(train_loss, valid_loss), start=1):
            run.log({"trees": tree, "train_loss": train_value, "validation_loss": valid_value})
    print(f"Training loss:   {train_loss[0]:.4f} -> {train_loss[-1]:.4f}")
    print(f"Validation loss: {valid_loss[0]:.4f} -> {valid_loss[-1]:.4f} "
          f"(lowest {valid_loss.min():.4f}, after {valid_loss.argmin() + 1} trees)")


if __name__ == "__main__":
    main()
