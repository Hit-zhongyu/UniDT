from __future__ import annotations

import math


class JointPlateauScheduler:
    def __init__(self, optimizer, patience=25, factor=0.5, min_lr=1e-5):
        if patience < 1 or not 0 < factor < 1 or min_lr <= 0:
            raise ValueError("Invalid joint plateau scheduler settings")
        self.optimizer = optimizer
        self.patience = int(patience)
        self.factor = float(factor)
        self.min_lr = float(min_lr)
        self.best_dti_pr_auc = -math.inf
        self.best_dta_rmse = math.inf
        self.bad_epochs = 0
        self.reductions = 0

    def step(self, dti_pr_auc, dta_rmse):
        if not math.isfinite(dti_pr_auc) or not math.isfinite(dta_rmse):
            raise ValueError(
                "Learning-rate scheduling requires finite validation metrics"
            )
        improved = dti_pr_auc > self.best_dti_pr_auc or dta_rmse < self.best_dta_rmse
        self.best_dti_pr_auc = max(self.best_dti_pr_auc, float(dti_pr_auc))
        self.best_dta_rmse = min(self.best_dta_rmse, float(dta_rmse))
        self.bad_epochs = 0 if improved else self.bad_epochs + 1
        previous = [group["lr"] for group in self.optimizer.param_groups]
        reduced = False
        if self.bad_epochs >= self.patience:
            for group in self.optimizer.param_groups:
                new_lr = max(group["lr"] * self.factor, self.min_lr)
                reduced = reduced or new_lr < group["lr"]
                group["lr"] = new_lr
            self.bad_epochs = 0
            self.reductions += int(reduced)
        return {
            "improved": improved,
            "bad_epochs": self.bad_epochs,
            "reduced": reduced,
            "previous_lrs": previous,
            "next_lrs": [group["lr"] for group in self.optimizer.param_groups],
            "best_dti_pr_auc": self.best_dti_pr_auc,
            "best_dta_rmse": self.best_dta_rmse,
        }

    def state_dict(self):
        return {
            key: getattr(self, key)
            for key in (
                "patience",
                "factor",
                "min_lr",
                "best_dti_pr_auc",
                "best_dta_rmse",
                "bad_epochs",
                "reductions",
            )
        }

    def load_state_dict(self, state):
        for key in self.state_dict():
            setattr(self, key, state[key])
