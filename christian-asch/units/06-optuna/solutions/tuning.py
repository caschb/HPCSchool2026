"""Solución de referencia: un espacio condicional, poda por época y una sola medición en prueba."""

import optuna

from course_hpc.cifar import train_and_score


def suggest_params(trial: optuna.Trial) -> dict:
    optimizer = trial.suggest_categorical("optimizer", ["adamw", "sgd"])
    params = {
        "optimizer": optimizer,
        "width": trial.suggest_int("width", 16, 64, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        "augment": trial.suggest_categorical("augment", [False, True]),
    }
    if optimizer == "adamw":
        params["lr"] = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
    else:
        params["lr"] = trial.suggest_float("lr", 1e-3, 1.0, log=True)
        params["momentum"] = trial.suggest_float("momentum", 0.0, 0.99)
    return params


def objective(trial: optuna.Trial, **options) -> float:
    def report(epoch: int, accuracy: float) -> None:
        trial.report(accuracy, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    result = train_and_score(**suggest_params(trial), on_epoch=report, **options)
    return result["accuracy"]["validation"]


def final_test_result(study: optuna.Study, **options) -> dict:
    return train_and_score(**study.best_params, evaluate=("test",), **options)
