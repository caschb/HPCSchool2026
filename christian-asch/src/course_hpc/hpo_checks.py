"""Checks for the Optuna lesson's exercise, which learners write in a notebook cell.

Each ``check_*`` function raises ``AssertionError`` with an explanation when a
part is wrong; ``check_tuning`` runs all of them and reports part by part.
The unit's pytest checks call the same functions on the reference solution.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager

import optuna
from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
from optuna.trial import TrialState

from course_hpc.cifar import download_cifar, train_and_score

# Tiny models on the CPU: the checks are about what is measured and reported, not about
# learning, and only the CPU reproduces a training exactly.
TINY = {"train_size": 256, "epochs": 2, "eval_size": 256, "device": "cpu"}


def expected_space(optimizer: str) -> dict:
    space = {
        "optimizer": CategoricalDistribution(["adamw", "sgd"]),
        "width": IntDistribution(16, 64, log=True),
        "batch_size": CategoricalDistribution([64, 128, 256]),
        "augment": CategoricalDistribution([False, True]),
    }
    if optimizer == "adamw":
        space["lr"] = FloatDistribution(1e-4, 1e-1, log=True)
    else:
        space["lr"] = FloatDistribution(1e-3, 1.0, log=True)
        space["momentum"] = FloatDistribution(0.0, 0.99)
    return space


@contextmanager
def _optuna_errors_only() -> Generator[None]:
    """Optuna logs a warning with a traceback for every failed trial; a check reports it once."""
    previous = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    try:
        yield
    finally:
        optuna.logging.set_verbosity(previous)


def _study(**kwargs) -> optuna.Study:
    return optuna.create_study(direction="maximize", **kwargs)


def check_search_space(suggest_params: Callable) -> None:
    study = _study(sampler=optuna.samplers.RandomSampler(seed=0))
    seen = set()
    for _ in range(30):
        trial = study.ask()
        params = suggest_params(trial)
        assert params == trial.params, (
            f"suggest_params must return the suggested values, {trial.params}; it returned {params}"
        )
        expected = expected_space(params["optimizer"])
        assert trial.distributions == expected, (
            f"with optimizer={params['optimizer']!r} the search space should be {expected}, "
            f"not {trial.distributions}"
        )
        seen.add(params["optimizer"])
        study.tell(trial, 0.0)
    assert seen == {"adamw", "sgd"}, f"30 random trials only ever chose {seen}"


def check_objective(objective: Callable) -> None:
    download_cifar()
    study = _study(sampler=optuna.samplers.RandomSampler(seed=1), pruner=optuna.pruners.NopPruner())
    study.optimize(lambda trial: objective(trial, **TINY), n_trials=2)
    for trial in study.trials:
        expected = train_and_score(**trial.params, **TINY)["accuracy"]["validation"]
        assert trial.value == expected, (
            f"the objective returned {trial.value}; the validation accuracy is {expected}"
        )
        assert sorted(trial.intermediate_values) == [0, 1], (
            "report the accuracy once per epoch, with steps 0, 1, ... "
            f"(reported steps: {sorted(trial.intermediate_values)})"
        )
        assert trial.intermediate_values[1] == expected


def check_pruning(objective: Callable) -> None:
    download_cifar()
    # Every accuracy is below 1.1, so this pruner stops every trial at its first report.
    study = _study(pruner=optuna.pruners.ThresholdPruner(lower=1.1))
    study.optimize(lambda trial: objective(trial, **TINY), n_trials=1)
    (trial,) = study.trials
    assert trial.state == TrialState.PRUNED, (
        f"the pruner asked to stop after epoch 0, but the trial ended {trial.state.name}"
    )
    assert list(trial.intermediate_values) == [0]


def check_final_result(objective: Callable, final_test_result: Callable) -> None:
    download_cifar()
    study = _study(sampler=optuna.samplers.RandomSampler(seed=2), pruner=optuna.pruners.NopPruner())
    study.optimize(lambda trial: objective(trial, **TINY), n_trials=3)
    expected = train_and_score(**study.best_params, evaluate=("test",), **TINY)
    got = final_test_result(study, **TINY)
    assert isinstance(got, dict) and "accuracy" in got, (
        "final_test_result must return the result of train_and_score"
    )
    assert got["accuracy"] == expected["accuracy"], (
        f"final_test_result scored {got['accuracy']}; the best trial on the test set scores "
        f"{expected['accuracy']}"
    )


def check_tuning(
    suggest_params: Callable, objective: Callable, final_test_result: Callable
) -> None:
    """Check the three parts in order; raise ``AssertionError`` if a finished part is wrong."""
    parts = [
        ("part 1, suggest_params", lambda: check_search_space(suggest_params)),
        ("part 2, objective returns validation accuracy", lambda: check_objective(objective)),
        ("part 2, objective stops when pruned", lambda: check_pruning(objective)),
        (
            "part 3, final_test_result",
            lambda: check_final_result(objective, final_test_result),
        ),
    ]
    failures = []
    for name, check in parts:
        try:
            with _optuna_errors_only():
                check()
        except NotImplementedError:
            print(f"{name}: not done yet")
        except AssertionError as error:
            print(f"{name}: FAILED: {error}")
            failures.append(name)
        else:
            print(f"{name}: passed")
    if failures:
        raise AssertionError(f"{len(failures)} check(s) failed: {', '.join(failures)}")
