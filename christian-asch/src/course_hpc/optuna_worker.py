"""Run trials of an Optuna study that other processes share through a journal file.

    python -m course_hpc.optuna_worker JOURNAL STUDY OBJECTIVE_FILE --trials N [--epochs E] [--train-size S]

Every worker loads the same study from the same journal file and asks it for
its next trial, so any number of these processes (in a notebook, on several
cores, or as the tasks of a Slurm job array on several nodes) cooperate on one
search without talking to each other. The journal must be on storage that all
of them see. ``OBJECTIVE_FILE`` is a Python file with an
``objective(trial, **options)`` function, such as the one the Optuna lesson
writes from the learner's notebook cell.
"""

from __future__ import annotations

import argparse
import os

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

from course_hpc.units import load_module


def journal_storage(path: str) -> JournalStorage:
    return JournalStorage(JournalFileBackend(path))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("journal")
    parser.add_argument("study")
    parser.add_argument("objective_file")
    parser.add_argument("--trials", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--train-size", type=int, default=10_000)
    args = parser.parse_args(argv)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    module = load_module(args.objective_file)
    # The constant liar makes TPE treat trials still running elsewhere as bad
    # ones, so that parallel workers do not all propose the same point.
    study = optuna.load_study(
        study_name=args.study,
        storage=journal_storage(args.journal),
        sampler=optuna.samplers.TPESampler(constant_liar=True),
    )
    options = {"epochs": args.epochs, "train_size": args.train_size}

    def objective(trial: optuna.Trial) -> float:
        # Which process ran each trial, for a timeline of the workers.
        trial.set_user_attr("worker", os.getpid())
        return module.objective(trial, **options)

    study.optimize(objective, n_trials=args.trials)


if __name__ == "__main__":
    main()
