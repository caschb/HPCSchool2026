"""One possible answer to the optional challenge of section 7: there is no single right one.

Run from christian-asch/:  uv run python units/06-optuna/solutions/challenge.py
In the notebook, paste the two functions and ``make_study`` over the starting cell.
"""

import optuna

from course_hpc.cifar import default_device, download_cifar, train_and_score

ON_GPU = default_device() == "cuda"
CHALLENGE_SECONDS = 120 if ON_GPU else 30
TRIAL = {"train_size": 10_000, "epochs": 4} if ON_GPU else {"train_size": 1_000, "epochs": 2, "eval_size": 1_000}
CHALLENGE_TRIAL = dict(TRIAL)
CHALLENGE_FINAL = {**TRIAL, "epochs": TRIAL["epochs"] + 2}


def challenge_params(trial):
    # Section 2's best width sat on the upper edge of 16..64 and its extreme
    # learning rates never won, so the width range moves up and lr narrows.
    return {
        "width": trial.suggest_int("width", 32, 128, log=True),
        "lr": trial.suggest_float("lr", 1e-3, 1e-1, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128]),
    }


def challenge_objective(trial):
    def report(epoch, accuracy):
        trial.report(accuracy, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    result = train_and_score(**challenge_params(trial), on_epoch=report, **CHALLENGE_TRIAL)
    return result["accuracy"]["validation"]


def make_study():
    # Wide networks make a trial slower, so pruning pays for them: the
    # epochs not trained on bad trials go to more trials.
    return optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=8, multivariate=True),
        pruner=optuna.pruners.SuccessiveHalvingPruner(min_resource=1, reduction_factor=2),
    )


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    download_cifar()
    if ON_GPU:
        train_and_score(width=16, lr=1e-3, train_size=512, epochs=1)  # the first GPU call starts CUDA
    challenge = make_study()
    challenge.optimize(challenge_objective, timeout=CHALLENGE_SECONDS)
    states = [t.state.name for t in challenge.trials]
    print(f"{len(states)} trials in {CHALLENGE_SECONDS} s: " + ", ".join(f"{states.count(s)} {s.lower()}" for s in sorted(set(states))))
    print(f"best validation accuracy {challenge.best_value:.4f} with {challenge.best_params}")
    final = train_and_score(**challenge.best_params, **CHALLENGE_FINAL, evaluate=("test",))
    print(f"test accuracy, measured once: {final['accuracy']['test']:.4f}")
