from pathlib import Path

import pytest

from course_hpc import hpo_checks
from course_hpc.units import load_module


@pytest.fixture
def tuning(request, unit_target):
    path = Path(request.path).parent.parent / unit_target / "tuning.py"
    if not path.exists():
        pytest.skip(
            "this unit's exercise is written in a cell of lesson.ipynb, which checks it; "
            "the reference answer arrives in solutions/ after the session"
        )
    return load_module(path)


def test_search_space_has_both_branches(tuning):
    hpo_checks.check_search_space(tuning.suggest_params)


def test_objective_returns_validation_accuracy_reported_every_epoch(tuning):
    hpo_checks.check_objective(tuning.objective)


def test_objective_stops_when_the_pruner_says_so(tuning):
    hpo_checks.check_pruning(tuning.objective)


def test_final_result_is_the_best_trial_on_the_test_set(tuning):
    hpo_checks.check_final_result(tuning.objective, tuning.final_test_result)
