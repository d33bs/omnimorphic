import numpy as np

from omnimorphic.metrics import error_types


def _reference():
    labels = np.zeros((4, 12, 36), np.uint32)
    labels[:, 1:5, 2:10] = 1
    labels[:, 1:5, 12:20] = 2
    labels[:, 7:11, 2:10] = 3
    return labels


def test_a_perfect_prediction_has_no_errors():
    reference = _reference()
    out = error_types(reference, reference.copy())
    assert (out["tp"], out["fp"], out["fn"]) == (3, 0, 0)
    assert out["merges"] == out["splits"] == out["phantoms"] == 0
    assert out["missed_entirely"] == 0


def test_one_object_covering_two_nuclei_is_a_merge():
    reference = _reference()
    prediction = reference.copy()
    prediction[prediction == 2] = 1
    prediction[:, 1:5, 10:12] = 1  # bridge the gap
    out = error_types(reference, prediction)
    assert out["merges"] == 1 and out["splits"] == 0


def test_one_nucleus_covered_by_two_objects_is_a_split():
    reference = _reference()
    prediction = reference.copy()
    prediction[:, 1:5, 6:10] = 9
    out = error_types(reference, prediction)
    assert out["splits"] == 1 and out["merges"] == 0


def test_an_object_in_empty_space_is_a_phantom_and_a_false_positive():
    reference = _reference()
    prediction = reference.copy()
    prediction[:, 7:11, 22:30] = 9
    out = error_types(reference, prediction)
    assert out["phantoms"] == 1 and out["fp"] == 1 and out["fn"] == 0


def test_a_nucleus_with_no_prediction_is_missed_entirely():
    reference = _reference()
    prediction = reference.copy()
    prediction[prediction == 3] = 0
    out = error_types(reference, prediction)
    assert out["missed_entirely"] == 1 and out["fn"] == 1 and out["fp"] == 0


def test_a_badly_shifted_object_is_a_false_positive_but_not_missed_entirely():
    reference = _reference()
    prediction = reference.copy()
    prediction[prediction == 1] = 0
    prediction[:, 1:5, 6:14] = 1  # overlaps nucleus 1 by half, nucleus 2 by a quarter
    out = error_types(reference, prediction)
    assert out["missed_entirely"] == 0 and out["fn"] >= 1


def test_an_empty_prediction_misses_every_nucleus_without_crashing():
    reference = _reference()
    out = error_types(reference, np.zeros_like(reference))
    assert out["tp"] == 0 and out["fp"] == 0 and out["fn"] == 3
    assert out["missed_entirely"] == 3 and out["merges"] == out["phantoms"] == 0


def test_an_empty_reference_makes_every_object_a_phantom():
    reference = np.zeros((4, 12, 36), np.uint32)
    prediction = _reference()
    out = error_types(reference, prediction)
    assert out["phantoms"] == 3 and out["fp"] == 3 and out["fn"] == 0
