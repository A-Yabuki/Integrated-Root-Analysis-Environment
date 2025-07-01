import numpy as np
import numpy.typing as npt
import pytest

from lib.logic.metrics import (
    ConfusionMatrix,
    MultiClassConfusionMatrix,
    true_pos,
    false_pos,
    true_neg,
    false_neg,
)

@pytest.fixture
def sample_binary_arrays() -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    actual = np.array([True, False, True, False], dtype=np.bool_)
    predicted = np.array([True, True, False, False], dtype=np.bool_)
    return actual, predicted

@pytest.fixture
def sample_confusion_matrix() -> ConfusionMatrix:
    matrix = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    return ConfusionMatrix(matrix)

def test_true_positive(sample_binary_arrays):
    actual, predicted = sample_binary_arrays
    result = true_pos(actual, predicted)
    expected = np.array([True, False, False, False], dtype=np.bool_)
    np.testing.assert_array_equal(result, expected)

def test_false_positive(sample_binary_arrays):
    actual, predicted = sample_binary_arrays
    result = false_pos(actual, predicted)
    expected = np.array([False, True, False, False], dtype=np.bool_)
    np.testing.assert_array_equal(result, expected)

def test_true_negative(sample_binary_arrays):
    actual, predicted = sample_binary_arrays
    result = true_neg(actual, predicted)
    expected = np.array([False, False, False, True], dtype=np.bool_)
    np.testing.assert_array_equal(result, expected)

def test_false_negative(sample_binary_arrays):
    actual, predicted = sample_binary_arrays
    result = false_neg(actual, predicted)
    expected = np.array([False, False, True, False], dtype=np.bool_)
    np.testing.assert_array_equal(result, expected)

def test_confusion_matrix_initialization():
    matrix = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    cm = ConfusionMatrix(matrix)
    assert cm.true_positive == 1.0
    assert cm.false_negative == 2.0
    assert cm.false_positive == 3.0
    assert cm.true_negative == 4.0

def test_confusion_matrix_addition(sample_confusion_matrix):
    result = sample_confusion_matrix + sample_confusion_matrix
    assert result.true_positive == 2.0
    assert result.false_negative == 2.0
    assert result.false_positive == 2.0
    assert result.true_negative == 2.0

def test_confusion_matrix_metrics(sample_confusion_matrix):
    assert sample_confusion_matrix.accuracy == 0.5
    assert sample_confusion_matrix.precision == 0.5
    assert sample_confusion_matrix.recall == 0.5
    assert sample_confusion_matrix.specificity == 0.5
    assert sample_confusion_matrix.f1_score == 0.5

def test_confusion_matrix_empty():
    cm = ConfusionMatrix.empty()
    assert cm.is_empty
    assert cm.total == 0.0

def test_multi_class_confusion_matrix():
    class_ids = [0, 1, 2]
    mcm = MultiClassConfusionMatrix(class_ids)
    
    actual = np.array([0, 1, 2, 1], dtype=np.uint8)
    predicted = np.array([0, 1, 1, 2], dtype=np.uint8)
    
    mcm.add(actual, predicted)
    
    # Test micro-averaging
    micro_cm = mcm.get_micro_confusion_matrix()
    assert micro_cm.true_positive == 2.0  # Correct predictions for classes 0 and 1
    
    # Test macro-averaging
    macro_cm = mcm.get_macro_confusion_matrix()
    assert not macro_cm.is_empty
    
    # Test individual class confusion matrix
    class_0_cm = mcm.get_class_confusion_matrix(0)
    assert class_0_cm.true_positive == 1.0
    assert class_0_cm.false_negative == 0.0

def test_confusion_matrix_invalid_shape():
    invalid_matrix = np.array([[1.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        ConfusionMatrix(invalid_matrix)

def test_confusion_matrix_division():
    matrix = np.array([[2.0, 2.0], [2.0, 2.0]], dtype=np.float64)
    cm = ConfusionMatrix(matrix)
    result = cm / 2.0
    assert result.true_positive == 1.0
    assert result.false_negative == 1.0
    assert result.false_positive == 1.0
    assert result.true_negative == 1.0


def test_multi_class_metrics_with_3x3_matrix():
    """
    Test MultiClassConfusionMatrix with 5 classes and 3x3 input matrices
    """
    # Set up test data
    class_ids = [0, 1, 2, 3, 4]
    mcm = MultiClassConfusionMatrix(class_ids)
    
    # Create 3x3 test data
    actual = np.array([
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [3, 3, 3],
        [4, 4, 4]
    ], dtype=np.uint8).flatten()
    
    predicted = np.array([
        [0, 1, 2],  # 1 correct, 2 wrong for class 0
        [1, 2, 0],  # 1 correct, 2 wrong for class 1
        [2, 1, 0],  # 1 correct, 2 wrong for class 2
        [3, 4, 3],  # 2 correct, 1 wrong for class 3
        [4, 3, 4]   # 2 correct, 1 wrong for class 4
    ], dtype=np.uint8).flatten()
    
    mcm.add(actual, predicted)
    
    # Test micro-averaging
    micro_cm = mcm.get_micro_confusion_matrix()
    assert micro_cm.true_positive == 7.0  # Total correct predictions
    assert micro_cm.false_positive == 8.0  # Total wrong predictions
    assert micro_cm.false_negative == 8.0  # Total missed predictions
    assert micro_cm.total == 75.0  # Total elements that belong to any class
    
    # Calculate expected micro metrics
    expected_micro_precision = 7.0 / (7.0 + 8.0)  # TP / (TP + FP)
    expected_micro_recall = 7.0 / (7.0 + 8.0)     # TP / (TP + FN)
    
    assert abs(micro_cm.precision - expected_micro_precision) < 1e-6
    assert abs(micro_cm.recall - expected_micro_recall) < 1e-6
    
    # Test macro-averaging
    macro_cm = mcm.get_macro_confusion_matrix()
    
    # Expected individual class metrics
    expected_recalls = {
        0: 1/3,  # 1 correct out of 3 actual
        1: 1/3,  # 1 correct out of 3 actual
        2: 1/3,  # 1 correct out of 3 actual
        3: 2/3,  # 2 correct out of 3 actual
        4: 2/3   # 2 correct out of 3 actual
    }
    
    expected_macro_recall = sum(expected_recalls.values()) / len(class_ids)
    assert abs(macro_cm.recall - expected_macro_recall) < 1e-6
    
    # Test individual class confusion matrices
    for class_id in class_ids:
        cm = mcm.get_class_confusion_matrix(class_id)
        recall = cm.recall
        assert abs(recall - expected_recalls[class_id]) < 1e-6
        
        # Verify total elements for each class
        assert cm.true_positive + cm.false_negative == 3  # Each class has 3 actual elements

def test_multi_class_empty_matrices():
    """
    Test MultiClassConfusionMatrix with empty inputs
    """
    class_ids = [0, 1, 2, 3, 4]
    mcm = MultiClassConfusionMatrix(class_ids)
    
    actual = np.array([], dtype=np.uint8)
    predicted = np.array([], dtype=np.uint8)
    
    mcm.add(actual, predicted)
    
    micro_cm = mcm.get_micro_confusion_matrix()
    assert micro_cm.is_empty
    
    macro_cm = mcm.get_macro_confusion_matrix()
    assert np.isnan(macro_cm.precision)
    assert np.isnan(macro_cm.recall)

def test_multi_class_perfect_prediction():
    """
    Test MultiClassConfusionMatrix with perfect predictions
    """
    class_ids = [0, 1, 2, 3, 4]
    mcm = MultiClassConfusionMatrix(class_ids)
    
    actual = np.array([0, 1, 2, 3, 4], dtype=np.uint8)
    predicted = np.array([0, 1, 2, 3, 4], dtype=np.uint8)
    
    mcm.add(actual, predicted)
    
    micro_cm = mcm.get_micro_confusion_matrix()
    assert micro_cm.precision == 1.0
    assert micro_cm.recall == 1.0
    
    macro_cm = mcm.get_macro_confusion_matrix()
    assert macro_cm.precision == 1.0
    assert macro_cm.recall == 1.0
