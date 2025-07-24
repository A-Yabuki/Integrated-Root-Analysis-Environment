"""
Confusion matrix and metrics functions.

This module provides functions to calculate the confusion matrix and metrics.

The confusion matrix is a table that describes the performance of a classification model.
It is a 2x2 matrix that contains the following elements:
- True Positive (TP): The number of true positives.
- False Positive (FP): The number of false positives.
- False Negative (FN): The number of false negatives.
- True Negative (TN): The number of true negatives.
"""

from __future__ import annotations 
import numpy as np
import numpy.typing as npt
import typing


def true_pos(actual: npt.NDArray[np.bool_], predicted: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """
    Evaluate 'actual AND predicted'
    
    Parameters
    ----------
    actual: 'np.ndarray[np.uint8] N-dimension'
    predicted: 'np.ndarray[np.uint8] N-dimension'
    
    Returns
    -------
    true_positive: 'np.ndarray[np.uint8] N-dimension'
    """
    return np.bitwise_and(actual, predicted)


def false_pos(actual: npt.NDArray[np.bool_], predicted: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """
    Evaluate '(NOT actual) AND predicted'
    
    Parameters
    ----------
    actual: 'np.ndarray[np.uint8] N-dimension'
    predicted: 'np.ndarray[np.uint8] N-dimension'
    
    Returns
    -------
    false_positive: 'np.ndarray[np.uint8] N-dimension'
    """
    return np.bitwise_and(~actual, predicted)


def true_neg(actual: npt.NDArray[np.bool_], predicted: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """
    Evaluate '(NOT actual) AND (NOT predicted)'
    
    Parameters
    ----------
    actual: 'np.ndarray[np.uint8] N-dimension'
    predicted: 'np.ndarray[np.uint8] N-dimension'
    
    Returns
    -------
    true_negative: 'np.ndarray[np.uint8] N-dimension'
    """
    return ~np.bitwise_or(actual, predicted)


def false_neg(actual: npt.NDArray[np.bool_], predicted: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """
    Evaluate 'actual AND (NOT predicted)'
    
    Parameters
    ----------
    actual: 'np.ndarray[np.uint8] N-dimension'
    predicted: 'np.ndarray[np.uint8] N-dimension'
    
    Returns
    -------
    false_negative: 'np.ndarray[np.uint8] N-dimension'
    """
    return np.bitwise_and(actual, ~predicted)


def accuracy(matrix: ConfusionMatrix) -> float:
    """
    Calculate accuracy
    
        Accuracy = (TP + TN) / (Actual OR Predicted)
    
    Parameters
    ----------
    matrix: ConfusionMatrix
    
    Returns
    -------
    accuracy: float
    """
    tp = matrix.true_positive
    tn = matrix.true_negative
    fp = matrix.false_positive
    fn = matrix.false_negative
    denom = tp + tn + fp + fn
    num = tp + tn
    if denom == 0:
        return float('nan')
    return num / denom


def recall(matrix: ConfusionMatrix) -> float:
    """
    Calculate recall
    
        Recall = TP / Actual
    
    Parameters
    ----------
    matrix: ConfusionMatrix
    
    Returns
    -------
    recall: float
    """
    tp = matrix.true_positive
    fn = matrix.false_negative
    denom = tp + fn
    if denom == 0:
        return float('nan')
    return tp / denom


def precision(matrix: ConfusionMatrix) -> float:
    """
    Calculate precision
    
        Precision = TP / Predicted
    
    Parameters
    ----------
    matrix: ConfusionMatrix
    
    Returns
    -------
    precision: float
    """
    tp = matrix.true_positive
    fp = matrix.false_positive
    denom = tp + fp
    if denom == 0:
        return float('nan')
    return tp / denom


def specificity(matrix: ConfusionMatrix) -> float:
    """
    Calculate specificity
    
        Specificity = TN / (NOT Actual)

    Parameters
    ----------
    matrix: ConfusionMatrix
    
    Returns
    -------
    specificity: float
    """
    tn = matrix.true_negative
    fp = matrix.false_positive
    denom = tn + fp
    if denom == 0:
        return float('nan')
    return tn / denom


def dice_coef(matrix: ConfusionMatrix) -> float:
    """
    Calculate Dice Coefficient
    
        Dice Coefficient = TP / (Actual + Predicted)
    
    Parameters
    ----------
    matrix: ConfusionMatrix
    
    Returns
    -------
    dice: float
    """
    tp = matrix.true_positive
    fp = matrix.false_positive
    fn = matrix.false_negative
    denom = 2 * tp + fp + fn
    num = 2 * tp
    if denom == 0:
        return float('nan')
    return num / denom


def jaccard_coef(matrix: ConfusionMatrix) -> float:
    """
    Calculate Jaccard Coefficient
    
        Jaccard Coefficient = TP / (TP + TN + FP + FN)
    
    Parameters
    ----------
    matrix: ConfusionMatrix
    
    Returns
    -------
    jaccard: float
    """
    tp = matrix.true_positive
    fp = matrix.false_positive
    fn = matrix.false_negative
    denom = tp + fp + fn
    if denom == 0:
        return float('nan')
    return tp / denom


def matthews_correlation_coef(matrix: ConfusionMatrix) -> float:
    """
    Calculate Matthews Correlation Coefficient (MCC)
    
        MCC = (TP * TN - FP * FN) / Sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    
    Parameters
    ----------
    matrix: ConfusionMatrix
    
    Returns
    -------
    mcc: float
    """
    tp = matrix.true_positive
    tn = matrix.true_negative
    fp = matrix.false_positive
    fn = matrix.false_negative
    denom = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    num = tp * tn - fp * fn
    if denom == 0:
        return float('nan')
    return num / np.sqrt(denom)


def f1_score(matrix: ConfusionMatrix) -> float:
    """
    Calculate F1 Score
    
        F1 Score = (2 * Recall * Precision) / (Recall + Precision)
    
    Parameters
    ----------
    matrix: ConfusionMatrix
    
    Returns
    -------
    f1: float
    """
    rec = recall(matrix)
    prec = precision(matrix)
    denom = rec + prec
    num = 2 * rec * prec
    if denom == 0:
        return float('nan')
    return num / denom


class ConfusionMatrix:
    """
    Confusion Matrix
    
    Parameters
    ----------
    matrix: np.NDArray[np.float64]
        matrix's shape must be (2, 2)
        and each element values are as follows.
            matrix[0, 0] = True Positive
            matrix[0, 1] = False Negative
            matrix[1, 0] = False Positive
            matrix[1, 1] = True Negative
    """
    
    _idx_true_positive = (0, 0)
    _idx_false_negative = (0, 1)
    _idx_false_positive = (1, 0)
    _idx_true_negative = (1, 1)
    
    def __init__(self, matrix: npt.NDArray[np.float64]) -> None:
        """
        create instance from an array of a confusion matrix
        
        Parameters
        ----------
        matrix: np.NDArray[np.float64]
            matrix's shape must be (2, 2)
            and each element values are as follows.
                matrix[0, 0] = True Positive
                matrix[0, 1] = False Negative
                matrix[1, 0] = False Positive
                matrix[1, 1] = True Negative
        """
        if matrix.shape != (2, 2):
            raise ValueError("only 2 × 2 square matrix is allowed.")
        
        self._matrix: npt.NDArray[np.float64] = matrix
    
    def __add__(self, other: ConfusionMatrix) -> ConfusionMatrix:
        matrix = self._matrix + other._matrix
        return ConfusionMatrix(matrix)
    
    def __iadd__(self, other: ConfusionMatrix) -> ConfusionMatrix:
        self._matrix += other._matrix
        return self
    
    def __sub__(self, other: ConfusionMatrix) -> ConfusionMatrix:
        matrix = self._matrix - other._matrix
        return ConfusionMatrix(matrix)
    
    def __isub__(self, other: ConfusionMatrix) -> ConfusionMatrix:
        self._matrix -= other._matrix
        return self
    
    def __mul__(self, other: int | float) -> ConfusionMatrix:
        matrix = self._matrix * other
        return ConfusionMatrix(matrix)
    
    def __truediv__(self, other: int | float) -> ConfusionMatrix:
        matrix = self._matrix / other
        return ConfusionMatrix(matrix)
    
    def __floordiv__(self, other: int | float) -> ConfusionMatrix:
        matrix = self._matrix // other
        return ConfusionMatrix(matrix)
    
    @classmethod
    def evaluate(cls, actual: npt.NDArray[np.floating], predicted: npt.NDArray[np.floating]) -> ConfusionMatrix:
        """
        get a confusion matrix from given arrays
        
        Parameters
        ----------
        actual: 'np.ndarray[np.floating] N-dimension'
            in this method, replace zero → False / nonzero → True

        predicted: 'np.ndarray[np.floating] N-dimension'
            in this method, replace zero → False / nonzero → True
            
        Returns
        -------
        self: ConfusionMatrix
        """
        actual = actual.astype(np.bool_)
        predicted = predicted.astype(np.bool_)

        matrix = cls(np.empty((2, 2), dtype=int))
        matrix.true_positive = np.count_nonzero(true_pos(actual, predicted))
        matrix.true_negative = np.count_nonzero(true_neg(actual, predicted))
        matrix.false_positive = np.count_nonzero(false_pos(actual, predicted))
        matrix.false_negative = np.count_nonzero(false_neg(actual, predicted))
        return matrix
    
    @classmethod
    def empty(cls) -> ConfusionMatrix:
        return cls(np.zeros((2, 2)))
    
    @property
    def is_empty(self) -> bool:
        return bool(np.all(self._matrix == 0))
    
    @property
    def total(self) -> float:
        return np.sum(self._matrix)
    
    @property
    def true_positive(self) -> float:
        return self._matrix[self._idx_true_positive]
    
    @true_positive.setter
    def true_positive(self, value: float) -> None:
        self._matrix[self._idx_true_positive] = value
    
    @property
    def true_negative(self) -> float:
        return self._matrix[self._idx_true_negative]
    
    @true_negative.setter
    def true_negative(self, value: float) -> None:
        self._matrix[self._idx_true_negative] = value
        
    @property
    def false_positive(self) -> float:
        return self._matrix[self._idx_false_positive]
    
    @false_positive.setter
    def false_positive(self, value: float) -> None:
        self._matrix[self._idx_false_positive] = value
        
    @property
    def false_negative(self) -> float:
        return self._matrix[self._idx_false_negative]
        
    @false_negative.setter
    def false_negative(self, value: float) -> None:
        self._matrix[self._idx_false_negative] = value    
    
    @property
    def accuracy(self) -> float:
        return accuracy(self)
    
    @property    
    def recall(self) -> float:
        return recall(self)
    
    @property
    def precision(self) -> float:
        return precision(self)
    
    @property
    def specificity(self) -> float:
        return specificity(self)
    
    @property
    def dice_coef(self) -> float:
        return dice_coef(self)
    
    @property
    def jaccard_coef(self) -> float:
        return jaccard_coef(self)
    
    @property
    def matthews_correlation_coef(self) -> float:
        return matthews_correlation_coef(self)
    
    @property
    def f1_score(self) -> float:
        return f1_score(self)


class MultiClassConfusionMatrix:
    """
    Multi-class Confusion Matrix

    This class manages confusion matrices for each class in multi-class classification,
    and provides methods to calculate micro/macro averaged metrics.

    Parameters
    ----------
    class_ids: Iterable[int]
        List or iterable of class IDs to manage.
    """

    def __init__(self, class_ids: typing.Iterable[int]) -> None:
        """
        Initialize MultiClassConfusionMatrix

        Parameters
        ----------
        class_ids: Iterable[int]
            List or iterable of class IDs to manage.
        """
        self._class_ids = class_ids
        self._class_confusion_matrices: dict[int, ConfusionMatrix] = dict()
        for class_id in self._class_ids:
            self._class_confusion_matrices[class_id] = ConfusionMatrix.empty()
    
    def add(self, actual: npt.NDArray[np.uint8], predicted: npt.NDArray[np.uint8]) -> None:
        """
        Add results to each class's confusion matrix

        Parameters
        ----------
        actual: np.ndarray[np.uint8]
            Ground truth labels.
        predicted: np.ndarray[np.uint8]
            Predicted labels.
        """
        for class_id in self._class_ids:
            self._class_confusion_matrices[class_id] += \
                ConfusionMatrix.evaluate(actual==class_id, predicted==class_id)
    
    def get_micro_average_confusion_matrix(self) -> ConfusionMatrix:
        """
        Calculate micro-average confusion matrix

        Returns
        -------
        ConfusionMatrix
            Summed confusion matrix over all classes.
        """
        ret = ConfusionMatrix.empty()
        for matrix in self._class_confusion_matrices.values():
            ret += matrix
        return ret

    def get_macro_average(self, metric_func) -> float:
        """
        Calculate macro-average of a metric (e.g., recall, precision, etc.)

        Parameters
        ----------
        metric_func: Callable[[ConfusionMatrix], float]
            Function to compute metric from ConfusionMatrix

        Returns
        -------
        macro_average: float
            Macro-averaged metric value.
        """
        values = []
        for matrix in self._class_confusion_matrices.values():
            value = metric_func(matrix)
            if not np.isnan(value):
                values.append(value)
        if not values:
            return float('nan')
        return np.mean(values)
    
    def get_class_confusion_matrix(self, class_id: int) -> ConfusionMatrix:
        """
        Get confusion matrix for a specific class

        Parameters
        ----------
        class_id: int
            Class ID.

        Returns
        -------
        ConfusionMatrix
            Confusion matrix for the specified class.
        """
        return self._class_confusion_matrices.get(class_id, ConfusionMatrix.empty())
