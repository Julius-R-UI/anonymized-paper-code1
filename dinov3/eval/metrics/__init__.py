# Copyright (c) [ORGANIZATION]
#
# This software may be used and distributed in accordance with
# the terms of the License Agreement.
#
# NOTE: This is a fork of DINO (DINOv3) with modifications.

from .classification import (
    AveragingMethod,
    ClassificationMetricType,
    MacroAveragedMeanReciprocalRank,
    MeanAveragePrecisionVOC2007,
    accuracy,
    build_classification_metric,
    build_topk_accuracy_metric,
)
