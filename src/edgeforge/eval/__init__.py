"""Accuracy evaluation: COCO box mAP and running models over COCO images (ADR 0026)."""

from edgeforge.eval.coco import CocoStats, Detection, GroundTruth, evaluate_boxes

__all__ = ["CocoStats", "Detection", "GroundTruth", "evaluate_boxes"]
