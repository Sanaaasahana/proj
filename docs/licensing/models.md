# Model licence matrix

Which pretrained models EdgeForge may fetch, run and hand out, and on what terms. Only
models whose code and weights are under a permissive licence are registered
(ADR 0025). Checked on 16 December 2026 against each project's LICENSE file and
release page.

| Model | Code licence | Weights | Training data | EdgeForge may redistribute | Conditions |
| --- | --- | --- | --- | --- | --- |
| YOLOX-Nano, YOLOX-Tiny, YOLOX-S | Apache-2.0 ([LICENSE](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE)) | GitHub release `0.1.1rc0` of an Apache-2.0 repo; no separate weights licence | COCO train2017 | Yes | Ship the Apache-2.0 text, keep the attribution |
| NanoDet-Plus-m 320, 416 | Apache-2.0 ([LICENSE](https://github.com/RangiLyu/nanodet/blob/main/LICENSE)) | GitHub release `v1.0.0-alpha-1` of an Apache-2.0 repo; no separate weights licence | COCO train2017 | Yes | Ship the Apache-2.0 text, keep the attribution |

## Excluded

| Model | Licence | Why excluded |
| --- | --- | --- |
| Ultralytics YOLOv5, YOLOv8, YOLO11 | AGPL-3.0 (or a paid Ultralytics licence) | Serving AGPL code to users over a network obliges us to offer them the source of the program it is part of, under AGPL. EdgeForge has no project licence yet. |

## Notes

- COCO annotations are CC BY 4.0. The images belong to their Flickr owners under the
  [COCO terms of use](https://cocodataset.org/#termsofuse). EdgeForge never
  redistributes COCO images. Subsets are recorded only as content hashes in the split
  registry.
- Neither upstream project states a separate licence for its weights. We treat them
  as covered by the repository licence they were released under. If either project
  ever publishes different terms for its weights, this matrix and the registry must
  be updated before the models are offered to users.
- Vendor SDK licences (Hailo, Axelera, DeepX, EdgeCortix, TensorRT) are tracked
  separately in `docs/licensing/sdks.md`, added with the hardware access checks.
