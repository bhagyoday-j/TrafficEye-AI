# Model weights

This is the **only** directory that holds model weights. `config.py` resolves
every checkpoint from here, so nothing should be placed anywhere else.

| File | Pipeline stage | Classes | Source |
| --- | --- | --- | --- |
| `yolo11n.pt` | 1 - Vehicle detector | COCO (`car`, `motorcycle`, `bus`, `truck`, `bicycle`, ...) | [ultralytics/assets](https://github.com/ultralytics/assets/releases) |
| `helmet.pt` | 3 - Helmet detector | `With Helmet`, `Without Helmet` | [iam-tsr/yolov8n-helmet-detection](https://huggingface.co/iam-tsr/yolov8n-helmet-detection) |
| `plate.pt` | 5 - Number plate detector | `license_plate` | [Koushim/yolov8-license-plate-detection](https://huggingface.co/Koushim/yolov8-license-plate-detection) |
| `yolo11s.pt` | 1 - optional larger variant | COCO | [ultralytics/assets](https://github.com/ultralytics/assets/releases) |

## Fetch the weights

```bash
cd backend
python scripts/download_models.py            # download whatever is missing
python scripts/download_models.py --verify   # also print task + class labels
python scripts/download_models.py --force    # re-download everything
```

`*.pt` files are git-ignored because of their size, so run the script after
cloning. If weights are missing, the pipeline still runs: the helmet stage falls
back to a skin-tone heuristic and the plate stage to a contour search, and both
report `method: heuristic` in their output contract so a reviewer can tell.

## Replacing a model

Point the relevant environment variable at a different file (see
`backend/.env.example`):

* `VEHICLE_WEIGHTS`, `HELMET_WEIGHTS`, `PLATE_WEIGHTS` - filenames inside this directory
* `HELMET_IMGSZ`, `PLATE_IMGSZ` - inference size; `0` (default) uses the
  checkpoint's own training resolution, which matters for models trained well
  below 640

The helmet detector expects class names that map to wearing / not-wearing
(`helmet`, `with_helmet`, `no_helmet`, `without_helmet`, `head`, ...) - see
`WEARING_LABELS` / `NOT_WEARING_LABELS` in `services/helmet_detector.py`. The
plate detector is class-name agnostic: any detection inside the vehicle crop is
treated as a plate candidate.
