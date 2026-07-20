#!/usr/bin/env python3
"""
train_detect.py

Train a custom object detection model with Ultralytics YOLOv8, save results, and print logs.
"""

import time
import logging
from ultralytics import YOLO

def main(
    data_yaml="data.yaml",
    model_weights="yolov8n.pt",
    project="runs/train",
    name="exp1",
    epochs=50,
    imgsz=640,
    batch=-1,
    device=None,
    save_period=1,
):
    """
    Train using YOLO:

      - data_yaml: path to your dataset YAML
      - model_weights: pretrained .pt or model YAML
      - project/name: output directories
      - epochs, imgsz, batch, device: usual hyper-params
      - save_period: save checkpoint every N epochs (best.pt always saved automatically)
    """

    # Set up logging to capture Ultralytics internal prints
    logging.getLogger("ultralytics").setLevel(logging.INFO)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.info("Initializing YOLO model from %s", model_weights)

    model = YOLO(model_weights)

    logging.info("Starting training (data: %s, epochs: %d)...", data_yaml, epochs)
    results = model.train(
        data=data_yaml,
        task="detect",
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        exist_ok=True,    # overwrite if run folder exists
        save=True,        # save weights
        save_period=save_period,
    )

    # Pause briefly to ensure logs are flushed
    time.sleep(0.5)
    logging.info("Training complete. Logged to %s/%s", project, name)

    # results is a Ultralytics Results object
    print("\n" + "="*80)
    print(">>> Final validation metrics:")
    for key, value in results.metrics.items():
        # metrics dict contains train/val losses and mAP under names like 'train/box', 'fitness'
        print(f"{key:>20s}:", value)

    hist = getattr(results, 'history', None)
    if hist:
        print("\n>>> Plot info:")
        print(f"  curve tracks: {list(hist.keys())}")
        print(f"  every epoch data list length (should == epochs):", len(hist[next(iter(hist))]))
    else:
        print("\n>>> No `history` attribute found (maybe older version of ultralytics)")

    print("\n>>> You can find the saved weights here:")
    print(f"  {project}/{name}/weights/best.pt   (best on validation)")
    print(f"  {project}/{name}/weights/last.pt   (checkpoint after last epoch)")
    print(f"\n>>> Training plots (loss/mAP) saved under:\n  {project}/{name}")

if __name__ == "__main__":
    main()
