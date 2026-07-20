import os
import cv2
import datetime
import tempfile
import yaml
from ultralytics import YOLO
from scipy.spatial.distance import euclidean

# 🔹 1. Define tuned BoT-SORT config for long-term multi-employee tracking
botsort_config = {
    'tracker_type': 'botsort',
    'track_high_thresh': 0.5,
    'track_low_thresh': 0.1,
    'new_track_thresh': 0.5,
    'max_age': 300,             # Keep IDs alive for ~10s without detection
    'track_buffer': 150,        # Keep buffer for reappearing people
    'match_thresh': 0.5,
    'gmc_method': 'orb',
    'with_reid': True,
    'appearance_descriptor': {
        'name': 'osnet_x1_0',
        'device': 'cpu',  # change to 'cuda' if you have GPU
        'model_path': 'osnet_x1_0_msmt17.pt'
    },
    'min_box_area': 100,
    'cmc_method': 'sparseOptFlow',
    'half': False
}

# 🔹 2. Write this config to a temp file so Ultralytics can load it
temp_yaml = tempfile.NamedTemporaryFile(delete=False, suffix=".yaml")
with open(temp_yaml.name, "w") as f:
    yaml.dump(botsort_config, f)

tracker_config = temp_yaml.name  # Pass this to YOLO

# 🔹 3. Load the YOLOv8 model
model = YOLO("best.pt")

# Tracking log setup
entry_exit_log = {}
EXIT_TIMEOUT = 30 * 60  # 30 minutes
log_file = f"entry_exit_log_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt"

def log_event(event, track_id, timestamp):
    message = f"{event} - ID {track_id} at {timestamp.strftime('%Y-%m-%d %H:%M:%S')}"
    print(message)
    with open(log_file, "a") as f:
        f.write(message + "\n")

def draw_box(xyxy, frame, label=None, color=(0, 255, 0), thickness=2):
    x1, y1, x2, y2 = map(int, xyxy)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    if label:
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)

# 🔹 4. Open webcam or video file
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Unable to open webcam.")
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = datetime.datetime.now()

        # Run detection with lower conf threshold for robustness
        results = model(frame, conf=0.15)[0]
        apron_dets, badge_dets = [], []

        # Step 1: Detect apron and badge
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls)
            conf = float(box.conf)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            item = {"box": [x1, y1, x2, y2], "center": (cx, cy), "conf": conf}

            if cls == 0:  # Apron
                apron_dets.append(item)
            elif cls == 2:  # Badge
                badge_dets.append(item)

        # Step 2: Merge apron and badge if close
        merged_people = []
        used_badges = set()
        for apron in apron_dets:
            matched = False
            for i, badge in enumerate(badge_dets):
                if i in used_badges:
                    continue
                dist = euclidean(apron["center"], badge["center"])
                if dist < 80:
                    used_badges.add(i)
                    x1 = min(apron["box"][0], badge["box"][0])
                    y1 = min(apron["box"][1], badge["box"][1])
                    x2 = max(apron["box"][2], badge["box"][2])
                    y2 = max(apron["box"][3], badge["box"][3])
                    merged_people.append([x1, y1, x2, y2, apron["conf"], "Apron+Badge"])
                    matched = True
                    break
            if not matched:
                x1, y1, x2, y2 = apron["box"]
                merged_people.append([x1, y1, x2, y2, apron["conf"], "Apron"])

        for i, badge in enumerate(badge_dets):
            if i not in used_badges:
                x1, y1, x2, y2 = badge["box"]
                merged_people.append([x1, y1, x2, y2, badge["conf"], "Badge"])

        names = [p[5] for p in merged_people]
        boxes = [p[:4] for p in merged_people]

        # 🔹 Step 3: Run tuned BoT-SORT tracker
        track_results = model.track(
            frame,
            persist=True,
            tracker=tracker_config,
            classes=[0, 2],
            verbose=False
        )[0]

        visible_ids = set()

        if (
            track_results is not None
            and track_results.boxes is not None
            and track_results.boxes.id is not None
        ):
            for i, box in enumerate(track_results.boxes):
                tid = int(box.id)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                tag = names[i] if i < len(names) else "Unknown"

                draw_box([x1, y1, x2, y2], frame, f"ID {tid} - {tag}")
                visible_ids.add(tid)

                if tid not in entry_exit_log:
                    entry_exit_log[tid] = {"entry": now, "last_seen": now, "exit": None}
                    log_event("ENTRY", tid, now)
                else:
                    entry_exit_log[tid]["last_seen"] = now

        # Step 4: Log exits
        for tid in list(entry_exit_log.keys()):
            if tid not in visible_ids and entry_exit_log[tid]["exit"] is None:
                last_seen = entry_exit_log[tid]["last_seen"]
                if (now - last_seen).total_seconds() > EXIT_TIMEOUT:
                    entry_exit_log[tid]["exit"] = now
                    log_event("EXIT", tid, now)

        cv2.imshow("YOLOv8 + BoT-SORT Tracking (Stable IDs)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

if os.path.exists(temp_yaml.name):
    os.remove(temp_yaml.name)
