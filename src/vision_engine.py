import base64
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict, deque
import cv2
import numpy as np
from src.taxonomy import get_category, get_category_color, infer_scene_context


def compute_iou(box_a: tuple, box_b: tuple) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def boxes_overlap_or_near(person_box: tuple, obj_box: tuple, margin_ratio: float = 0.08) -> bool:
    px1, py1, px2, py2 = person_box
    ox1, oy1, ox2, oy2 = obj_box
    pw = max(1, px2 - px1)
    ph = max(1, py2 - py1)
    mx = int(pw * margin_ratio)
    my = int(ph * margin_ratio)
    ix1 = max(px1 - mx, ox1)
    iy1 = max(py1 - my, oy1)
    ix2 = min(px2 + mx, ox2)
    iy2 = min(py2 + my, oy2)
    return (ix2 > ix1) and (iy2 > iy1)


def enhance_low_light_bgr(frame_bgr: np.ndarray, auto_only: bool = True) -> np.ndarray:
    """Fast low-light luminance boost using downsampled mean check + CLAHE."""
    gray_mean = float(frame_bgr[::8, ::8].mean())
    if auto_only and gray_mean > 100.0:
        return frame_bgr
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


class TelegramAlertSender:
    """Non-blocking background Telegram Bot photo + alert dispatcher (zero external dependencies)."""

    def __init__(self, cooldown_sec: float = 12.0):
        self.cooldown_sec = cooldown_sec
        self.last_sent_map = {}
        self.lock = threading.Lock()
        self.sent_count = 0
        self.last_status = ""

    def send_alert_async(
        self,
        bot_token: str,
        chat_id: str,
        alert_key: str,
        caption: str,
        frame_bgr: np.ndarray = None,
        force: bool = False,
    ) -> bool:
        token = (bot_token or "").strip()
        cid = (chat_id or "").strip()
        if not token or not cid:
            return False

        now = time.time()
        with self.lock:
            last_t = self.last_sent_map.get(alert_key, 0.0)
            if not force and (now - last_t) < self.cooldown_sec:
                return False
            self.last_sent_map[alert_key] = now

        jpg_bytes = None
        if frame_bgr is not None and frame_bgr.size > 0:
            ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                jpg_bytes = buf.tobytes()

        t = threading.Thread(
            target=self._dispatch_worker,
            args=(token, cid, caption, jpg_bytes),
            daemon=True,
        )
        t.start()
        return True

    def _dispatch_worker(self, token: str, chat_id: str, caption: str, jpg_bytes: bytes = None):
        try:
            if jpg_bytes:
                boundary = f"----VigilEdgeBoundary{uuid.uuid4().hex}"
                parts = [
                    f"--{boundary}\r\nContent-Disposition: form-data; name=\"chat_id\"\r\n\r\n{chat_id}\r\n".encode("utf-8"),
                    f"--{boundary}\r\nContent-Disposition: form-data; name=\"caption\"\r\n\r\n{caption}\r\n".encode("utf-8"),
                    (
                        f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"alert.jpg\"\r\n"
                        f"Content-Type: image/jpeg\r\n\r\n"
                    ).encode("utf-8")
                    + jpg_bytes
                    + b"\r\n",
                    f"--{boundary}--\r\n".encode("utf-8"),
                ]
                body = b"".join(parts)
                url = f"https://api.telegram.org/bot{token}/sendPhoto"
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                    method="POST",
                )
            else:
                url = f"https://api.telegram.org/bot{token}/sendMessage"
                payload = json.dumps({"chat_id": chat_id, "text": caption}).encode("utf-8")
                req = urllib.request.Request(
                    url,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )

            with urllib.request.urlopen(req, timeout=8.0) as resp:
                if resp.status == 200:
                    with self.lock:
                        self.sent_count += 1
                        self.last_status = "Sent OK"
        except Exception as exc:
            with self.lock:
                self.last_status = f"Error: {str(exc)[:60]}"


class ThreadedCamera:
    """Dedicated daemon thread that continuously grabs the latest webcam frame at 30 FPS with zero queue lag."""

    def __init__(self, cam_index: int = 0):
        if os.name == "nt":
            self.cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(cam_index)
        else:
            self.cap = cv2.VideoCapture(cam_index)

        for prop, val in (
            (cv2.CAP_PROP_BUFFERSIZE, 1),
            (cv2.CAP_PROP_FRAME_WIDTH, 640),
            (cv2.CAP_PROP_FRAME_HEIGHT, 480),
            (cv2.CAP_PROP_FPS, 30),
        ):
            try:
                self.cap.set(prop, val)
            except Exception:
                pass

        self.lock = threading.Lock()
        self.latest_frame = None
        self.frame_seq = 0
        self.running = False
        self.thread = None

    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def start(self):
        if not self.is_opened():
            return False
        for _ in range(2):
            ok, fr = self.cap.read()
            if ok and fr is not None:
                self.latest_frame = fr
                self.frame_seq += 1
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        return True

    def _capture_loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                with self.lock:
                    self.latest_frame = frame
                    self.frame_seq += 1
            else:
                time.sleep(0.005)

    def read_latest(self):
        with self.lock:
            return self.frame_seq, self.latest_frame

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=0.5)
        if self.cap is not None:
            self.cap.release()

class AsyncInferenceWorker:
    """Runs AI object detection asynchronously in a background thread so live camera rendering never freezes."""

    def __init__(
        self,
        model,
        engine,
        imgsz: int = 480,
        conf: float = 0.18,
        class_ids=None,
        stabilize: bool = True,
        low_light: bool = True,
        use_half: bool = False,
    ):
        self.model = model
        self.engine = engine
        self.imgsz = imgsz
        self.conf = conf
        self.class_ids = class_ids
        self.stabilize = stabilize
        self.low_light = low_light
        self.use_half = use_half

        self.lock = threading.Lock()
        self.pending_frame = None
        self.latest_boxes = []
        self.inf_ms = 20.0
        self.inf_fps = 30.0
        self.result_seq = 0
        self.running = False
        self.thread = None

    def submit_frame(self, frame_bgr: np.ndarray):
        with self.lock:
            self.pending_frame = frame_bgr

    def get_latest_results(self):
        with self.lock:
            return self.result_seq, list(self.latest_boxes), self.inf_ms, self.inf_fps

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()

    def _worker_loop(self):
        while self.running:
            with self.lock:
                frame = self.pending_frame
                self.pending_frame = None
                model = self.model
                imgsz = self.imgsz
                conf = self.conf
                class_ids = self.class_ids
                stabilize = self.stabilize
                low_light = self.low_light
                use_half = self.use_half

            if frame is None:
                time.sleep(0.004)
                continue

            proc = enhance_low_light_bgr(frame, auto_only=True) if low_light else frame
            fh, fw = proc.shape[:2]

            t0 = time.perf_counter()
            raw_conf = max(0.08, conf * 0.55)
            results = model.predict(
                proc,
                imgsz=imgsz,
                conf=raw_conf,
                iou=0.45,
                max_det=50,
                classes=class_ids,
                half=use_half,
                verbose=False,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(dt_ms, 1.0)

            boxes = self.engine.extract_boxes_fast(
                results[0],
                model.names,
                fw,
                fh,
                stabilize=stabilize,
                smart_disambiguate=True,
                min_conf=conf,
            )

            with self.lock:
                self.latest_boxes = boxes
                self.inf_ms = dt_ms
                self.inf_fps = fps
                self.result_seq += 1

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=0.5)


class FullFrameVisionEngine:
    """
    Flagship Universal Multi-Object Vision Engine with <0.2ms IoU Tracker,
    Class-Balanced Thresholding, Temporal Anti-Flicker, Activity AI,
    Anti-Theft Guard, Scene Narrator, and Active-Learning Dataset Builder.
    """

    def __init__(self, max_trail: int = 20):
        self.max_trail = max_trail
        self.reset()

    def reset(self):
        self.trails = defaultdict(lambda: deque(maxlen=self.max_trail))
        self.captured_objects = {}
        self.dwell_frames = defaultdict(int)
        self.class_votes = defaultdict(lambda: defaultdict(float))
        self.smooth_boxes = {}
        self.prev_side = {}
        self.in_count = 0
        self.out_count = 0
        self.heatmap_acc = None
        self.frame_counter = 0
        self.last_boxes = []
        self.saved_samples_count = 0
        self.guard_state = defaultdict(lambda: {"seen_frames": 0, "last_seen_ts": 0.0, "alerted": False})
        self.recent_arrivals = deque(maxlen=4)
        self.known_seen_classes = set()
        self.active_tracks = {}
        self.next_track_id = 1

    def _assign_fast_track_ids(self, items: list) -> list:
        if not items:
            for tid in list(self.active_tracks.keys()):
                self.active_tracks[tid]["missed"] += 1
                if self.active_tracks[tid]["missed"] > 12:
                    del self.active_tracks[tid]
            return items

        used_tids = set()
        for item in items:
            box = (item["x1"], item["y1"], item["x2"], item["y2"])
            best_tid = None
            best_iou = 0.28
            for tid, tr in self.active_tracks.items():
                if tid in used_tids:
                    continue
                iou_val = compute_iou(box, tr["box"])
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_tid = tid
            if best_tid is None:
                best_tid = self.next_track_id
                self.next_track_id += 1
            used_tids.add(best_tid)
            self.active_tracks[best_tid] = {"box": box, "missed": 0}
            item["tid"] = best_tid

        for tid in list(self.active_tracks.keys()):
            if tid not in used_tids:
                self.active_tracks[tid]["missed"] += 1
                if self.active_tracks[tid]["missed"] > 12:
                    del self.active_tracks[tid]

        return items

    def extract_boxes_fast(
        self,
        result,
        class_names: dict,
        frame_w: int,
        frame_h: int,
        stabilize: bool = True,
        smart_disambiguate: bool = True,
        min_conf: float = 0.18,
    ) -> list:
        raw_items = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            self._assign_fast_track_ids([])
            self.last_boxes = []
            return raw_items

        xyxy_list = boxes.xyxy.tolist()
        cls_list = boxes.cls.tolist()
        conf_list = boxes.conf.tolist()
        id_list = boxes.id.tolist() if boxes.id is not None else None

        for i in range(len(xyxy_list)):
            x1, y1, x2, y2 = [int(v) for v in xyxy_list[i]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame_w - 1, x2), min(frame_h - 1, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            cid = int(cls_list[i])
            cname = class_names.get(cid, str(cid))
            conf = float(conf_list[i])
            tid = int(id_list[i]) if id_list is not None else -1
            raw_items.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "cls_id": cid, "cls_name": cname, "conf": conf, "tid": tid,
            })

        return self.postprocess_raw_items(
            raw_items,
            class_names,
            stabilize=stabilize,
            smart_disambiguate=smart_disambiguate,
            assign_tracks=(id_list is None),
            min_conf=min_conf,
        )

    def postprocess_raw_items(
        self,
        raw_items: list,
        class_names: dict,
        stabilize: bool = True,
        smart_disambiguate: bool = True,
        assign_tracks: bool = True,
        min_conf: float = 0.18,
    ) -> list:
        if not raw_items:
            self.last_boxes = []
            return []

        strict_classes = {"cell phone", "smartphone", "remote", "tv", "book", "box"}
        fine_classes = {
            "leather wallet", "wallet", "money bag", "purse", "eyeglasses",
            "sunglasses", "wristwatch", "keys", "pen", "earbuds", "charger",
            "power bank", "smartwatch", "ring", "scissors",
        }

        balanced = []
        for item in raw_items:
            cname = item["cls_name"].lower()
            c = item["conf"]
            if cname in strict_classes:
                req = max(min_conf, 0.34)
            elif cname in fine_classes:
                req = max(0.09, min_conf * 0.60)
            else:
                req = min_conf
            if c >= req:
                balanced.append(item)

        raw_items = balanced
        if not raw_items:
            self.last_boxes = []
            return []

        if smart_disambiguate:
            def _priority_score(d):
                cname = d["cls_name"].lower()
                bonus = 0.14 if cname in fine_classes else 0.0
                return d["conf"] + bonus

            raw_items.sort(key=_priority_score, reverse=True)
            filtered = []
            for cand in raw_items:
                c_box = (cand["x1"], cand["y1"], cand["x2"], cand["y2"])
                duplicate = False
                for kept in filtered:
                    k_box = (kept["x1"], kept["y1"], kept["x2"], kept["y2"])
                    if compute_iou(c_box, k_box) > 0.55:
                        duplicate = True
                        break
                if not duplicate:
                    filtered.append(cand)
            raw_items = filtered

        if assign_tracks:
            raw_items = self._assign_fast_track_ids(raw_items)

        parsed = []
        for item in raw_items:
            tid = item["tid"]
            cls_name = item["cls_name"]
            conf = item["conf"]
            x1, y1, x2, y2 = item["x1"], item["y1"], item["x2"], item["y2"]

            if stabilize and tid >= 0:
                votes = self.class_votes[tid]
                for k in list(votes.keys()):
                    votes[k] *= 0.55
                votes[cls_name] += conf
                best_cls = max(votes.items(), key=lambda kv: kv[1])[0]
                cls_name = best_cls
                for k, v in class_names.items():
                    if v.lower() == cls_name.lower():
                        item["cls_id"] = int(k)
                        break

                if tid in self.smooth_boxes:
                    px1, py1, px2, py2 = self.smooth_boxes[tid]
                    x1 = int(0.75 * x1 + 0.25 * px1)
                    y1 = int(0.75 * y1 + 0.25 * py1)
                    x2 = int(0.75 * x2 + 0.25 * px2)
                    y2 = int(0.75 * y2 + 0.25 * py2)
                self.smooth_boxes[tid] = (x1, y1, x2, y2)

            category = get_category(cls_name)
            parsed.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "cls_id": item["cls_id"], "cls_name": cls_name,
                "category": category, "conf": conf, "tid": tid,
            })

        self.last_boxes = parsed
        return parsed

    def detect_interactions(self, parsed_boxes: list) -> list:
        persons = [b for b in parsed_boxes if b["cls_name"].lower() == "person"]
        if not persons:
            return []

        interactions = []
        for p in persons:
            p_box = (p["x1"], p["y1"], p["x2"], p["y2"])
            for obj in parsed_boxes:
                cname = obj["cls_name"].lower()
                if cname == "person":
                    continue
                o_box = (obj["x1"], obj["y1"], obj["x2"], obj["y2"])
                if not boxes_overlap_or_near(p_box, o_box, margin_ratio=0.06):
                    continue
                if cname in ("cell phone", "smartphone"):
                    interactions.append("Person Using Phone")
                elif cname in ("laptop", "keyboard", "mouse"):
                    interactions.append("Working on Laptop")
                elif cname in ("backpack", "handbag", "suitcase"):
                    interactions.append("Carrying Bag")
                elif cname in ("bottle", "cup", "coffee mug"):
                    interactions.append("Holding Drink")
                elif cname in ("eyeglasses", "sunglasses"):
                    interactions.append("Wearing Eyewear")
                elif cname in ("headphones", "earbuds"):
                    interactions.append("Wearing Audio Gear")
        seen = set()
        return [x for x in interactions if not (x in seen or seen.add(x))]

    def evaluate_guard_alerts(self, present_classes_lower: set, guarded_targets: list) -> list:
        if not guarded_targets:
            return []
        now = time.time()
        missing_alerts = []
        for target in guarded_targets:
            t_low = target.strip().lower()
            st_obj = self.guard_state[t_low]
            if t_low in present_classes_lower:
                st_obj["seen_frames"] += 1
                st_obj["last_seen_ts"] = now
                st_obj["alerted"] = False
            else:
                if st_obj["seen_frames"] >= 3 and (now - st_obj["last_seen_ts"]) > 1.5:
                    st_obj["alerted"] = True
                    missing_alerts.append(target.title())
        return missing_alerts

    @staticmethod
    def _load_or_init_dataset_names(yaml_path: str, base_class_names: dict) -> dict:
        merged = {int(k): str(v) for k, v in base_class_names.items()}
        if os.path.exists(yaml_path):
            try:
                with open(yaml_path, "r", encoding="utf-8") as f:
                    in_names = False
                    for line in f:
                        stripped = line.strip()
                        if stripped == "names:":
                            in_names = True
                            continue
                        if in_names and ":" in stripped:
                            m = re.match(r"^(\d+)\s*:\s*(.+)$", stripped)
                            if m:
                                merged[int(m.group(1))] = m.group(2).strip()
            except Exception:
                pass
        return merged

    def save_training_sample(self, frame_bgr: np.ndarray, parsed_boxes: list, class_names: dict, out_dir: str = "dataset") -> int:
        if not parsed_boxes:
            return 0
        img_dir = os.path.join(out_dir, "images", "train")
        lbl_dir = os.path.join(out_dir, "labels", "train")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        yaml_path = os.path.join(out_dir, "data.yaml")
        merged_names = self._load_or_init_dataset_names(yaml_path, class_names)
        rev_lookup = {v.lower(): k for k, v in merged_names.items()}

        h, w = frame_bgr.shape[:2]
        stamp = f"sample_{int(time.time() * 1000)}"
        img_path = os.path.join(img_dir, f"{stamp}.jpg")
        lbl_path = os.path.join(lbl_dir, f"{stamp}.txt")

        cv2.imwrite(img_path, frame_bgr)
        lines = []
        for b in parsed_boxes:
            cname = str(b.get("cls_name", "")).strip()
            if cname.lower() in rev_lookup:
                cid = rev_lookup[cname.lower()]
            else:
                cid = (max(merged_names.keys()) + 1) if merged_names else 0
                merged_names[cid] = cname.lower()
                rev_lookup[cname.lower()] = cid

            xc = ((b["x1"] + b["x2"]) / 2.0) / float(w)
            yc = ((b["y1"] + b["y2"]) / 2.0) / float(h)
            bw = (b["x2"] - b["x1"]) / float(w)
            bh = (b["y2"] - b["y1"]) / float(h)
            lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        yaml_lines = [
            f"path: {os.path.abspath(out_dir)}",
            "train: images/train",
            "val: images/train",
            "names:",
        ]
        for k, v in sorted(merged_names.items()):
            yaml_lines.append(f"  {int(k)}: {v}")

        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write("\n".join(yaml_lines) + "\n")

        self.saved_samples_count += 1
        return len(lines)

    def render_frame(
        self,
        frame_bgr: np.ndarray,
        parsed_boxes: list,
        fps: float = 25.0,
        is_fresh_inference: bool = True,
        show_trails: bool = False,
        show_heatmap: bool = False,
        privacy_blur: bool = False,
        tripwire_enabled: bool = False,
        tripwire_pos: float = 0.55,
        watchlist_targets: list = None,
        guarded_targets: list = None,
        enable_interactions: bool = True,
        capture_crops: bool = True,
    ):
        self.frame_counter += 1
        h, w = frame_bgr.shape[:2]
        watchlist_set = set(t.strip().lower() for t in (watchlist_targets or []))

        if show_heatmap and (self.heatmap_acc is None or self.heatmap_acc.shape != (h, w)):
            self.heatmap_acc = np.zeros((h, w), dtype=np.float32)

        canvas = frame_bgr.copy()
        detections = []
        frame_counts = defaultdict(int)
        active_watchlist_alerts = []

        for b in parsed_boxes:
            frame_counts[b["cls_name"]] += 1

        present_lower = set(k.lower() for k in frame_counts.keys())

        if is_fresh_inference:
            for cls_k in frame_counts.keys():
                if cls_k not in self.known_seen_classes:
                    self.known_seen_classes.add(cls_k)
                    self.recent_arrivals.append(cls_k.title())

        interactions = self.detect_interactions(parsed_boxes) if enable_interactions else []
        missing_alerts = self.evaluate_guard_alerts(present_lower, guarded_targets) if is_fresh_inference else []

        line_y = int(h * tripwire_pos)

        for b in parsed_boxes:
            x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
            cls_name = b["cls_name"]
            category = b["category"]
            conf = b["conf"]
            tid = b["tid"]
            is_watch = cls_name.lower() in watchlist_set

            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            color = (68, 68, 239) if is_watch else get_category_color(category)

            if is_watch:
                active_watchlist_alerts.append(cls_name.title())

            if is_fresh_inference:
                if tid >= 0:
                    self.dwell_frames[tid] += 1
                    if tripwire_enabled:
                        curr_side = "bottom" if cy >= line_y else "top"
                        if tid in self.prev_side and self.prev_side[tid] != curr_side:
                            if self.prev_side[tid] == "top" and curr_side == "bottom":
                                self.in_count += 1
                            else:
                                self.out_count += 1
                        self.prev_side[tid] = curr_side

                if show_heatmap and self.heatmap_acc is not None:
                    cv2.circle(self.heatmap_acc, (cx, cy), max(12, int(min(w, h) * 0.025)), 1.0, -1)

                if capture_crops:
                    prev = self.captured_objects.get(cls_name)
                    if prev is None or (conf - prev["conf"] > 0.12):
                        pad = 6
                        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
                        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
                        crop = frame_bgr[cy1:cy2, cx1:cx2]
                        if crop.size > 0:
                            ch, cw = crop.shape[:2]
                            if cw > 150:
                                scale = 150.0 / cw
                                crop = cv2.resize(crop, (150, max(1, int(ch * scale))), interpolation=cv2.INTER_AREA)
                            ok_jpg, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 72])
                            if ok_jpg:
                                self.captured_objects[cls_name] = {
                                    "name": cls_name.title(),
                                    "category": category,
                                    "conf": conf,
                                    "count": frame_counts[cls_name],
                                    "crop_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
                                }
                    else:
                        self.captured_objects[cls_name]["count"] = frame_counts[cls_name]

            dwell_sec = round(self.dwell_frames[tid] / max(fps, 1.0), 1) if tid >= 0 else 0.0

            if privacy_blur and cls_name.lower() == "person":
                roi = canvas[y1:y2, x1:x2]
                if roi.size > 0:
                    k = max(23, ((x2 - x1) // 3) | 1)
                    canvas[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)

            roi_box = canvas[y1:y2, x1:x2]
            if roi_box.size > 0:
                color_patch = np.full_like(roi_box, color)
                alpha = 0.20 if is_watch else 0.11
                cv2.addWeighted(color_patch, alpha, roi_box, 1.0 - alpha, 0, roi_box)

            thickness = 3 if is_watch else 2
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

            prefix = "ALERT: " if is_watch else ""
            dwell_part = f" | {dwell_sec}s" if dwell_sec >= 1.0 else ""
            title_txt = f"{prefix}{cls_name.title()} | {category} | {conf:.0%}{dwell_part}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.44
            (tw, th), _ = cv2.getTextSize(title_txt, font, font_scale, 1)

            pill_y1 = max(0, y1 - th - 8)
            pill_y2 = max(th + 8, y1)
            pill_x2 = min(w, x1 + tw + 10)

            cv2.rectangle(canvas, (x1, pill_y1), (pill_x2, pill_y2), color, -1)
            txt_color = (255, 255, 255) if is_watch else (15, 17, 21)
            cv2.putText(
                canvas,
                title_txt,
                (x1 + 5, pill_y2 - 4),
                font,
                font_scale,
                txt_color,
                1,
                cv2.LINE_AA,
            )

            if show_trails and tid >= 0:
                if is_fresh_inference:
                    self.trails[tid].append((cx, cy))
                if len(self.trails[tid]) > 1:
                    pts = list(self.trails[tid])
                    for j in range(1, len(pts)):
                        cv2.line(canvas, pts[j - 1], pts[j], color, 2)

            detections.append({
                "Object": cls_name.title(),
                "Category": category,
                "Confidence": f"{conf:.1%}",
                "Dwell (s)": dwell_sec,
                "Track ID": f"#{tid}" if tid >= 0 else "-",
                "Size": f"{x2 - x1}x{y2 - y1}px",
            })

        if interactions:
            act_banner = "Activity: " + " | ".join(interactions[:3])
            (atw, ath), _ = cv2.getTextSize(act_banner, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
            cv2.rectangle(canvas, (10, h - ath - 16), (min(w - 10, 22 + atw), h - 6), (22, 25, 32), -1)
            cv2.rectangle(canvas, (10, h - ath - 16), (min(w - 10, 22 + atw), h - 6), (59, 130, 246), 1)
            cv2.putText(
                canvas,
                act_banner,
                (16, h - 11),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (147, 197, 253),
                1,
                cv2.LINE_AA,
            )

        if tripwire_enabled:
            cv2.line(canvas, (0, line_y), (w, line_y), (59, 130, 246), 2)
            cv2.putText(
                canvas,
                f"VIRTUAL LINE  |  IN: {self.in_count}   OUT: {self.out_count}",
                (12, max(22, line_y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (59, 130, 246),
                2,
                cv2.LINE_AA,
            )

        if show_heatmap and self.heatmap_acc is not None and self.heatmap_acc.max() > 0:
            norm_map = np.uint8(255 * (self.heatmap_acc / self.heatmap_acc.max()))
            colored_map = cv2.applyColorMap(norm_map, cv2.COLORMAP_JET)
            mask = norm_map > 15
            blended = cv2.addWeighted(canvas, 0.65, colored_map, 0.35, 0)
            canvas[mask] = blended[mask]

        scene_badge, narrator_text = infer_scene_context(frame_counts, interactions)
        return {
            "canvas": canvas,
            "detections": detections,
            "scene_badge": scene_badge,
            "narrator_text": narrator_text,
            "watch_alerts": list(set(active_watchlist_alerts)),
            "missing_alerts": missing_alerts,
            "recent_arrivals": list(self.recent_arrivals),
        }