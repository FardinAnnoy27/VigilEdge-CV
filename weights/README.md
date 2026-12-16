# 🛡️ VigilEdge — Real-Time Zero-Shot Vision & Smart Analytics AI

**VigilEdge** is an end-to-end, low-latency Computer Vision and Edge Surveillance platform built with **YOLOv8-World**, **CLIP**, **OpenCV**, and **Streamlit**. Unlike traditional detectors restricted to fixed classes, VigilEdge enables **open-vocabulary ("Detect Anything")** object recognition via natural text prompts—alongside real-time anti-theft alerts, privacy masking, spatial analytics, and an interactive in-app dataset annotation studio.

---

## ✨ Key Features

* **🔍 Zero-Shot "Detect Anything" (Open-Vocabulary):** Dynamically detect custom objects (e.g., *leather wallet, eyeglasses, wristwatch, keys*) on the fly using text prompts—no model retraining required.
* **⚡ Zero-Lag Multi-Threaded Pipeline:** Decouples webcam frame capture (`ThreadedCamera` daemon thread) from asynchronous AI inference to maintain smooth live display FPS without UI blocking.
* **🚨 Anti-Theft / Missing Object Guard:** Monitors designated high-value items in real time and triggers instant browser voice alerts and **Telegram Bot notifications** if an item is removed from the scene.
* **📊 Spatial Analytics & Privacy Controls:**
  * **Virtual Line Counter & Motion Trails:** Tracks directional object movement (`IN` / `OUT` counts) across configurable tripwires.
  * **Privacy Blur:** Automatically blurs detected individuals in real time for privacy-compliant monitoring.
  * **AI Scene Narrator & Activity Recognition:** Generates live contextual summaries and detects human-object interactions (e.g., phone usage, eyewear).
* **🎯 Interactive Training Studio:** Grab frames directly from live video or image uploads, draw manual bounding boxes inside the browser, export YOLO-formatted datasets, and fine-tune custom weights via `train_custom.py`.
* **📁 Multi-Source Audit & CSV Export:** Supports **Live Webcam**, **Video Files (`MP4/AVI/MOV`)**, and **Image Uploads**, complete with auto-cropped object thumbnails and downloadable CSV audit logs.

---

## 🏗️ Project Structure

```text
VigilEdge-CV/
├── app.py                  # Main Streamlit UI, state management & async worker orchestration
├── train_custom.py         # Custom YOLOv8 fine-tuning script for user-annotated datasets
├── requirements.txt        # Python dependencies
├── src/
│   ├── vision_engine.py    # ThreadedCamera, YOLOv8-World/CLIP inference, tracking & overlays
│   └── taxonomy.py         # Object categories, activity heuristics & scene narration rules
├── models/                 # Pretrained & custom fine-tuned weights (auto-downloaded)
└── dataset/                # Auto-saved & manually annotated training samples