"""
VigilEdge Universal — Custom Model Fine-Tuning Script
-----------------------------------------------------
Fine-tunes a custom YOLO model on all auto-captured and manually labeled
samples stored in dataset/ (including newly created custom object classes).

Usage:
    python train_custom.py
"""
import os
import shutil
from ultralytics import YOLO


def main():
    data_yaml = os.path.join("dataset", "data.yaml")
    train_imgs = os.path.join("dataset", "images", "train")

    if not os.path.exists(data_yaml) or not os.path.exists(train_imgs):
        print("[!] No training samples found yet.")
        print("    1. Launch VigilEdge: streamlit run app.py")
        print("    2. Capture samples via 'Save Training Sample' or the 'Training Studio' tab.")
        print("    3. Re-run: python train_custom.py")
        return

    samples = [f for f in os.listdir(train_imgs) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    if not samples:
        print("[!] dataset/images/train is empty. Capture at least 10-20 samples first.")
        return

    print(f"[+] Found {len(samples)} labeled training images in {train_imgs}")

    base_weights = "yolo11s.pt" if os.path.exists("yolo11s.pt") else "yolo11n.pt"
    print(f"[+] Fine-tuning base model: {base_weights} ...")

    model = YOLO(base_weights)
    model.train(
        data=data_yaml,
        epochs=25,
        imgsz=480,
        batch=8,
        project="runs_vigiledge",
        name="custom_tune",
        exist_ok=True,
    )

    best_pt = os.path.join("runs_vigiledge", "custom_tune", "weights", "best.pt")
    if os.path.exists(best_pt):
        os.makedirs("models", exist_ok=True)
        dest_pt = os.path.join("models", "vigiledge_custom.pt")
        shutil.copy2(best_pt, dest_pt)
        print(f"\n[SUCCESS] Custom trained model saved to: {dest_pt}")
        print("          Restart VigilEdge and select 'models/vigiledge_custom.pt' from AI Vision Engine!")


if __name__ == "__main__":
    main()