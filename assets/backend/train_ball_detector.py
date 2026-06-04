"""
Halısaha Top + Kale Detektörü — Eğitim Scripti
================================================
Kullanım:
  1. pip install roboflow ultralytics
  2. python3 train_ball_detector.py --collect   # Kendi sahandan veri topla
  3. python3 train_ball_detector.py --train     # Eğit
  4. python3 train_ball_detector.py --test      # Test et

Çıktı: ball_goal.pt → bu dosyayı ~/.ai_commentator_backend/ içine koy
"""

import argparse
import os
import sys
import time
from pathlib import Path

# ─── Ayarlar ──────────────────────────────────────────────────────────────────

# Roboflow API key — https://app.roboflow.com > Settings > API Keys
ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY", "")

# Eğitim klasörü
TRAIN_DIR = Path.home() / ".ai_commentator_training"
DATASET_DIR = TRAIN_DIR / "dataset"
MODEL_OUT   = Path.home() / ".ai_commentator_backend" / "ball_goal.pt"

# Eğitim parametreleri
EPOCHS      = 80        # 80 epoch genelde yeterli
IMG_SIZE    = 640
BATCH       = 8         # MPS için düşük batch
BASE_MODEL  = "yolo11n.pt"   # Nano — hız öncelikli

# Sınıf tanımları (eğitim sonrası)
# 0 = top, 1 = kale
CLASS_NAMES = ["top", "kale"]


# ─── Adım 1: Roboflow'dan veri indir ─────────────────────────────────────────

def download_datasets():
    """Roboflow'dan futsal ball + goal dataset indir ve birleştir."""
    try:
        from roboflow import Roboflow
    except ImportError:
        print("❌ roboflow paketi eksik: pip install roboflow")
        sys.exit(1)

    if not ROBOFLOW_API_KEY:
        print("❌ ROBOFLOW_API_KEY eksik!")
        print("   export ROBOFLOW_API_KEY='your_key_here'")
        print("   Ücretsiz key: https://app.roboflow.com > Settings > API Keys")
        sys.exit(1)

    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    rf = Roboflow(api_key=ROBOFLOW_API_KEY)

    print("📥 Futsal ball dataset indiriliyor...")
    # Futsal Ball Detection — ScaptureSports
    proj = rf.workspace("scapturesports-ball-detectiontest").project("futsal-ball-detection-p0e0s")
    dataset1 = proj.version(1).download("yolov11", location=str(DATASET_DIR / "futsal_ball"))
    print(f"✅ Futsal ball: {dataset1.location}")

    print("📥 Soccer ball tracker dataset indiriliyor...")
    # Genel soccer ball — küçük top tespiti için
    proj2 = rf.workspace("ball-tracker").project("yolo_soccer_ball_tracker")
    dataset2 = proj2.version(1).download("yolov11", location=str(DATASET_DIR / "soccer_ball"))
    print(f"✅ Soccer ball: {dataset2.location}")

    # Veri setlerini birleştir
    _merge_datasets(
        sources=[
            DATASET_DIR / "futsal_ball",
            DATASET_DIR / "soccer_ball",
        ],
        out=DATASET_DIR / "merged",
        class_mapping={
            # her dataset'teki sınıf adı → bizim sınıf id'miz
            "ball": 0, "Ball": 0, "soccer ball": 0, "Football": 0,
            "goal": 1, "Goal": 1,
        }
    )
    print(f"\n✅ Birleştirilmiş dataset: {DATASET_DIR / 'merged'}")


def _merge_datasets(sources: list, out: Path, class_mapping: dict):
    """Birden fazla YOLO formatı dataseti birleştir, sınıf id'lerini normalize et."""
    import shutil
    import yaml

    for split in ("train", "valid", "test"):
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)

    merged_classes = sorted(set(class_mapping.values()))
    img_count = 0

    for src in sources:
        if not src.exists():
            continue
        # YAML'den kaynak sınıfları oku
        yaml_path = src / "data.yaml"
        if not yaml_path.exists():
            continue
        with open(yaml_path) as f:
            src_yaml = yaml.safe_load(f)
        src_names = src_yaml.get("names", [])

        for split in ("train", "valid", "test"):
            img_dir = src / split / "images"
            lbl_dir = src / split / "labels"
            if not img_dir.exists():
                continue

            for img_path in img_dir.glob("*.*"):
                lbl_path = lbl_dir / (img_path.stem + ".txt")
                if not lbl_path.exists():
                    continue

                # Label'ları yeniden yaz
                new_lines = []
                for line in lbl_path.read_text().strip().splitlines():
                    parts = line.split()
                    if not parts:
                        continue
                    old_cls = int(parts[0])
                    if old_cls >= len(src_names):
                        continue
                    cls_name = src_names[old_cls]
                    new_cls = class_mapping.get(cls_name, -1)
                    if new_cls < 0:
                        continue
                    new_lines.append(f"{new_cls} {' '.join(parts[1:])}")

                if not new_lines:
                    continue

                # Kopyala
                new_name = f"{img_count:06d}{img_path.suffix}"
                import shutil as sh
                sh.copy(img_path, out / split / "images" / new_name)
                (out / split / "labels" / f"{img_count:06d}.txt").write_text("\n".join(new_lines))
                img_count += 1

    # data.yaml yaz
    yaml_content = {
        "path": str(out.resolve()),
        "train": "train/images",
        "val":   "valid/images",
        "test":  "test/images",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    with open(out / "data.yaml", "w") as f:
        import yaml
        yaml.dump(yaml_content, f, allow_unicode=True)

    print(f"   Toplam {img_count} görüntü birleştirildi")


# ─── Adım 2: Kendi sahandan veri topla ───────────────────────────────────────

def collect_from_camera(camera_source: str = "0", duration_sec: int = 60):
    """
    Kamerandan veri topla — bu frame'leri sonra Roboflow'a yükleyip
    annotation yapabilirsin (ücretsiz).

    Kullanım: python3 train_ball_detector.py --collect --camera 0 --duration 60
    """
    import cv2

    out_dir = TRAIN_DIR / "my_frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    src = int(camera_source) if camera_source.isdigit() else camera_source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"❌ Kamera açılamadı: {camera_source}")
        return

    print(f"📹 Kameradan veri toplanıyor ({duration_sec}s)...")
    print(f"   Kayıt klasörü: {out_dir}")
    print("   'q' ile durdur")

    t0 = time.monotonic()
    saved = 0
    frame_idx = 0

    while time.monotonic() - t0 < duration_sec:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        # Her 5 frame'de bir kaydet (12fps eşdeğeri 60fps kameradan)
        if frame_idx % 5 == 0:
            fname = out_dir / f"frame_{saved:06d}.jpg"
            cv2.imwrite(str(fname), frame)
            saved += 1

        # Önizleme
        cv2.putText(frame, f"Kaydedilen: {saved} | {int(time.monotonic()-t0)}s/{duration_sec}s",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.imshow("Veri Toplama", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n✅ {saved} frame kaydedildi: {out_dir}")
    print("\nSonraki adım:")
    print("1. https://app.roboflow.com adresine git")
    print("2. Yeni proje oluştur: 'Object Detection'")
    print("3. Sınıflar: 'top', 'kale'")
    print(f"4. {out_dir} klasöründeki frame'leri yükle")
    print("5. En az 50-100 top, 20-30 kale annotation yap")
    print("6. Export → YOLOv11 formatında indir")
    print(f"7. İndirilen klasörü {DATASET_DIR}/my_data olarak kaydet")
    print("8. python3 train_ball_detector.py --train-custom")


# ─── Adım 3: Eğitim ──────────────────────────────────────────────────────────

def train(dataset_yaml: str = None):
    """Modeli eğit."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("❌ ultralytics eksik: pip install ultralytics")
        sys.exit(1)

    if dataset_yaml is None:
        yaml_path = DATASET_DIR / "merged" / "data.yaml"
        if not yaml_path.exists():
            print("❌ Dataset bulunamadı. Önce --download veya --collect çalıştır.")
            sys.exit(1)
        dataset_yaml = str(yaml_path)

    print(f"🏋️  Eğitim başlıyor...")
    print(f"   Model: {BASE_MODEL}")
    print(f"   Dataset: {dataset_yaml}")
    print(f"   Epoch: {EPOCHS}, Batch: {BATCH}, ImgSize: {IMG_SIZE}")
    print(f"   Device: MPS (Apple Silicon)\n")

    model = YOLO(BASE_MODEL)

    results = model.train(
        data=dataset_yaml,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device="mps",
        project=str(TRAIN_DIR / "runs"),
        name="ball_goal",
        # Küçük nesne tespiti için optimize parametreler
        mosaic=1.0,          # veri çeşitlendirme — küçük nesneler için kritik
        scale=0.5,           # ölçek varyasyonu
        degrees=10.0,        # hafif rotasyon
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        # Küçük nesne için anchor ayarı
        close_mosaic=10,     # son 10 epoch'ta mosaic kapat
        patience=20,         # 20 epoch iyileşme olmazsa dur
        save_period=20,      # her 20 epoch checkpoint
        val=True,
        plots=True,
    )

    # En iyi modeli kopyala
    best = Path(results.save_dir) / "weights" / "best.pt"
    if best.exists():
        MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy(best, MODEL_OUT)
        print(f"\n✅ Model kaydedildi: {MODEL_OUT}")
        print(f"   mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.3f}")
    else:
        print(f"❌ En iyi model bulunamadı: {results.save_dir}")


def train_custom():
    """Kullanıcının kendi annotation'larıyla eğit."""
    yaml_path = DATASET_DIR / "my_data" / "data.yaml"
    if not yaml_path.exists():
        print(f"❌ {yaml_path} bulunamadı.")
        print("   Roboflow'dan export ettiğin klasörü buraya koy.")
        sys.exit(1)
    train(str(yaml_path))


# ─── Adım 4: Test ────────────────────────────────────────────────────────────

def test(camera_source: str = "0"):
    """Eğitilmiş modeli kameradan test et."""
    try:
        from ultralytics import YOLO
        import cv2
    except ImportError:
        print("❌ Bağımlılıklar eksik")
        sys.exit(1)

    if not MODEL_OUT.exists():
        print(f"❌ Model bulunamadı: {MODEL_OUT}")
        print("   Önce --train çalıştır")
        sys.exit(1)

    model = YOLO(str(MODEL_OUT))
    src = int(camera_source) if camera_source.isdigit() else camera_source
    cap = cv2.VideoCapture(src)

    print(f"🎯 Test başlatıldı. 'q' ile çık.")
    print(f"   Model: {MODEL_OUT}")
    print(f"   Sınıflar: {CLASS_NAMES}")

    fps_list = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.monotonic()
        results = model.predict(frame, conf=0.25, verbose=False, device="mps")
        dt = time.monotonic() - t0
        fps = 1 / dt if dt > 0 else 0
        fps_list.append(fps)

        ann = results[0].plot()

        # Tespit istatistikleri
        boxes = results[0].boxes
        n_ball = sum(1 for c in boxes.cls if int(c) == 0)
        n_goal = sum(1 for c in boxes.cls if int(c) == 1)
        avg_fps = sum(fps_list[-30:]) / len(fps_list[-30:])

        cv2.putText(ann, f"FPS: {avg_fps:.0f} | Top: {n_ball} | Kale: {n_goal}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Ball+Goal Detector Test", ann)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    avg = sum(fps_list) / len(fps_list) if fps_list else 0
    print(f"\nOrtalama FPS: {avg:.1f}")


# ─── Adım 5: Hızlı Demo — mevcut model ile ───────────────────────────────────

def demo_current(camera_source: str = "0"):
    """
    Eğitilmiş model olmadan bile çalışır.
    COCO yolo11s modeli ile top/kale tespitini gösterir
    ve hangi frame'lerin annotation için uygun olduğunu işaretler.
    """
    try:
        from ultralytics import YOLO
        import cv2
    except ImportError:
        sys.exit(1)

    model_path = Path.home() / ".ai_commentator_backend" / "yolo11s.pt"
    if not model_path.exists():
        model_path = Path("yolo11s.pt")

    model = YOLO(str(model_path))
    src = int(camera_source) if camera_source.isdigit() else camera_source
    cap = cv2.VideoCapture(src)

    out_dir = TRAIN_DIR / "auto_frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0

    print("📸 Demo + otomatik annotation frame toplama")
    print(f"   Top görüldüğünde frame kaydedilir: {out_dir}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Sadece top ve kale sınıfları
        results = model.predict(frame, classes=[32, 37], conf=0.1, verbose=False)
        ann = results[0].plot()

        boxes = results[0].boxes
        has_ball = any(int(c) == 32 for c in boxes.cls)

        # Top görüldüğünde otomatik kaydet
        if has_ball and saved % 30 == 0:
            cv2.imwrite(str(out_dir / f"auto_{saved:06d}.jpg"), frame)
        if has_ball:
            saved += 1

        status = f"TOP GÖRÜLDÜ! ({saved} frame)" if has_ball else "Top yok..."
        color = (0, 255, 0) if has_ball else (0, 0, 255)
        cv2.putText(ann, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("Demo", ann)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Halısaha Top+Kale Detektörü")
    parser.add_argument("--download",      action="store_true", help="Roboflow'dan dataset indir")
    parser.add_argument("--collect",       action="store_true", help="Kamerandan frame topla")
    parser.add_argument("--train",         action="store_true", help="İndirilen dataset ile eğit")
    parser.add_argument("--train-custom",  action="store_true", help="Kendi annotation'larınla eğit")
    parser.add_argument("--test",          action="store_true", help="Eğitilmiş modeli test et")
    parser.add_argument("--demo",          action="store_true", help="Mevcut model ile demo")
    parser.add_argument("--camera",        default="0",         help="Kamera kaynağı (0, 1, rtsp://...)")
    parser.add_argument("--duration",      type=int, default=60, help="Veri toplama süresi (sn)")
    args = parser.parse_args()

    if args.download:
        download_datasets()
    elif args.collect:
        collect_from_camera(args.camera, args.duration)
    elif args.train:
        train()
    elif args.train_custom:
        train_custom()
    elif args.test:
        test(args.camera)
    elif args.demo:
        demo_current(args.camera)
    else:
        print(__doc__)
        parser.print_help()
