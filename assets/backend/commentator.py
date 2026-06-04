# import asyncio
# import io
# import os
# import random
# import subprocess
# import sys
# import time
# import threading
# import tempfile
# import math
# from collections import deque
# from dataclasses import dataclass, field

# import cv2
# import numpy as np
# from PIL import Image
# from flask import Flask, Response, render_template_string, jsonify
# from google import genai
# from google.genai import types
# from ultralytics import YOLO
# from boxmot import StrongSort
# from elevenlabs.client import AsyncElevenLabs

# # ─── Ayarlar ──────────────────────────────────────────────────────────────────

# GEMINI_API_KEY    = os.environ.get("GEMINI_API_KEY", "")
# ELEVEN_API_KEY    = os.environ.get("ELEVEN_API_KEY", "")
# ELEVEN_VOICE_ID   = "i6JLbuJMJyVeaKxRSePE" 
# GEMINI_MODEL      = "gemini-2.5-flash" 
# JPEG_QUALITY      = 75
# GEMINI_RES        = (640, 360)    
# YOLO_RES          = (640, 360)
# YOLO_INTERVAL     = 0.1
# GEMINI_INTERVAL_CALM   = 3.5     
# GEMINI_INTERVAL_ACTION = 1.5     
# WARMUP_FRAMES     = 30
# SHORT_COMMENT_CHARS = 60         

# # ─── Kamera Kaynağı ───────────────────────────────────────────────────────────
# _cam_env = os.environ.get("CAMERA_SOURCE", "0")
# CAMERA_SOURCE: int | str = int(_cam_env) if _cam_env.isdigit() else _cam_env

# ZONES = {
#     (0, 0): "Sol Alt",  (1, 0): "Orta Alt",  (2, 0): "Sag Alt",
#     (0, 1): "Sol Ust",  (1, 1): "Orta Ust",  (2, 1): "Sag Ust",
# }

# # ─── State ────────────────────────────────────────────────────────────────────

# @dataclass
# class MatchState:
#     start_time: float = field(default_factory=time.monotonic)
#     commentary_history: deque = field(default_factory=lambda: deque(maxlen=5))
#     total_commentaries: int = 0
#     last_commentary: str = ""
#     last_detections: list = field(default_factory=list)
#     score: list = field(default_factory=lambda: [0, 0])
#     roster: dict = field(default_factory=dict)
#     camera_ok: bool = True
#     is_commentary_active: bool = False
#     # Kayıt modu
#     registration_mode: bool = False
#     registration_target_id: int | None = None   # şu an isim beklenen ID
    
#     # Top takibi
#     last_ball_pos: tuple[int, int] | None = None
#     last_ball_time: float = 0.0
#     ball_speed_px_per_sec: float = 0.0
#     peak_ball_speed: float = 0.0      # son possession değişiminden bu yana max hız
#     ball_x_norm: float = 0.5          # 0.0=sol kale, 1.0=sağ kale (normalize)

#     # Yorum akışı — zaman bazlı sıfırlama için
#     last_pass_time: float = 0.0       # son sahiplik değişimi zamanı

#     # Olaylar
#     is_shot_detected: bool = False
#     is_freekick_setup: bool = False
#     is_goal_detected: bool = False
#     goal_team: int = -1              # 0=sol kale, 1=sağ kale
#     last_goal_time: float = 0.0     # gol double-count önleme: son golün zamanı

#     # Şut false-positive filtresi: son güvenilir top pozisyonu
#     last_reliable_ball_pos: tuple[int, int] | None = None
#     last_reliable_ball_time: float = 0.0

#     # Top sahibi — 3 frame tutarlılık sonrası onaylanır (titreşimi önler)
#     closest_player_to_ball: str | None = None
#     possession_candidate: str | None = None
#     possession_candidate_frames: int = 0
#     confirmed_possessor: str | None = None
#     last_confirmed_possessor: str | None = None

#     # Oyuncu dokunma sayacı {isim: sayı}
#     touch_counts: dict = field(default_factory=dict)

#     # Yorum akışı kontrolü
#     pass_sequence_count: int = 0
#     suppressed_until: float = 0.0
#     opening_done: bool = False

#     # Devre sistemi
#     half: int = 1                    # 1. veya 2. devre
#     half_start_time: float = field(default_factory=time.monotonic)

#     @property
#     def elapsed_minutes(self) -> int:
#         if not self.is_commentary_active:
#             return 0
#         return int((time.monotonic() - self.half_start_time) / 60)

#     @property
#     def half_elapsed_minutes(self) -> int:
#         return int((time.monotonic() - self.half_start_time) / 60)

# # ─── YOLO + BoxMOT (Re-ID) ────────────────────────────────────────────────────

# class YOLOTracker:
#     def __init__(self):
#         print("⏳ YOLO11s + StrongSORT yükleniyor...")
#         self.model = YOLO("yolo11s.pt")
#         from pathlib import Path

#         # Özel top+kale modeli: train_ball_detector.py ile eğitilmişse kullan
#         _ball_model_path = Path(os.path.expanduser("~/.ai_commentator_backend/ball_goal.pt"))
#         if _ball_model_path.exists():
#             self.ball_goal_model = YOLO(str(_ball_model_path))
#             print(f"✅ Özel top+kale modeli yüklendi: {_ball_model_path}")
#         else:
#             self.ball_goal_model = None
#             print("ℹ️  ball_goal.pt bulunamadı — COCO modeli (class 32/37) kullanılacak")

#         # StrongSORT: en güçlü Re-ID tracker
#         # osnet_x1_0 = tam boyut model → osnet_x0_25'ten çok daha iyi görünüm eşleştirme
#         self.tracker = StrongSort(
#             reid_weights=Path('osnet_x1_0_msmt17.pt'),
#             device='mps',
#             half=True,
#             max_age=6000,           # 10 dk → oyuncu soyunma odasına girip çıkabilir
#             nn_budget=300,          # her track için saklanan görünüm sayısı
#             max_cosine_distance=0.4, # Re-ID eşik: 0.4 iyi denge (düşük=katı, yüksek=gevşek)
#         )
#         print("✅ StrongSORT + osnet_x1_0 hazır (max_age=6000)")
#         # Warm-up: ilk inference yavaş olur, başta bir kez çalıştır
#         import numpy as _np
#         _dummy = _np.zeros((360, 640, 3), dtype=_np.uint8)
#         self.model.predict(_dummy, classes=[0], conf=0.45, verbose=False, device="mps")
#         if self.ball_goal_model:
#             self.ball_goal_model.predict(_dummy, classes=[0, 1], conf=0.15, verbose=False, device="mps")
#         else:
#             self.model.predict(_dummy, classes=[32, 37], conf=0.15, verbose=False, device="mps")

#     def process(self, frame: np.ndarray, state: MatchState) -> tuple[np.ndarray, list[dict], list[dict]]:
#         # Kişi tespiti: yolo11s, sadece class 0
#         person_results = self.model.predict(frame, classes=[0], conf=0.45, verbose=False, device="mps")

#         # Top + Kale: özel model varsa onu kullan (class 0=top, 1=kale), yoksa COCO 32/37
#         if self.ball_goal_model:
#             ball_goal_results = self.ball_goal_model.predict(frame, classes=[0, 1], conf=0.15, verbose=False, device="mps")
#             _BALL_CLS = 0   # ball_goal.pt: 0=top
#             _GOAL_CLS = 1   # ball_goal.pt: 1=kale
#         else:
#             ball_goal_results = self.model.predict(frame, classes=[32, 37], conf=0.15, verbose=False, device="mps")
#             _BALL_CLS = 32  # COCO: 32=top
#             _GOAL_CLS = 37  # COCO: 37=spor ayakkabı ≈ kale (en yakın COCO sınıfı)

#         dets = []
#         for box in person_results[0].boxes:
#             b = box.xyxy[0].tolist()
#             conf = float(box.conf)
#             dets.append([b[0], b[1], b[2], b[3], conf, 0])

#         person_dets = np.array(dets) if dets else np.empty((0, 6))
#         tracks = self.tracker.update(person_dets, frame)

#         detections = []
#         h, w = frame.shape[:2]
#         annotated = frame.copy()

#         # Kayıt modunda: isimsiz oyunculardan ilkini otomatik hedefle
#         if state.registration_mode:
#             visible_ids = [int(t[4]) for t in tracks]
#             unnamed_visible = [tid for tid in visible_ids if tid not in state.roster]
#             if unnamed_visible:
#                 # Zaten hedef varsa ve hâlâ görünüyorsa koru, yoksa ilk isimsizi seç
#                 if state.registration_target_id not in unnamed_visible:
#                     state.registration_target_id = unnamed_visible[0]
#             else:
#                 state.registration_target_id = None  # Tüm görünenler isimli

#         for t in tracks:
#             x1, y1, x2, y2, track_id, conf, cls, ind = t
#             x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
#             track_id = int(track_id)
#             cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
#             zone_x, zone_y = min(int(cx / (w / 3)), 2), min(int(cy / (h / 2)), 1)
#             zone = ZONES.get((zone_x, zone_y), "Merkez")
#             player_name = state.roster.get(track_id, f"Oyuncu_{track_id}")
#             is_named = track_id in state.roster
#             is_target = track_id == state.registration_target_id

#             detections.append({"id": track_id, "name": player_name, "zone": zone,
#                                 "cx": cx, "cy": cy, "is_named": is_named})

#             # Renk: hedef=sarı yanıp söner, isimli=yeşil, isimsiz=gri
#             if state.registration_mode and is_target:
#                 color = (0, 220, 255)   # sarı — isim bekleniyor
#                 thickness = 3
#                 cv2.putText(annotated, "► İSİM GİR ◄", (x1, y1 - 22),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
#             elif is_named:
#                 color = (0, 255, 100)   # yeşil — kayıtlı
#                 thickness = 2
#             else:
#                 color = (160, 160, 160) # gri — isimsiz
#                 thickness = 1

#             cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
#             cv2.putText(annotated, f"{player_name}", (x1, y1 - 5),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

#         # 2. Top ve Kale — özel model (ball_goal.pt) veya COCO fallback
#         ball_detections = []
#         state.is_shot_detected = False
#         state.is_freekick_setup = False
#         state.is_goal_detected = False
#         state.closest_player_to_ball = None
#         now = time.monotonic()

#         # Kale bbox'larını topla — gol tespitinde kullanılacak
#         goal_boxes: list[tuple[int, int, int, int]] = []

#         for box in ball_goal_results[0].boxes:
#             cls = int(box.cls)
#             bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())

#             if cls == _GOAL_CLS:  # KALE
#                 goal_boxes.append((bx1, by1, bx2, by2))
#                 cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (255, 0, 255), 3)
#                 cv2.putText(annotated, "KALE", (bx1, by1 - 10),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)
#                 continue

#             if cls == _BALL_CLS:  # TOP
#                 bcx, bcy = (bx1 + bx2) // 2, (by1 + by2) // 2

#                 # Ortalama oyuncu bbox genişliği → mesafe normalize için referans
#                 avg_player_w = 80  # px varsayılan
#                 if detections:
#                     avg_player_w = max(40, w // max(len(detections), 1) // 2)
#                 # Top sahibi: oyuncunun 1.5 bbox genişliği içindeyse sahip sayılır
#                 possession_thresh = avg_player_w * 1.5

#                 # En yakın oyuncuyu bul
#                 min_dist, current_candidate = float("inf"), None
#                 for d in detections:
#                     dist = math.hypot(bcx - d["cx"], bcy - d["cy"])
#                     if dist < min_dist:
#                         min_dist, current_candidate = dist, d["name"]
#                 state.closest_player_to_ball = current_candidate

#                 # Dokunma sayacı güncelle (sahiplik onaylanınca)
#                 if current_candidate and min_dist < possession_thresh:
#                     if current_candidate == state.possession_candidate:
#                         state.possession_candidate_frames += 1
#                     else:
#                         state.possession_candidate = current_candidate
#                         state.possession_candidate_frames = 1
#                     if state.possession_candidate_frames >= 3 and current_candidate != state.confirmed_possessor:
#                         state.last_confirmed_possessor = state.confirmed_possessor
#                         state.confirmed_possessor = current_candidate
#                         state.touch_counts[current_candidate] = state.touch_counts.get(current_candidate, 0) + 1
#                 else:
#                     # Top kimsenin yanında değil
#                     state.possession_candidate = None
#                     state.possession_candidate_frames = 0

#                 # Şut teleport filtresi: top bir frame'den ötekine imkansız uzaklıkta atlarsa sahte şut
#                 # Maks gerçek top hızı ~30m/s, 640px≈saha → ~650px/s makul üst sınır
#                 # Ama top görünmeyip sonra başka yerde çıkarsa yüzlerce px atlayabilir
#                 # Çözüm: son GÜVENİLİR pozisyonla karşılaştır (max 200ms önce)
#                 if state.last_reliable_ball_pos and (now - state.last_reliable_ball_time) < 0.2:
#                     dist_moved = math.hypot(bcx - state.last_reliable_ball_pos[0],
#                                             bcy - state.last_reliable_ball_pos[1])
#                     dt = now - state.last_reliable_ball_time
#                     if dt > 0:
#                         state.ball_speed_px_per_sec = dist_moved / dt
#                         # Peak hız: sahiplik değişene kadar en yüksek değeri tut
#                         if state.ball_speed_px_per_sec > state.peak_ball_speed:
#                             state.peak_ball_speed = state.ball_speed_px_per_sec
#                         if state.ball_speed_px_per_sec > 650:
#                             state.is_shot_detected = True
#                             cv2.putText(annotated, "SUT!", (bx1, by1 - 25),
#                                         cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
#                         elif state.ball_speed_px_per_sec < 40 and min_dist < possession_thresh:
#                             state.is_freekick_setup = True
#                             cv2.putText(annotated, "FRIKIK!", (bx1, by1 - 45),
#                                         cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
#                 elif state.last_ball_pos:
#                     # 200ms'den eski pozisyon var — hız hesapla ama şut sayma (teleport riski)
#                     dist_moved = math.hypot(bcx - state.last_ball_pos[0], bcy - state.last_ball_pos[1])
#                     dt = now - state.last_ball_time
#                     if dt > 0:
#                         state.ball_speed_px_per_sec = dist_moved / dt

#                 # Güvenilir pozisyonu güncelle
#                 state.last_reliable_ball_pos = (bcx, bcy)
#                 state.last_reliable_ball_time = now

#                 # GOL tespiti: top kale bbox içindeyse + son golden 10 sn geçmişse
#                 for gx1, gy1, gx2, gy2 in goal_boxes:
#                     if gx1 <= bcx <= gx2 and gy1 <= bcy <= gy2:
#                         if (now - state.last_goal_time) >= 10.0:  # double-count önleme
#                             state.is_goal_detected = True
#                             state.goal_team = 0 if bcx < w / 2 else 1
#                             cv2.putText(annotated, "GOL!", (bx1, by1 - 65),
#                                         cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
#                         break

#                 state.last_ball_pos = (bcx, bcy)
#                 state.last_ball_time = now
#                 state.ball_x_norm = bcx / w if w > 0 else 0.5
#                 cv2.circle(annotated, (bcx, bcy), 12, (0, 165, 255), -1)
#                 ball_detections.append({
#                     "zone": ZONES.get((min(int(bcx / (w / 3)), 2), min(int(bcy / (h / 2)), 1)), "Merkez"),
#                     "speed": state.ball_speed_px_per_sec,
#                 })

#         # ── Ghost ball: top görünmüyorsa son bilinen pozisyonla sahipliği koru ──
#         # Top 0.5 sn'den kısa süre önce görüldüyse ve bu frame'de yok ise,
#         # sahiplik adayını son pozisyona en yakın oyuncuyla güncellemeye devam et.
#         ball_found_this_frame = len(ball_detections) > 0
#         if not ball_found_this_frame and state.last_ball_pos and (now - state.last_ball_time) < 0.5:
#             gbcx, gbcy = state.last_ball_pos
#             avg_player_w = max(40, w // max(len(detections), 1) // 2) if detections else 80
#             possession_thresh = avg_player_w * 1.5
#             min_dist, ghost_candidate = float("inf"), None
#             for d in detections:
#                 dist = math.hypot(gbcx - d["cx"], gbcy - d["cy"])
#                 if dist < min_dist:
#                     min_dist, ghost_candidate = dist, d["name"]
#             if ghost_candidate and min_dist < possession_thresh:
#                 state.closest_player_to_ball = ghost_candidate
#                 if ghost_candidate == state.possession_candidate:
#                     state.possession_candidate_frames += 1
#                 else:
#                     state.possession_candidate = ghost_candidate
#                     state.possession_candidate_frames = 1
#                 if state.possession_candidate_frames >= 3 and ghost_candidate != state.confirmed_possessor:
#                     state.last_confirmed_possessor = state.confirmed_possessor
#                     state.confirmed_possessor = ghost_candidate
#             # Hayalet topu ekrana çiz (soluk)
#             cv2.circle(annotated, (gbcx, gbcy), 12, (0, 80, 140), 1)

#         return annotated, detections, ball_detections

# # ─── Yorum Seçici ────────────────────────────────────────────────────────────

# def _pick(candidates: list[str], history: deque) -> str:
#     """Candidates arasından son 3 yorumda geçmeyeni seç. Hepsi geçtiyse rastgele seç."""
#     recent = set(list(history)[-3:])
#     fresh = [c for c in candidates if c not in recent]
#     return random.choice(fresh if fresh else candidates)

# # ─── Türkçe Ses Uyumu Yardımcıları ───────────────────────────────────────────
# # Spiker isimlerden -den/-dan ve -e/-a eklerini doğru üretir.

# _BACK_VOWELS    = set("aıou")
# _FRONT_VOWELS   = set("eiöü")
# _ALL_VOWELS     = _BACK_VOWELS | _FRONT_VOWELS
# _HARD_CONS      = set("çfhkpsşt")

# def _last_vowel(word: str) -> str:
#     for ch in reversed(word.lower()):
#         if ch in _ALL_VOWELS:
#             return ch
#     return "a"  # fallback

# def _turkish_abl(name: str) -> str:
#     """'isim'den / 'isim'dan / 'isim'ten / 'isim'tan — ayrılma hali."""
#     lv   = _last_vowel(name)
#     last = name[-1].lower() if name else ""
#     if last in _HARD_CONS:
#         suffix = "tan" if lv in _BACK_VOWELS else "ten"
#     else:
#         suffix = "dan" if lv in _BACK_VOWELS else "den"
#     return f"{name}'{suffix}"

# def _turkish_dat(name: str) -> str:
#     """'isim'e / 'isim'a / 'isim'ye / 'isim'ya — yönelme hali."""
#     lv   = _last_vowel(name)
#     last = name[-1].lower() if name else ""
#     if last in _ALL_VOWELS:          # sesli ile bitenler tampon-y alır
#         suffix = "ya" if lv in _BACK_VOWELS else "ye"
#     else:
#         suffix = "a" if lv in _BACK_VOWELS else "e"
#     return f"{name}'{suffix}"

# # ─── Gemini ───────────────────────────────────────────────────────────────────

# # Gemini sadece heyecanlı anlarda çağrılır (dribbling, frikik, açılış)
# GEMINI_SYSTEM = """Sen Türkiye'nin en iyi halı saha spikerisin — Ertem Şener'in coşkusu, Ercan Taner'in spontaneliği sende var.

# ENERJİ KURALI (çok önemli):
# - Açılış → MAX enerji, kendini tanıt, sahayı sahiplen, coşku patlatır
# - Frikik / sakin an → düşük enerji, gergin beklenti, kısa cümle
# - Dribling / atak → yüksek enerji, hızlı ritim, ismi vurgula
# - Şut / gol → PATLAMA enerjisi, büyük harf, ünlem üstüne ünlem

# FORMAT KURALLARI:
# - Cümleyi nokta (.) veya ünlemle (!) bitir, asla yarım bırakma
# - Açılış için 2-3 cümle, diğer eventler için 1 cümle
# - "kamera", "ekran", "YOLO", "yapay zeka", "piksel" kelimelerini asla kullanma
# - Önceki yorumu kelimesi kelimesine tekrarlama
# - Gerçek bir spiker gibi konuş — bağırsak, heyecanlan, hissettir!"""

# GEMINI_PROMPTS = {
#     "dribble": (
#         "ENERJİ: Yüksek.\n"
#         "{player} topla hızla ilerliyor, yaklaşık {speed_kmh:.0f} km/h.\n"
#         "İsmini 1-2 kez vurgula, 1 kısa coşkulu cümle söyle.\n"
#         "Örnek: '{player}, {player} gidiyor! Kimse durduramıyor!'"
#     ),
#     "attack": (
#         "ENERJİ: Yüksek-Gerilim.\n"
#         "{player} kale önüne doğru koşuyor.\n"
#         "Gerilimi hissettiren 1 kısa cümle üret.\n"
#         "Örnek: '{player} içeri giriyor! Büyük tehlike!'"
#     ),
#     "freekick": (
#         "ENERJİ: Düşük, gergin beklenti.\n"
#         "Frikik. {player} topun başında, herkes bekliyor.\n"
#         "Sessizliği hissettiren 1 kısa cümle üret.\n"
#         "Örnek: 'Frikik. {player} nişan alıyor...'"
#     ),
#     "opening": (
#         "ENERJİ: MAX — bu gece sahada ateş var!\n"
#         "{half}. devre başlıyor, sahada {person_count} oyuncu.\n"
#         "Kendin spiker olarak tanıt, maçı coşkuyla sahiplen.\n"
#         "2-3 cümle. Örnek ton: 'Bu ateşli gecede hoş geldiniz! Ben spikeriniz [isim], "
#         "halı sahada neler olacak hep birlikte göreceğiz! Maç başlıyor!'\n"
#         "Spiker ismini kendin uydur (Türk erkek spiker ismi). Coşkuyu patlatır."
#     ),
# }


# class GeminiAnalyzer:
#     def __init__(self):
#         if not GEMINI_API_KEY:
#             raise ValueError("GEMINI_API_KEY bulunamadi!")
#         self.client = genai.Client(api_key=GEMINI_API_KEY, http_options={'api_version': 'v1alpha'})
#         self.last_error: str = ""
#         print(f"✅ Gemini baglandi: {GEMINI_MODEL}")

#     async def analyze_event(
#         self,
#         event_type: str,
#         event_data: dict,
#         jpeg_bytes: bytes,
#         state: MatchState,
#     ) -> str | None:
#         prompt_template = GEMINI_PROMPTS.get(event_type)
#         if not prompt_template:
#             return None

#         format_vars = {
#             **event_data,
#             "speed": event_data.get("speed", 0),
#             "speed_kmh": event_data.get("speed_kmh", 0),
#             # opening için bağlam
#             "half": state.half,
#             "minute": state.half_elapsed_minutes,
#             "person_count": len(state.last_detections),
#         }
#         user_msg = prompt_template.format(**format_vars)

#         # Bağlam: devre, süre, dokunma sayıları
#         top5 = sorted(state.touch_counts.items(), key=lambda x: -x[1])[:5]
#         context_lines = [f"{state.half}. devre, {state.half_elapsed_minutes}. dakika."]
#         if top5:
#             context_lines.append("En çok topla buluşanlar: " + ", ".join(f"{n}({c})" for n, c in top5))
#         user_msg = "\n".join(context_lines) + "\n\n" + user_msg

#         # Tekrar önleme
#         recent = list(state.commentary_history)[-2:]
#         if recent:
#             user_msg += f"\nBunları tekrarlama: {' | '.join(recent)}"

#         try:
#             t0 = time.monotonic()
#             response = await asyncio.to_thread(
#                 self.client.models.generate_content,
#                 model=GEMINI_MODEL,
#                 contents=[
#                     types.Content(role="user", parts=[
#                         types.Part(inline_data=types.Blob(mime_type="image/jpeg", data=jpeg_bytes)),
#                         types.Part(text=user_msg),
#                     ])
#                 ],
#                 config=types.GenerateContentConfig(
#                     system_instruction=GEMINI_SYSTEM,
#                     temperature=0.85,
#                     max_output_tokens=120,
#                 ),
#             )
#             elapsed = (time.monotonic() - t0) * 1000
#             text = response.text.strip() if response.text else None
#             if text:
#                 if not any(text.endswith(c) for c in ".!?…"):
#                     text += "."
#                 print(f"   🤖 Gemini/{event_type} ({elapsed:.0f}ms): {text}")
#             return text
#         except Exception as e:
#             self.last_error = str(e)[:120]
#             print(f"   ⚠️  Gemini hata ({event_type}): {e}")
#             return None

# # ─── ElevenLabs TTS ───────────────────────────────────────────────────────────

# class ElevenLabsTTS:
#     def __init__(self):
#         if not ELEVEN_API_KEY: raise ValueError("ELEVEN_API_KEY bulunamadi!")
#         self.client = AsyncElevenLabs(api_key=ELEVEN_API_KEY)
#         self._process = None
#         self._speaking = False
#         print(f"✅ TTS hazir: ElevenLabs Turbo v2.5 (Ses ID: {ELEVEN_VOICE_ID})")

#     def is_speaking(self) -> bool: return self._speaking

#     async def prepare(self, text: str) -> str | None:
#         """TTS: ses dosyasını hazırla."""
#         for attempt in range(2):
#             tmp_path = None
#             try:
#                 t0 = time.monotonic()
#                 with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
#                     tmp_path = f.name
#                 # AsyncElevenLabs → convert() async generator döndürür
#                 with open(tmp_path, "wb") as f:
#                     async for chunk in self.client.text_to_speech.convert(
#                         voice_id=ELEVEN_VOICE_ID,
#                         output_format="mp3_44100_128",
#                         text=text,
#                         model_id="eleven_turbo_v2_5",
#                     ):
#                         if chunk:
#                             f.write(chunk)
#                 elapsed = (time.monotonic() - t0) * 1000
#                 print(f"   🎵 Ses hazir ({elapsed:.0f}ms): {text[:50]}")
#                 return tmp_path
#             except Exception as e:
#                 print(f"   ⚠️  TTS hata (deneme {attempt+1}/2): {e}")
#                 if tmp_path:
#                     try: os.remove(tmp_path)
#                     except OSError: pass
#                 if attempt == 0:
#                     await asyncio.sleep(1.5)
#         return None

#     async def play(self, audio_path: str):
#         if self._process and self._process.poll() is None:
#             self._process.terminate()
#             await asyncio.sleep(0.05)
#         self._speaking = True
#         self._process = subprocess.Popen(["afplay", audio_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

#     async def wait_until_done(self):
#         if self._process: await asyncio.to_thread(self._process.wait)
#         self._speaking = False

#     def stop(self):
#         if self._process and self._process.poll() is None: self._process.terminate()
#         self._speaking = False

# # ─── Flask Web Sunucusu ───────────────────────────────────────────────────────
# # ... (WebServer kodları aynı) ...

# HTML_PAGE = """
# <!DOCTYPE html>
# <html>
# <head>
#     <title>AI Spiker — YOLO Monitor</title>
#     <meta charset="utf-8">
#     <style>
#         * { margin: 0; padding: 0; box-sizing: border-box; }
#         body { background: #0a0a0a; color: #fff; font-family: monospace; }
#         .container { display: flex; flex-direction: column; align-items: center; padding: 20px; gap: 16px; }
#         h1 { color: #00ff88; font-size: 1.4em; letter-spacing: 2px; }
#         img { width: 100%; max-width: 900px; border: 2px solid #00ff88; border-radius: 8px; }
#         .status { color: #aaa; font-size: 0.85em; }
#     </style>
# </head>
# <body>
#     <div class="container">
#         <h1>🎙️ AI SPİKER — YOLO + Re-ID CANLI</h1>
#         <img src="/video" alt="Kamera">
#         <div class="status">Tarayıcıyı yenilemeye gerek yok — otomatik güncellenir</div>
#     </div>
# </body>
# </html>
# """

# class WebServer:
#     def __init__(self):
#         self.app = Flask(__name__)
#         self._frame: bytes | None = None
#         self._lock = threading.Lock()
#         self.state: "MatchState | None" = None
#         self._is_speaking: bool = False
#         self._person_count: int = 0
#         self._gemini_error: str = ""

#         @self.app.route("/")
#         def index():
#             return render_template_string(HTML_PAGE)

#         @self.app.route("/video")
#         def video():
#             return Response(self._generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

#         @self.app.route("/api/status")
#         def api_status():
#             s = self.state
#             return jsonify({
#                 "last_commentary": s.last_commentary if s else "",
#                 "total_commentaries": s.total_commentaries if s else 0,
#                 "elapsed_minutes": s.elapsed_minutes if s else 0,
#                 "is_speaking": self._is_speaking,
#                 "person_count": self._person_count,
#                 "score": s.score if s else [0, 0],
#                 "camera_ok": s.camera_ok if s else False,
#                 "is_commentary_active": s.is_commentary_active if s else False,
#                 "visible_ids": [d["id"] for d in s.last_detections] if s else [],
#                 "registration_mode": s.registration_mode if s else False,
#                 "registration_target_id": s.registration_target_id if s else None,
#                 "unnamed_visible": [
#                     d["id"] for d in (s.last_detections if s else [])
#                     if not d.get("is_named", False)
#                 ],
#                 "half": s.half if s else 1,
#                 "touch_counts": s.touch_counts if s else {},
#                 "is_suppressed": (time.monotonic() < s.suppressed_until) if s else False,
#                 "named_player_count": len(s.roster) if s else 0,
#                 "gemini_error": self._gemini_error,
#             })

#         @self.app.route("/api/half", methods=["POST"])
#         def api_half():
#             """Devre geçişi: half=2 ile 2. devreye geç, half=1 ile sıfırla."""
#             from flask import request
#             data = request.get_json(force=True)
#             half = int(data.get("half", 2))
#             if self.state:
#                 self.state.half = half
#                 self.state.half_start_time = time.monotonic()
#                 self.state.opening_done = False   # her devrede açılış yorumu
#                 self.state.pass_sequence_count = 0
#                 self.state.suppressed_until = 0.0
#             return jsonify({"ok": True, "half": half})
            
#         @self.app.route("/api/toggle_spiker", methods=["POST"])
#         def api_toggle_spiker():
#             from flask import request
#             data = request.get_json(force=True)
#             active = bool(data.get("active", False))
#             if self.state:
#                 self.state.is_commentary_active = active
#                 if active:
#                     self.state.start_time = time.monotonic()
#                     self.state.opening_done = False  # Fix 6: yeniden açılınca açılış yorumu tekrar çıkar
#             return jsonify({"ok": True, "active": active})

#         @self.app.route("/api/history")
#         def api_history():
#             s = self.state
#             return jsonify({"history": list(s.commentary_history) if s else []})

#         @self.app.route("/api/score", methods=["POST"])
#         def api_score():
#             from flask import request
#             data = request.get_json(force=True)
#             team, delta = int(data.get("team", 0)), int(data.get("delta", 1)) 
#             if self.state and team in (0, 1):
#                 self.state.score[team] = max(0, self.state.score[team] + delta)
#             return jsonify({"score": self.state.score if self.state else [0, 0]})

#         @self.app.route("/api/registration", methods=["POST"])
#         def api_registration():
#             """Kayıt modunu aç/kapat. active=true → mod açık, false → kapalı."""
#             from flask import request
#             data = request.get_json(force=True)
#             active = bool(data.get("active", False))
#             if self.state:
#                 self.state.registration_mode = active
#                 if not active:
#                     self.state.registration_target_id = None
#             return jsonify({"ok": True, "registration_mode": active})

#         @self.app.route("/api/roster", methods=["GET", "POST"])
#         def api_roster():
#             from flask import request
#             if request.method == "POST":
#                 data = request.get_json(force=True)
#                 track_id, name = int(data.get("id", -1)), str(data.get("name", "")).strip()
#                 if self.state and track_id >= 0:
#                     if name: self.state.roster[track_id] = name
#                     else: self.state.roster.pop(track_id, None)
#             return jsonify({"roster": {str(k): v for k, v in (self.state.roster if self.state else {}).items()}})

#         @self.app.route("/api/camera", methods=["POST"])
#         def api_camera():
#             from flask import request
#             source = request.get_json(force=True).get("source", "0")
#             config_path = os.path.expanduser("~/.ai_commentator_keys.json")
#             try:
#                 import json as _json
#                 cfg = {}
#                 if os.path.exists(config_path):
#                     with open(config_path) as f: cfg = _json.load(f)
#                 cfg["CAMERA_SOURCE"] = str(source)
#                 with open(config_path, "w") as f: _json.dump(cfg, f)
#             except Exception as e:
#                 return jsonify({"ok": False, "error": str(e)}), 500
#             return jsonify({"ok": True, "source": source})

#     def update_status(self, is_speaking: bool, person_count: int, gemini_error: str = ""):
#         self._is_speaking = is_speaking
#         self._person_count = person_count
#         if gemini_error:
#             self._gemini_error = gemini_error

#     def update_frame(self, frame: np.ndarray):
#         _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
#         with self._lock: self._frame = jpeg.tobytes()

#     def _generate(self):
#         while True:
#             with self._lock: frame = self._frame
#             if frame: yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
#             time.sleep(1 / 30)

#     def start(self):
#         threading.Thread(target=lambda: self.app.run(host="0.0.0.0", port=5001, debug=False, use_reloader=False), daemon=True).start()
#         print("✅ Web sunucu: http://localhost:5001")


# # ─── Ana Pipeline ─────────────────────────────────────────────────────────────

# class CommentatorPipeline:
#     def __init__(self):
#         print("⏳ Kamera aciliyor...")
#         if isinstance(CAMERA_SOURCE, str):
#             self.cap = cv2.VideoCapture(CAMERA_SOURCE)
#             self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
#         else:
#             self.cap = cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_AVFOUNDATION)

#         if not self.cap.isOpened(): raise RuntimeError("Kamera acılamadi.")
#         print(f"✅ Kamera: {int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

#         self.yolo, self.gemini, self.tts, self.web, self.state = YOLOTracker(), GeminiAnalyzer(), ElevenLabsTTS(), WebServer(), MatchState()
#         self.web.state = self.state

#         self._latest_frame, self._frame_lock = None, threading.Lock()
#         self.commentary_queue = asyncio.Queue(maxsize=3)
#         self.urgent_queue: asyncio.Queue = asyncio.Queue(maxsize=1)
#         self.running, self._gemini_busy, self._action_score = True, False, 0
#         self._last_dribble_time: float = 0.0
#         self._last_attack_time: float = 0.0
#         self._last_freekick_time: float = 0.0        # Fix: frikik cooldown
#         self._active_events: set[str] = set()        # Fix: paralel event kilit
#         self._last_spoke_for: str = ""               # Fix: aynı oyuncu spam
#         self._last_spoke_time: float = 0.0           # Fix: aynı oyuncu spam zamanı

#     def _warmup_camera(self):
#         if isinstance(CAMERA_SOURCE, str): return
#         print(f"⏳ Kamera isiniyor ({WARMUP_FRAMES} frame)...")
#         for i in range(WARMUP_FRAMES):
#             ret, frame = self.cap.read()
#             if ret and frame.mean() > 1.0:
#                 for _ in range(WARMUP_FRAMES - i - 1): self.cap.read()
#                 return
#             time.sleep(0.1)
#         print("✅ Kamera isindi")

#     def _get_latest_frame(self):
#         with self._frame_lock: return self._latest_frame.copy() if self._latest_frame is not None else None

#     def _set_latest_frame(self, frame):
#         with self._frame_lock: self._latest_frame = frame

#     def _frame_to_jpeg(self, frame):
#         img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize(GEMINI_RES, Image.LANCZOS)
#         buf = io.BytesIO()
#         img.save(buf, format="JPEG", quality=JPEG_QUALITY)
#         return buf.getvalue()

#     async def camera_loop(self):
#         while self.running:
#             ret, frame = self.cap.read()
#             if ret and frame.mean() > 1.0:
#                 self._set_latest_frame(frame)
#                 self.state.camera_ok = True
#             else:
#                 if self.state.camera_ok: print("   ⚠️  Kamera kesildi, yeniden baglaniliyor...")
#                 self.state.camera_ok = False
#                 await asyncio.sleep(1.0)
#                 self.cap.release()
#                 self.cap = cv2.VideoCapture(CAMERA_SOURCE) if isinstance(CAMERA_SOURCE, str) else cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_AVFOUNDATION)
#             await asyncio.sleep(1 / 30)

#     @staticmethod
#     def _px_to_kmh(px_per_sec: float) -> float:
#         """Yaklaşık dönüşüm: halısaha ~40m genişlik, YOLO frame 640px → 1px ≈ 6.25cm."""
#         return px_per_sec * 0.0625 * 3.6  # px/s → m/s → km/h

#     def _named_player_count(self) -> int:
#         return len(self.state.roster)

#     def _detect_event(self) -> tuple[str | None, dict]:
#         """Mevcut state'ten tetiklenecek olayı belirle."""
#         now = time.monotonic()

#         # Gol — en yüksek öncelik, her şeyi geçer
#         if self.state.is_goal_detected:
#             return "goal", {
#                 "player": self.state.confirmed_possessor or "",
#                 "team": self.state.goal_team,
#             }

#         # Şut — suppression'ı bypass eder
#         if self.state.is_shot_detected:
#             return "shot", {"player": self.state.confirmed_possessor or ""}

#         # Frikik — 10 sn cooldown (her frame'de tekrarlamaması için)
#         if self.state.is_freekick_setup and (now - self._last_freekick_time) >= 10.0:
#             self._last_freekick_time = now
#             return "freekick", {"player": self.state.confirmed_possessor or ""}

#         # Sessizlik döneminde diğer olaylar engellenir
#         if now < self.state.suppressed_until:
#             return None, {}

#         # En az 1 kayıtlı oyuncu yoksa yorum yapma
#         if self._named_player_count() < 1:
#             return None, {}

#         # Sahiplik değişti (3-frame onaylı, senkron güncelleme)
#         if (self.state.confirmed_possessor
#                 and self.state.last_confirmed_possessor
#                 and self.state.confirmed_possessor != self.state.last_confirmed_possessor):
#             frm = self.state.last_confirmed_possessor
#             to  = self.state.confirmed_possessor
#             # Peak hız: pas sırasındaki en yüksek top hızını kullan (daha doğru)
#             peak_spd = self.state.peak_ball_speed
#             self.state.last_confirmed_possessor = self.state.confirmed_possessor
#             self.state.peak_ball_speed = 0.0  # sıfırla — yeni sahiplik serisi başlıyor
#             self.state.last_pass_time = now
#             # Aynı oyuncu için 2 sn içinde ikinci yorum yapma
#             if to == self._last_spoke_for and (now - self._last_spoke_time) < 2.0:
#                 return None, {}
#             return "possession_change", {
#                 "from": frm, "to": to,
#                 "speed": peak_spd,
#                 "speed_kmh": self._px_to_kmh(peak_spd),
#             }

#         # Hızlı dribling — eşik 200 px/s (~45 km/h), 3 sn cooldown
#         if (self.state.confirmed_possessor
#                 and self.state.ball_speed_px_per_sec > 200
#                 and now - self._last_dribble_time >= 3.0):
#             self._last_dribble_time = now
#             return "dribble", {
#                 "player": self.state.confirmed_possessor,
#                 "speed": self.state.ball_speed_px_per_sec,
#                 "speed_kmh": self._px_to_kmh(self.state.ball_speed_px_per_sec),
#             }

#         # Atak: top kale bölgesinde (%25 eşiği), 5 sn cooldown
#         if (self.state.confirmed_possessor
#                 and 40 < self.state.ball_speed_px_per_sec < 350
#                 and (self.state.ball_x_norm < 0.25 or self.state.ball_x_norm > 0.75)
#                 and now - self._last_attack_time >= 5.0):
#             self._last_attack_time = now
#             return "attack", {"player": self.state.confirmed_possessor}

#         return None, {}

#     async def _handle_event(self, event: str, data: dict, frame):
#         """Olaya göre yorum metni üret ve kuyruğa ekle."""
#         # Paralel event kilit: sadece Gemini çağrısı yapan eventler için
#         # possession_change için KULLANMA — TTS süresi boyunca gerçek yeni pasları bloklar
#         gemini_events = {"dribble", "freekick", "attack", "opening"}
#         if event in gemini_events and event in self._active_events:
#             return
#         if event in gemini_events:
#             self._active_events.add(event)
#         text: str | None = None

#         if event == "goal":
#             player = data.get("player", "")
#             team   = data.get("team", -1)
#             now    = time.monotonic()
#             self.state.pass_sequence_count = 0
#             self.state.last_goal_time = now
#             self.state.is_goal_detected = False
#             self.state.suppressed_until = now + 6.0
#             if team in (0, 1):
#                 self.state.score[team] += 1
#                 skor = f"{self.state.score[0]}-{self.state.score[1]}"
#             else:
#                 skor = ""
#             if player:
#                 gol_text = f"GOOOL! {player} attı! {skor}"
#             elif skor:
#                 gol_text = f"GOOOL! GOOOL! Skor: {skor}"
#             else:
#                 gol_text = "GOOOL! GOOOL! GOOOL!"
#             self._active_events.discard(event)
#             await self._enqueue_urgent(gol_text)
#             return

#         if event == "possession_change":
#             frm   = data.get("from", "")
#             to    = data["to"]
#             speed = data["speed"]   # peak hız (pas sırasındaki max)
#             now_t = time.monotonic()

#             # Zaman bazlı sıfırlama: son pastan 5+ sn geçtiyse seri sıfırla
#             # Böylece uzun ara sonrası ilk pas tekrar "Osman." ile başlar
#             if (now_t - self.state.last_pass_time) > 5.0 and self.state.pass_sequence_count > 0:
#                 self.state.pass_sequence_count = 0

#             if self.state.pass_sequence_count >= 3:
#                 self.state.pass_sequence_count = 0
#             self.state.pass_sequence_count += 1
#             count = self.state.pass_sequence_count

#             # İsim durumuna göre format seç
#             frm_named = not frm.startswith("Oyuncu_")
#             to_named  = not to.startswith("Oyuncu_")

#             # Her iki oyuncu da isimsizse sadece skor veya sessiz
#             if not frm_named and not to_named:
#                 return

#             if speed < 250:  # sakin pas — peak hız ~56 km/h altı
#                 if count == 1:
#                     if to_named:
#                         candidates = [
#                             f"{to}.",
#                             f"Top {_turkish_dat(to)}.",
#                             f"{to} aldı.",
#                             f"{to}'da top.",
#                         ]
#                     else:
#                         candidates = ["Top değişti.", "Rakip aldı."]
#                     text = _pick(candidates, self.state.commentary_history)

#                 elif count == 2:
#                     if frm_named and to_named:
#                         candidates = [
#                             f"{_turkish_abl(frm)} {_turkish_dat(to)}.",
#                             f"{frm} verdi, {to} aldı.",
#                             f"{to}. {_turkish_abl(frm)} pas.",
#                         ]
#                     elif to_named:
#                         candidates = [f"Top {_turkish_dat(to)}.", f"{to} devraldı."]
#                     else:
#                         candidates = [f"{_turkish_abl(frm)} verdi.", f"{frm} geçti."]
#                     text = _pick(candidates, self.state.commentary_history)

#                 elif count == 3:
#                     candidates = [
#                         "Paslaşmalar devam ediyor.",
#                         "Tempo yavaş, pozisyon aranıyor.",
#                         "Top dolaşıyor.",
#                         "Rahat bir tempo.",
#                     ]
#                     text = _pick(candidates, self.state.commentary_history)
#                     self.state.suppressed_until = now_t + 8.0

#             else:  # hızlı pas — peak hız >56 km/h
#                 self.state.pass_sequence_count = 0
#                 if frm_named and to_named:
#                     candidates = [
#                         f"{_turkish_abl(frm)} {_turkish_dat(to)}, hızlı!",
#                         f"Hızlı! {frm} gönderdi, {to}!",
#                         f"{to}! {_turkish_abl(frm)} süratli geçiş.",
#                     ]
#                 elif to_named:
#                     candidates = [f"Hızlı pas, {to}!", f"{to} yakaladı!"]
#                 else:
#                     candidates = [f"Hızlı geçiş, {_turkish_abl(frm)}!", "Hızlı geçiş!"]
#                 text = _pick(candidates, self.state.commentary_history)

#         elif event == "shot":
#             self.state.pass_sequence_count = 0
#             player = data.get("player", "")
#             text = f"ŞUUUUUT! {player} vurdu!" if player else "ŞUUUUUT!"
#             self.state.suppressed_until = time.monotonic() + 3.0
#             self._active_events.discard(event)
#             await self._enqueue_urgent(text)
#             return

#         elif event in ("dribble", "freekick", "attack", "opening"):
#             if not self._gemini_busy:
#                 self._gemini_busy = True
#                 try:
#                     jpeg = self._frame_to_jpeg(frame)
#                     text = await self.gemini.analyze_event(event, data, jpeg, self.state)
#                 finally:
#                     self._gemini_busy = False
#             # Gemini başarısız olduysa → opening için sabit fallback, diğerleri sessiz geçer
#             if not text and event == "opening":
#                 n = len(self.state.last_detections)
#                 h = self.state.half
#                 text = random.choice([
#                     f"Bu ateşli gecede hoş geldiniz! Ben spikeriniz Kerem Aydın, {h}. devre başlıyor! Sahada {n} savaşçı var, maç açılıyor!",
#                     f"Hoş geldiniz, hoş geldiniz! Halı sahada {n} oyuncu karşı karşıya, {h}. devre fitili ateşleniyor! Ben spikeriniz Murat Çelik, heyecan dorukta!",
#                     f"Merhaba ve hoş geldiniz! {h}. devre kapılarını açıyor, sahada {n} oyuncu, gerilim tavan! Spikeriniz Tarık Yıldız olarak sizlerleyim, maç başlasın!",
#                 ])

#         if text:
#             # Aynı oyuncu spam kaydı
#             player = data.get("to") or data.get("player") or ""
#             if player:
#                 self._last_spoke_for = player
#                 self._last_spoke_time = time.monotonic()
#             await self._enqueue(text)

#         # Sadece Gemini eventleri için kilidi kaldır
#         self._active_events.discard(event)

#     async def _enqueue_urgent(self, text: str):
#         """Acil yorum (şut/frikik): mevcut sesi kes, kuyruğu boşalt, hemen kuyruğa ekle."""
#         audio_path = await self.tts.prepare(text)
#         if not audio_path:
#             return
#         self.state.last_commentary = text
#         # Eski acil item varsa at
#         if self.urgent_queue.full():
#             try:
#                 _, old = self.urgent_queue.get_nowait()
#                 try: os.remove(old)
#                 except OSError: pass
#             except asyncio.QueueEmpty:
#                 pass
#         self.urgent_queue.put_nowait((text, audio_path))

#     async def _enqueue(self, text: str):
#         """Metni TTS kuyruğuna ekle (kısa yorumlar birikir, uzunlar sadece kuyruk boşsa)."""
#         if not text or len(text.strip()) < 2:
#             return
#         # Son 3 history'de varsa tekrar etme
#         recent = list(self.state.commentary_history)[-3:]
#         if text in recent:
#             return
#         # Queue doluysa uzun yorumlar için TTS'e gitmeden dön → file leak yok
#         is_short = len(text) <= SHORT_COMMENT_CHARS
#         if is_short and self.commentary_queue.full():
#             return
#         if not is_short and not self.commentary_queue.empty():
#             return

#         audio_path = await self.tts.prepare(text)
#         if not audio_path:
#             return

#         self.state.last_commentary = text
#         try:
#             self.commentary_queue.put_nowait((text, audio_path))
#         except asyncio.QueueFull:
#             # Araya başka şey girdi, dosyayı temizle
#             try: os.remove(audio_path)
#             except OSError: pass

#     async def yolo_loop(self):
#         while self.running:
#             t0 = time.monotonic()
#             frame = self._get_latest_frame()
#             if frame is None:
#                 await asyncio.sleep(YOLO_INTERVAL)
#                 continue

#             annotated, detections, ball_detections = await asyncio.to_thread(
#                 self.yolo.process, cv2.resize(frame, YOLO_RES), self.state
#             )
#             self.web.update_frame(annotated)
#             self.state.last_detections = detections
#             self.web.update_status(self.tts.is_speaking(), len(detections), self.gemini.last_error)

#             if not self.state.is_commentary_active:
#                 await asyncio.sleep(max(0.01, YOLO_INTERVAL - (time.monotonic() - t0)))
#                 continue

#             # Fix 6: opened MatchState'te → spiker açılıp kapanınca sıfırlanabilir
#             if not self.state.opening_done and len(detections) > 0:
#                 self.state.opening_done = True
#                 asyncio.create_task(self._handle_event("opening", {}, frame))

#             # Olay tespiti ve işleme
#             event, data = self._detect_event()
#             if event:
#                 asyncio.create_task(self._handle_event(event, data, frame))

#             await asyncio.sleep(max(0.01, YOLO_INTERVAL - (time.monotonic() - t0)))

#     async def playback_loop(self):
#         while self.running:
#             try:
#                 # 1. Acil kuyruk önce kontrol edilir (şut, gol)
#                 try:
#                     commentary, audio_path = self.urgent_queue.get_nowait()
#                     self.tts.stop()
#                     while not self.commentary_queue.empty():
#                         try:
#                             _, old = self.commentary_queue.get_nowait()
#                             try: os.remove(old)
#                             except OSError: pass
#                         except asyncio.QueueEmpty:
#                             break
#                     print(f"   🚨 ACİL Spiker: {commentary}")
#                 except asyncio.QueueEmpty:
#                     # 2. Normal kuyruktan al
#                     try:
#                         commentary, audio_path = await asyncio.wait_for(
#                             self.commentary_queue.get(), timeout=0.5
#                         )
#                         print(f"   🔊 Spiker: {commentary}")
#                     except asyncio.TimeoutError:
#                         continue

#                 if not audio_path or not os.path.exists(audio_path):
#                     print(f"   ⚠️  Ses dosyası yok, atlanıyor: {audio_path}")
#                     continue

#                 self.state.commentary_history.append(commentary)
#                 self.state.total_commentaries += 1
#                 await self.tts.play(audio_path)
#                 await self.tts.wait_until_done()
#                 try: os.remove(audio_path)
#                 except OSError: pass
#                 print(f"   ✅ Yorum #{self.state.total_commentaries} tamamlandi\n")

#             except Exception as e:
#                 print(f"   ⚠️  Playback hata (devam ediyor): {e}")
#                 await asyncio.sleep(0.5)

#     def run(self):
#         print("\n" + "═" * 55 + "\n  🎙️  AI SPİKER v15-PRO (AKILLI SENARYO) BAŞLATILDI\n  Tarayicida ac: http://localhost:5001\n" + "═" * 55 + "\n")
#         self._warmup_camera()
#         self.web.start()
#         loop = asyncio.new_event_loop()
#         def run_async():
#             asyncio.set_event_loop(loop)
#             loop.run_until_complete(asyncio.gather(self.camera_loop(), self.yolo_loop(), self.playback_loop()))
#         async_thread = threading.Thread(target=run_async, daemon=True)
#         async_thread.start()
#         try: async_thread.join()
#         except KeyboardInterrupt: pass
#         finally:
#             self.running = False
#             self.tts.stop()
#             self.cap.release()
#             print("\n✅ Kapatildi.")

# if __name__ == "__main__":
#     pipeline = CommentatorPipeline()
#     pipeline.run()
import asyncio
import io
import os
import random
import subprocess
import sys
import time
import threading
import tempfile
import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image
from flask import Flask, Response, render_template_string, jsonify
from google import genai
from google.genai import types
from ultralytics import YOLO
from boxmot import StrongSort
from elevenlabs.client import AsyncElevenLabs

# ─── Ayarlar ──────────────────────────────────────────────────────────────────

GEMINI_API_KEY    = os.environ.get("GEMINI_API_KEY", "")
ELEVEN_API_KEY    = os.environ.get("ELEVEN_API_KEY", "")
ELEVEN_VOICE_ID   = "i6JLbuJMJyVeaKxRSePE" 

# Live API Ayarları
LIVE_MODEL        = "gemini-2.5-flash" # TEXT modality destekleyen Live modeli (veya kendi modelinizi yazın)
STREAM_RES        = (640, 360)    
STREAM_FPS        = 5

JPEG_QUALITY      = 75
GEMINI_RES        = (640, 360)    
YOLO_RES          = (640, 360)
YOLO_INTERVAL     = 0.1
GEMINI_INTERVAL_CALM   = 3.5     
GEMINI_INTERVAL_ACTION = 1.5     
WARMUP_FRAMES     = 30
SHORT_COMMENT_CHARS = 60         

# ─── Kamera Kaynağı ───────────────────────────────────────────────────────────
_cam_env = os.environ.get("CAMERA_SOURCE", "0")
CAMERA_SOURCE: int | str = int(_cam_env) if _cam_env.isdigit() else _cam_env

ZONES = {
    (0, 0): "Sol Alt",  (1, 0): "Orta Alt",  (2, 0): "Sag Alt",
    (0, 1): "Sol Ust",  (1, 1): "Orta Ust",  (2, 1): "Sag Ust",
}

# ─── State (Mevcut Sisteminiz - Değiştirilmedi) ───────────────────────────────

@dataclass
class MatchState:
    start_time: float = field(default_factory=time.monotonic)
    commentary_history: deque = field(default_factory=lambda: deque(maxlen=5))
    total_commentaries: int = 0
    last_commentary: str = ""
    last_detections: list = field(default_factory=list)
    score: list = field(default_factory=lambda: [0, 0])
    roster: dict = field(default_factory=dict)
    camera_ok: bool = True
    is_commentary_active: bool = False
    
    registration_mode: bool = False
    registration_target_id: int | None = None   
    
    last_ball_pos: tuple[int, int] | None = None
    last_ball_time: float = 0.0
    ball_speed_px_per_sec: float = 0.0
    peak_ball_speed: float = 0.0      
    ball_x_norm: float = 0.5          

    last_pass_time: float = 0.0       

    is_shot_detected: bool = False
    is_freekick_setup: bool = False
    is_goal_detected: bool = False
    goal_team: int = -1              
    last_goal_time: float = 0.0     

    last_reliable_ball_pos: tuple[int, int] | None = None
    last_reliable_ball_time: float = 0.0

    closest_player_to_ball: str | None = None
    possession_candidate: str | None = None
    possession_candidate_frames: int = 0
    confirmed_possessor: str | None = None
    last_confirmed_possessor: str | None = None

    touch_counts: dict = field(default_factory=dict)

    pass_sequence_count: int = 0
    suppressed_until: float = 0.0
    opening_done: bool = False

    half: int = 1                    
    half_start_time: float = field(default_factory=time.monotonic)

    @property
    def elapsed_minutes(self) -> int:
        if not self.is_commentary_active:
            return 0
        return int((time.monotonic() - self.half_start_time) / 60)

    @property
    def half_elapsed_minutes(self) -> int:
        return int((time.monotonic() - self.half_start_time) / 60)

# ─── YOLO + BoxMOT (StrongSORT - Mevcut Sisteminiz - Değiştirilmedi) ──────────

class YOLOTracker:
    def __init__(self):
        print("⏳ YOLO11s + StrongSORT yükleniyor...")
        self.model = YOLO("yolo11s.pt")
        from pathlib import Path

        _ball_model_path = Path(os.path.expanduser("~/.ai_commentator_backend/ball_goal.pt"))
        if _ball_model_path.exists():
            self.ball_goal_model = YOLO(str(_ball_model_path))
            print(f"✅ Özel top+kale modeli yüklendi: {_ball_model_path}")
        else:
            self.ball_goal_model = None
            print("ℹ️  ball_goal.pt bulunamadı — COCO modeli (class 32/37) kullanılacak")

        self.tracker = StrongSort(
            reid_weights=Path('osnet_x1_0_msmt17.pt'),
            device='mps',
            half=True,
            max_age=6000,           
            nn_budget=300,          
            max_cosine_distance=0.4, 
        )
        print("✅ StrongSORT + osnet_x1_0 hazır (max_age=6000)")
        
        import numpy as _np
        _dummy = _np.zeros((360, 640, 3), dtype=_np.uint8)
        self.model.predict(_dummy, classes=[0], conf=0.45, verbose=False, device="mps")
        if self.ball_goal_model:
            self.ball_goal_model.predict(_dummy, classes=[0, 1], conf=0.15, verbose=False, device="mps")
        else:
            self.model.predict(_dummy, classes=[32, 37], conf=0.15, verbose=False, device="mps")

    def process(self, frame: np.ndarray, state: MatchState) -> tuple[np.ndarray, list[dict], list[dict]]:
        person_results = self.model.predict(frame, classes=[0], conf=0.45, verbose=False, device="mps")

        if self.ball_goal_model:
            ball_goal_results = self.ball_goal_model.predict(frame, classes=[0, 1], conf=0.15, verbose=False, device="mps")
            _BALL_CLS = 0   
            _GOAL_CLS = 1   
        else:
            ball_goal_results = self.model.predict(frame, classes=[32, 37], conf=0.15, verbose=False, device="mps")
            _BALL_CLS = 32  
            _GOAL_CLS = 37  

        dets = []
        for box in person_results[0].boxes:
            b = box.xyxy[0].tolist()
            conf = float(box.conf)
            dets.append([b[0], b[1], b[2], b[3], conf, 0])

        person_dets = np.array(dets) if dets else np.empty((0, 6))
        tracks = self.tracker.update(person_dets, frame)

        detections = []
        h, w = frame.shape[:2]
        annotated = frame.copy()

        if state.registration_mode:
            visible_ids = [int(t[4]) for t in tracks]
            unnamed_visible = [tid for tid in visible_ids if tid not in state.roster]
            if unnamed_visible:
                if state.registration_target_id not in unnamed_visible:
                    state.registration_target_id = unnamed_visible[0]
            else:
                state.registration_target_id = None

        for t in tracks:
            x1, y1, x2, y2, track_id, conf, cls, ind = t
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            track_id = int(track_id)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            zone_x, zone_y = min(int(cx / (w / 3)), 2), min(int(cy / (h / 2)), 1)
            zone = ZONES.get((zone_x, zone_y), "Merkez")
            player_name = state.roster.get(track_id, f"Oyuncu_{track_id}")
            is_named = track_id in state.roster
            is_target = track_id == state.registration_target_id

            detections.append({"id": track_id, "name": player_name, "zone": zone,
                                "cx": cx, "cy": cy, "is_named": is_named})

            if state.registration_mode and is_target:
                color = (0, 220, 255)   
                thickness = 3
                cv2.putText(annotated, "► İSİM GİR ◄", (x1, y1 - 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            elif is_named:
                color = (0, 255, 100)   
                thickness = 2
            else:
                color = (160, 160, 160) 
                thickness = 1

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(annotated, f"{player_name}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        ball_detections = []
        state.is_shot_detected = False
        state.is_freekick_setup = False
        state.is_goal_detected = False
        state.closest_player_to_ball = None
        now = time.monotonic()

        goal_boxes: list[tuple[int, int, int, int]] = []

        for box in ball_goal_results[0].boxes:
            cls = int(box.cls)
            bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())

            if cls == _GOAL_CLS:  
                goal_boxes.append((bx1, by1, bx2, by2))
                cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (255, 0, 255), 3)
                cv2.putText(annotated, "KALE", (bx1, by1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)
                continue

            if cls == _BALL_CLS:  
                bcx, bcy = (bx1 + bx2) // 2, (by1 + by2) // 2

                avg_player_w = 80  
                if detections:
                    avg_player_w = max(40, w // max(len(detections), 1) // 2)
                possession_thresh = avg_player_w * 1.5

                min_dist, current_candidate = float("inf"), None
                for d in detections:
                    dist = math.hypot(bcx - d["cx"], bcy - d["cy"])
                    if dist < min_dist:
                        min_dist, current_candidate = dist, d["name"]
                state.closest_player_to_ball = current_candidate

                if current_candidate and min_dist < possession_thresh:
                    if current_candidate == state.possession_candidate:
                        state.possession_candidate_frames += 1
                    else:
                        state.possession_candidate = current_candidate
                        state.possession_candidate_frames = 1
                    if state.possession_candidate_frames >= 3 and current_candidate != state.confirmed_possessor:
                        state.last_confirmed_possessor = state.confirmed_possessor
                        state.confirmed_possessor = current_candidate
                        state.touch_counts[current_candidate] = state.touch_counts.get(current_candidate, 0) + 1
                else:
                    state.possession_candidate = None
                    state.possession_candidate_frames = 0

                if state.last_reliable_ball_pos and (now - state.last_reliable_ball_time) < 0.2:
                    dist_moved = math.hypot(bcx - state.last_reliable_ball_pos[0],
                                            bcy - state.last_reliable_ball_pos[1])
                    dt = now - state.last_reliable_ball_time
                    if dt > 0:
                        state.ball_speed_px_per_sec = dist_moved / dt
                        if state.ball_speed_px_per_sec > state.peak_ball_speed:
                            state.peak_ball_speed = state.ball_speed_px_per_sec
                        if state.ball_speed_px_per_sec > 650:
                            state.is_shot_detected = True
                            cv2.putText(annotated, "SUT!", (bx1, by1 - 25),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
                        elif state.ball_speed_px_per_sec < 40 and min_dist < possession_thresh:
                            state.is_freekick_setup = True
                            cv2.putText(annotated, "FRIKIK!", (bx1, by1 - 45),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                elif state.last_ball_pos:
                    dist_moved = math.hypot(bcx - state.last_ball_pos[0], bcy - state.last_ball_pos[1])
                    dt = now - state.last_ball_time
                    if dt > 0:
                        state.ball_speed_px_per_sec = dist_moved / dt

                state.last_reliable_ball_pos = (bcx, bcy)
                state.last_reliable_ball_time = now

                for gx1, gy1, gx2, gy2 in goal_boxes:
                    if gx1 <= bcx <= gx2 and gy1 <= bcy <= gy2:
                        if (now - state.last_goal_time) >= 10.0:  
                            state.is_goal_detected = True
                            state.goal_team = 0 if bcx < w / 2 else 1
                            cv2.putText(annotated, "GOL!", (bx1, by1 - 65),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
                        break

                state.last_ball_pos = (bcx, bcy)
                state.last_ball_time = now
                state.ball_x_norm = bcx / w if w > 0 else 0.5
                cv2.circle(annotated, (bcx, bcy), 12, (0, 165, 255), -1)
                ball_detections.append({
                    "zone": ZONES.get((min(int(bcx / (w / 3)), 2), min(int(bcy / (h / 2)), 1)), "Merkez"),
                    "speed": state.ball_speed_px_per_sec,
                })

        ball_found_this_frame = len(ball_detections) > 0
        if not ball_found_this_frame and state.last_ball_pos and (now - state.last_ball_time) < 0.5:
            gbcx, gbcy = state.last_ball_pos
            avg_player_w = max(40, w // max(len(detections), 1) // 2) if detections else 80
            possession_thresh = avg_player_w * 1.5
            min_dist, ghost_candidate = float("inf"), None
            for d in detections:
                dist = math.hypot(gbcx - d["cx"], gbcy - d["cy"])
                if dist < min_dist:
                    min_dist, ghost_candidate = dist, d["name"]
            if ghost_candidate and min_dist < possession_thresh:
                state.closest_player_to_ball = ghost_candidate
                if ghost_candidate == state.possession_candidate:
                    state.possession_candidate_frames += 1
                else:
                    state.possession_candidate = ghost_candidate
                    state.possession_candidate_frames = 1
                if state.possession_candidate_frames >= 3 and ghost_candidate != state.confirmed_possessor:
                    state.last_confirmed_possessor = state.confirmed_possessor
                    state.confirmed_possessor = ghost_candidate
            cv2.circle(annotated, (gbcx, gbcy), 12, (0, 80, 140), 1)

        return annotated, detections, ball_detections

# ─── Yorum Seçici & Türkçe Kuralları ──────────────────────────────────────────

def _pick(candidates: list[str], history: deque) -> str:
    recent = set(list(history)[-3:])
    fresh = [c for c in candidates if c not in recent]
    return random.choice(fresh if fresh else candidates)

_BACK_VOWELS    = set("aıou")
_FRONT_VOWELS   = set("eiöü")
_ALL_VOWELS     = _BACK_VOWELS | _FRONT_VOWELS
_HARD_CONS      = set("çfhkpsşt")

def _last_vowel(word: str) -> str:
    for ch in reversed(word.lower()):
        if ch in _ALL_VOWELS: return ch
    return "a" 

def _turkish_abl(name: str) -> str:
    lv   = _last_vowel(name)
    last = name[-1].lower() if name else ""
    if last in _HARD_CONS:
        suffix = "tan" if lv in _BACK_VOWELS else "ten"
    else:
        suffix = "dan" if lv in _BACK_VOWELS else "den"
    return f"{name}'{suffix}"

def _turkish_dat(name: str) -> str:
    lv   = _last_vowel(name)
    last = name[-1].lower() if name else ""
    if last in _ALL_VOWELS:
        suffix = "ya" if lv in _BACK_VOWELS else "ye"
    else:
        suffix = "a" if lv in _BACK_VOWELS else "e"
    return f"{name}'{suffix}"

# ─── Gemini Live API Session (YENİ ENTEGRASYON) ───────────────────────────────

GEMINI_SYSTEM = """Sen Türkiye'nin en iyi halı saha spikerisin — Ertem Şener'in coşkusu, Ercan Taner'in spontaneliği sende var.

ENERJİ KURALI (çok önemli):
- Açılış → MAX enerji, kendini tanıt, sahayı sahiplen, coşku patlatır
- Frikik / sakin an → düşük enerji, gergin beklenti, kısa cümle
- Dribling / atak → yüksek enerji, hızlı ritim, ismi vurgula
- Şut / gol → PATLAMA enerjisi, büyük harf, ünlem üstüne ünlem

FORMAT KURALLARI:
- Cümleyi nokta (.) veya ünlemle (!) bitir, asla yarım bırakma.
- "kamera", "ekran", "YOLO", "yapay zeka", "piksel" kelimelerini asla kullanma.
- Önceki yorumu kelimesi kelimesine tekrarlama.
- Gerçek bir spiker gibi konuş — bağırsak, heyecanlan, hissettir!
- Eğer gelen mesajda önemli bir aksiyon yoksa ve sessiz kalman gerekiyorsa SADECE "SESSIZ" yaz."""

GEMINI_PROMPTS = {
    "dribble": (
        "ENERJİ: Yüksek.\n"
        "{player} topla hızla ilerliyor, yaklaşık {speed_kmh:.0f} km/h.\n"
        "İsmini 1-2 kez vurgula, 1 kısa coşkulu cümle söyle.\n"
        "Örnek: '{player}, {player} gidiyor! Kimse durduramıyor!'"
    ),
    "attack": (
        "ENERJİ: Yüksek-Gerilim.\n"
        "{player} kale önüne doğru koşuyor.\n"
        "Gerilimi hissettiren 1 kısa cümle üret.\n"
        "Örnek: '{player} içeri giriyor! Büyük tehlike!'"
    ),
    "freekick": (
        "ENERJİ: Düşük, gergin beklenti.\n"
        "Frikik. {player} topun başında, herkes bekliyor.\n"
        "Sessizliği hissettiren 1 kısa cümle üret.\n"
        "Örnek: 'Frikik. {player} nişan alıyor...'"
    ),
    "opening": (
        "ENERJİ: MAX — bu gece sahada ateş var!\n"
        "{half}. devre başlıyor, sahada {person_count} oyuncu.\n"
        "Kendin spiker olarak tanıt, maçı coşkuyla sahiplen.\n"
        "2-3 cümle. Örnek ton: 'Bu ateşli gecede hoş geldiniz! Ben spikeriniz [isim], "
        "halı sahada neler olacak hep birlikte göreceğiz! Maç başlıyor!'\n"
        "Spiker ismini kendin uydur (Türk erkek spiker ismi). Coşkuyu patlatır."
    ),
}

class GeminiLiveSession:
    def __init__(self):
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY bulunamadi!")
        self.client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options={"api_version": "v1alpha"},
        )
        self._session = None
        self._ctx = None
        self._connected = False
        self._reconnect_delay = 1.0
        self.text_queue: asyncio.Queue[str] = asyncio.Queue()

    async def connect(self):
        config = types.LiveConnectConfig(
            response_modalities=["TEXT"],   
            system_instruction=types.Content(
                parts=[types.Part(text=GEMINI_SYSTEM)]
            ),
        )
        try:
            self._ctx = self.client.aio.live.connect(model=LIVE_MODEL, config=config)
            self._session = await self._ctx.__aenter__()
            self._connected = True
            self._reconnect_delay = 1.0
            print(f"✅ Gemini Live bağlandı: {LIVE_MODEL}")
        except Exception as e:
            print(f"❌ Gemini Live bağlantı hatası: {e}")
            self._connected = False

    async def disconnect(self):
        if self._ctx and self._session:
            try:
                await self._ctx.__aexit__(None, None, None)
            except Exception:
                pass
        self._connected = False
        self._session = None

    async def send_frame(self, jpeg_bytes: bytes):
        if not self._connected or not self._session: return
        try:
            await self._session.send_realtime_input(
                video=types.Blob(mime_type="image/jpeg", data=jpeg_bytes)
            )
        except Exception as e:
            print(f"⚠️ Frame hatası: {e}")
            self._connected = False

    async def send_event(self, text: str):
        if not self._connected or not self._session: return
        try:
            await self._session.send_client_content(
                turns=types.Content(role="user", parts=[types.Part(text=text)]),
                turn_complete=True,
            )
        except Exception as e:
            print(f"⚠️ Event hatası: {e}")
            self._connected = False

    async def receive_loop(self):
        while True:
            if not self._connected:
                await asyncio.sleep(self._reconnect_delay)
                self._reconnect_delay = min(self._reconnect_delay * 2, 30)
                await self.connect()
                continue
            try:
                accumulated = ""
                async for response in self._session.receive():
                    if hasattr(response, "text") and response.text:
                        accumulated += response.text
                    sc = getattr(response, "server_content", None)
                    if sc and getattr(sc, "turn_complete", False):
                        text = accumulated.strip()
                        if text and len(text) >= 5:
                            await self.text_queue.put(text)
                            print(f"   🤖 Live: {text}")
                        accumulated = ""
            except Exception as e:
                print(f"⚠️ Receive hatası, yeniden bağlanılıyor: {e}")
                self._connected = False
                await self.disconnect()


# ─── ElevenLabs TTS ───────────────────────────────────────────────────────────

class ElevenLabsTTS:
    def __init__(self):
        if not ELEVEN_API_KEY: raise ValueError("ELEVEN_API_KEY bulunamadi!")
        self.client = AsyncElevenLabs(api_key=ELEVEN_API_KEY)
        self._process = None
        self._speaking = False
        print(f"✅ TTS hazir: ElevenLabs Turbo v2.5 (Ses ID: {ELEVEN_VOICE_ID})")

    def is_speaking(self) -> bool: return self._speaking

    async def prepare(self, text: str) -> str | None:
        for attempt in range(2):
            tmp_path = None
            try:
                t0 = time.monotonic()
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                    tmp_path = f.name
                with open(tmp_path, "wb") as f:
                    async for chunk in self.client.text_to_speech.convert(
                        voice_id=ELEVEN_VOICE_ID,
                        output_format="mp3_44100_128",
                        text=text,
                        model_id="eleven_turbo_v2_5",
                    ):
                        if chunk: f.write(chunk)
                elapsed = (time.monotonic() - t0) * 1000
                print(f"   🎵 Ses hazir ({elapsed:.0f}ms): {text[:50]}")
                return tmp_path
            except Exception as e:
                print(f"   ⚠️  TTS hata (deneme {attempt+1}/2): {e}")
                if tmp_path:
                    try: os.remove(tmp_path)
                    except OSError: pass
                if attempt == 0: await asyncio.sleep(1.5)
        return None

    async def play(self, audio_path: str):
        if self._process and self._process.poll() is None:
            self._process.terminate()
            await asyncio.sleep(0.05)
        self._speaking = True
        self._process = subprocess.Popen(["afplay", audio_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    async def wait_until_done(self):
        if self._process: await asyncio.to_thread(self._process.wait)
        self._speaking = False

    def stop(self):
        if self._process and self._process.poll() is None: self._process.terminate()
        self._speaking = False

# ─── Flask Web Sunucusu (Mevcut Sisteminiz - Değiştirilmedi) ──────────────────

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>AI Spiker — YOLO Monitor</title>
    <meta charset="utf-8">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { background: #0a0a0a; color: #fff; font-family: monospace; }
        .container { display: flex; flex-direction: column; align-items: center; padding: 20px; gap: 16px; }
        h1 { color: #00ff88; font-size: 1.4em; letter-spacing: 2px; }
        img { width: 100%; max-width: 900px; border: 2px solid #00ff88; border-radius: 8px; }
        .status { color: #aaa; font-size: 0.85em; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎙️ AI SPİKER — YOLO + Re-ID CANLI (LIVE API)</h1>
        <img src="/video" alt="Kamera">
        <div class="status">Tarayıcıyı yenilemeye gerek yok — otomatik güncellenir</div>
    </div>
</body>
</html>
"""

class WebServer:
    def __init__(self):
        self.app = Flask(__name__)
        self._frame: bytes | None = None
        self._lock = threading.Lock()
        self.state: "MatchState | None" = None
        self._is_speaking: bool = False
        self._person_count: int = 0
        self._gemini_error: str = ""

        @self.app.route("/")
        def index(): return render_template_string(HTML_PAGE)

        @self.app.route("/video")
        def video(): return Response(self._generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

        @self.app.route("/api/status")
        def api_status():
            s = self.state
            return jsonify({
                "last_commentary": s.last_commentary if s else "",
                "total_commentaries": s.total_commentaries if s else 0,
                "elapsed_minutes": s.elapsed_minutes if s else 0,
                "is_speaking": self._is_speaking,
                "person_count": self._person_count,
                "score": s.score if s else [0, 0],
                "camera_ok": s.camera_ok if s else False,
                "is_commentary_active": s.is_commentary_active if s else False,
                "visible_ids": [d["id"] for d in s.last_detections] if s else [],
                "registration_mode": s.registration_mode if s else False,
                "registration_target_id": s.registration_target_id if s else None,
                "unnamed_visible": [d["id"] for d in (s.last_detections if s else []) if not d.get("is_named", False)],
                "half": s.half if s else 1,
                "touch_counts": s.touch_counts if s else {},
                "is_suppressed": (time.monotonic() < s.suppressed_until) if s else False,
                "named_player_count": len(s.roster) if s else 0,
                "gemini_error": self._gemini_error,
            })

        @self.app.route("/api/half", methods=["POST"])
        def api_half():
            from flask import request
            data = request.get_json(force=True)
            half = int(data.get("half", 2))
            if self.state:
                self.state.half = half
                self.state.half_start_time = time.monotonic()
                self.state.opening_done = False   
                self.state.pass_sequence_count = 0
                self.state.suppressed_until = 0.0
            return jsonify({"ok": True, "half": half})
            
        @self.app.route("/api/toggle_spiker", methods=["POST"])
        def api_toggle_spiker():
            from flask import request
            data = request.get_json(force=True)
            active = bool(data.get("active", False))
            if self.state:
                self.state.is_commentary_active = active
                if active:
                    self.state.start_time = time.monotonic()
                    self.state.opening_done = False  
            return jsonify({"ok": True, "active": active})

        @self.app.route("/api/history")
        def api_history():
            s = self.state
            return jsonify({"history": list(s.commentary_history) if s else []})

        @self.app.route("/api/score", methods=["POST"])
        def api_score():
            from flask import request
            data = request.get_json(force=True)
            team, delta = int(data.get("team", 0)), int(data.get("delta", 1)) 
            if self.state and team in (0, 1):
                self.state.score[team] = max(0, self.state.score[team] + delta)
            return jsonify({"score": self.state.score if self.state else [0, 0]})

        @self.app.route("/api/registration", methods=["POST"])
        def api_registration():
            from flask import request
            data = request.get_json(force=True)
            active = bool(data.get("active", False))
            if self.state:
                self.state.registration_mode = active
                if not active: self.state.registration_target_id = None
            return jsonify({"ok": True, "registration_mode": active})

        @self.app.route("/api/roster", methods=["GET", "POST"])
        def api_roster():
            from flask import request
            if request.method == "POST":
                data = request.get_json(force=True)
                track_id, name = int(data.get("id", -1)), str(data.get("name", "")).strip()
                if self.state and track_id >= 0:
                    if name: self.state.roster[track_id] = name
                    else: self.state.roster.pop(track_id, None)
            return jsonify({"roster": {str(k): v for k, v in (self.state.roster if self.state else {}).items()}})

        @self.app.route("/api/camera", methods=["POST"])
        def api_camera():
            from flask import request
            source = request.get_json(force=True).get("source", "0")
            config_path = os.path.expanduser("~/.ai_commentator_keys.json")
            try:
                import json as _json
                cfg = {}
                if os.path.exists(config_path):
                    with open(config_path) as f: cfg = _json.load(f)
                cfg["CAMERA_SOURCE"] = str(source)
                with open(config_path, "w") as f: _json.dump(cfg, f)
            except Exception as e:
                return jsonify({"ok": False, "error": str(e)}), 500
            return jsonify({"ok": True, "source": source})

    def update_status(self, is_speaking: bool, person_count: int, gemini_error: str = ""):
        self._is_speaking = is_speaking
        self._person_count = person_count
        if gemini_error: self._gemini_error = gemini_error

    def update_frame(self, frame: np.ndarray):
        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self._lock: self._frame = jpeg.tobytes()

    def _generate(self):
        while True:
            with self._lock: frame = self._frame
            if frame: yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(1 / 30)

    def start(self):
        threading.Thread(target=lambda: self.app.run(host="0.0.0.0", port=5001, debug=False, use_reloader=False), daemon=True).start()
        print("✅ Web sunucu: http://localhost:5001")


# ─── Ana Pipeline (Live API ile Yenilendi) ────────────────────────────────────

class CommentatorPipeline:
    def __init__(self):
        print("⏳ Kamera aciliyor...")
        if isinstance(CAMERA_SOURCE, str):
            self.cap = cv2.VideoCapture(CAMERA_SOURCE)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            self.cap = cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_AVFOUNDATION)

        if not self.cap.isOpened(): raise RuntimeError("Kamera acılamadi.")
        print(f"✅ Kamera: {int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

        # GeminiAnalyzer yerine GeminiLiveSession başlatılıyor
        self.yolo, self.live, self.tts, self.web, self.state = YOLOTracker(), GeminiLiveSession(), ElevenLabsTTS(), WebServer(), MatchState()
        self.web.state = self.state

        self._latest_frame, self._frame_lock = None, threading.Lock()
        self.commentary_queue = asyncio.Queue(maxsize=3)
        self.urgent_queue = asyncio.Queue(maxsize=1)
        self.running = True
        
        self._last_dribble_time: float = 0.0
        self._last_attack_time: float = 0.0
        self._last_freekick_time: float = 0.0        
        self._active_events: set[str] = set()        
        self._last_spoke_for: str = ""               
        self._last_spoke_time: float = 0.0           

    def _warmup_camera(self):
        if isinstance(CAMERA_SOURCE, str): return
        print(f"⏳ Kamera isiniyor ({WARMUP_FRAMES} frame)...")
        for i in range(WARMUP_FRAMES):
            ret, frame = self.cap.read()
            if ret and frame.mean() > 1.0:
                for _ in range(WARMUP_FRAMES - i - 1): self.cap.read()
                return
            time.sleep(0.1)
        print("✅ Kamera isindi")

    def _get_latest_frame(self):
        with self._frame_lock: return self._latest_frame.copy() if self._latest_frame is not None else None

    def _set_latest_frame(self, frame):
        with self._frame_lock: self._latest_frame = frame

    async def camera_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret and frame.mean() > 1.0:
                self._set_latest_frame(frame)
                self.state.camera_ok = True
            else:
                if self.state.camera_ok: print("   ⚠️  Kamera kesildi, yeniden baglaniliyor...")
                self.state.camera_ok = False
                await asyncio.sleep(1.0)
                self.cap.release()
                self.cap = cv2.VideoCapture(CAMERA_SOURCE) if isinstance(CAMERA_SOURCE, str) else cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_AVFOUNDATION)
            await asyncio.sleep(1 / 30)

    # ── Video Stream (Live API İçin Eklendi) ──
    def _to_jpeg_stream(self, frame: np.ndarray) -> bytes:
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        img = img.resize(STREAM_RES, Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=JPEG_QUALITY)
        return buf.getvalue()

    async def video_stream_loop(self):
        """Live API'ye sürekli video akışı sağlar."""
        interval = 1 / STREAM_FPS
        while self.running:
            frame = self._get_latest_frame()
            if frame is not None and self.state.camera_ok and self.state.is_commentary_active:
                jpeg = await asyncio.to_thread(self._to_jpeg_stream, frame)
                await self.live.send_frame(jpeg)
            await asyncio.sleep(interval)

    @staticmethod
    def _px_to_kmh(px_per_sec: float) -> float:
        return px_per_sec * 0.0625 * 3.6  

    def _named_player_count(self) -> int:
        return len(self.state.roster)

    def _detect_event(self) -> tuple[str | None, dict]:
        now = time.monotonic()
        if self.state.is_goal_detected:
            return "goal", {"player": self.state.confirmed_possessor or "", "team": self.state.goal_team}

        if self.state.is_shot_detected:
            return "shot", {"player": self.state.confirmed_possessor or ""}

        if self.state.is_freekick_setup and (now - self._last_freekick_time) >= 10.0:
            self._last_freekick_time = now
            return "freekick", {"player": self.state.confirmed_possessor or ""}

        if now < self.state.suppressed_until: return None, {}
        if self._named_player_count() < 1: return None, {}

        if (self.state.confirmed_possessor
                and self.state.last_confirmed_possessor
                and self.state.confirmed_possessor != self.state.last_confirmed_possessor):
            frm = self.state.last_confirmed_possessor
            to  = self.state.confirmed_possessor
            peak_spd = self.state.peak_ball_speed
            self.state.last_confirmed_possessor = self.state.confirmed_possessor
            self.state.peak_ball_speed = 0.0  
            self.state.last_pass_time = now
            if to == self._last_spoke_for and (now - self._last_spoke_time) < 2.0:
                return None, {}
            return "possession_change", {
                "from": frm, "to": to,
                "speed": peak_spd,
                "speed_kmh": self._px_to_kmh(peak_spd),
            }

        if (self.state.confirmed_possessor
                and self.state.ball_speed_px_per_sec > 200
                and now - self._last_dribble_time >= 3.0):
            self._last_dribble_time = now
            return "dribble", {
                "player": self.state.confirmed_possessor,
                "speed": self.state.ball_speed_px_per_sec,
                "speed_kmh": self._px_to_kmh(self.state.ball_speed_px_per_sec),
            }

        if (self.state.confirmed_possessor
                and 40 < self.state.ball_speed_px_per_sec < 350
                and (self.state.ball_x_norm < 0.25 or self.state.ball_x_norm > 0.75)
                and now - self._last_attack_time >= 5.0):
            self._last_attack_time = now
            return "attack", {"player": self.state.confirmed_possessor}

        return None, {}

    async def _handle_event(self, event: str, data: dict, frame):
        gemini_events = {"dribble", "freekick", "attack", "opening"}
        if event in gemini_events and event in self._active_events: return
        if event in gemini_events: self._active_events.add(event)
        
        text: str | None = None

        if event == "goal":
            player = data.get("player", "")
            team   = data.get("team", -1)
            now    = time.monotonic()
            self.state.pass_sequence_count = 0
            self.state.last_goal_time = now
            self.state.is_goal_detected = False
            self.state.suppressed_until = now + 6.0
            if team in (0, 1):
                self.state.score[team] += 1
                skor = f"{self.state.score[0]}-{self.state.score[1]}"
            else: skor = ""
            
            if player: gol_text = f"GOOOL! {player} attı! {skor}"
            elif skor: gol_text = f"GOOOL! GOOOL! Skor: {skor}"
            else: gol_text = "GOOOL! GOOOL! GOOOL!"
            self._active_events.discard(event)
            await self._enqueue_urgent(gol_text)
            return

        if event == "possession_change":
            frm   = data.get("from", "")
            to    = data["to"]
            speed = data["speed"]   
            now_t = time.monotonic()

            if (now_t - self.state.last_pass_time) > 5.0 and self.state.pass_sequence_count > 0:
                self.state.pass_sequence_count = 0

            if self.state.pass_sequence_count >= 3: self.state.pass_sequence_count = 0
            self.state.pass_sequence_count += 1
            count = self.state.pass_sequence_count

            frm_named = not frm.startswith("Oyuncu_")
            to_named  = not to.startswith("Oyuncu_")

            if not frm_named and not to_named: return

            if speed < 250:  
                if count == 1:
                    if to_named: candidates = [f"{to}.", f"Top {_turkish_dat(to)}.", f"{to} aldı.", f"{to}'da top."]
                    else: candidates = ["Top değişti.", "Rakip aldı."]
                    text = _pick(candidates, self.state.commentary_history)
                elif count == 2:
                    if frm_named and to_named: candidates = [f"{_turkish_abl(frm)} {_turkish_dat(to)}.", f"{frm} verdi, {to} aldı.", f"{to}. {_turkish_abl(frm)} pas."]
                    elif to_named: candidates = [f"Top {_turkish_dat(to)}.", f"{to} devraldı."]
                    else: candidates = [f"{_turkish_abl(frm)} verdi.", f"{frm} geçti."]
                    text = _pick(candidates, self.state.commentary_history)
                elif count == 3:
                    candidates = ["Paslaşmalar devam ediyor.", "Tempo yavaş, pozisyon aranıyor.", "Top dolaşıyor.", "Rahat bir tempo."]
                    text = _pick(candidates, self.state.commentary_history)
                    self.state.suppressed_until = now_t + 8.0
            else:  
                self.state.pass_sequence_count = 0
                if frm_named and to_named: candidates = [f"{_turkish_abl(frm)} {_turkish_dat(to)}, hızlı!", f"Hızlı! {frm} gönderdi, {to}!", f"{to}! {_turkish_abl(frm)} süratli geçiş."]
                elif to_named: candidates = [f"Hızlı pas, {to}!", f"{to} yakaladı!"]
                else: candidates = [f"Hızlı geçiş, {_turkish_abl(frm)}!", "Hızlı geçiş!"]
                text = _pick(candidates, self.state.commentary_history)

        elif event == "shot":
            self.state.pass_sequence_count = 0
            player = data.get("player", "")
            text = f"ŞUUUUUT! {player} vurdu!" if player else "ŞUUUUUT!"
            self.state.suppressed_until = time.monotonic() + 3.0
            self._active_events.discard(event)
            await self._enqueue_urgent(text)
            return

        elif event in ("dribble", "freekick", "attack", "opening"):
            # REST API yerine Live API'ye Prompt Gönder
            prompt_template = GEMINI_PROMPTS.get(event)
            if prompt_template:
                format_vars = {
                    **data,
                    "speed": data.get("speed", 0),
                    "speed_kmh": data.get("speed_kmh", 0),
                    "half": self.state.half,
                    "minute": self.state.half_elapsed_minutes,
                    "person_count": len(self.state.last_detections),
                }
                user_msg = prompt_template.format(**format_vars)
                
                # Context Ekle
                top5 = sorted(self.state.touch_counts.items(), key=lambda x: -x[1])[:5]
                context_lines = [f"{self.state.half}. devre, {self.state.half_elapsed_minutes}. dakika."]
                if top5: context_lines.append("En çok topla buluşanlar: " + ", ".join(f"{n}({c})" for n, c in top5))
                user_msg = "\n".join(context_lines) + "\n\n" + user_msg
                
                await self.live.send_event(user_msg)
            
            # Live API asenkron çalıştığı için text beklemeyiz, Live receive_loop handle edecek.
            self._active_events.discard(event)

        if text: # (possession_change gibi lokal üretilen text'ler)
            player = data.get("to") or data.get("player") or ""
            if player:
                self._last_spoke_for = player
                self._last_spoke_time = time.monotonic()
            await self._enqueue(text)


    # ── Live Yorumları Ele Alma (Yeni) ──
    async def process_live_text_loop(self):
        """Live API'den gelen asenkron metinleri TTS kuyruğuna gönderir."""
        while self.running:
            try:
                text = await asyncio.wait_for(self.live.text_queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue

            if not text or len(text.strip()) < 5: continue
            if "SESSIZ" in text.upper() and len(text) < 15: continue
            
            await self._enqueue(text)


    async def _enqueue_urgent(self, text: str):
        audio_path = await self.tts.prepare(text)
        if not audio_path: return
        self.state.last_commentary = text
        if self.urgent_queue.full():
            try:
                _, old = self.urgent_queue.get_nowait()
                try: os.remove(old)
                except OSError: pass
            except asyncio.QueueEmpty: pass
        self.urgent_queue.put_nowait((text, audio_path))

    async def _enqueue(self, text: str):
        if not text or len(text.strip()) < 2: return
        recent = list(self.state.commentary_history)[-3:]
        if text in recent: return
        
        is_short = len(text) <= SHORT_COMMENT_CHARS
        if is_short and self.commentary_queue.full(): return
        if not is_short and not self.commentary_queue.empty(): return

        audio_path = await self.tts.prepare(text)
        if not audio_path: return

        self.state.last_commentary = text
        try:
            self.commentary_queue.put_nowait((text, audio_path))
        except asyncio.QueueFull:
            try: os.remove(audio_path)
            except OSError: pass

    async def yolo_loop(self):
        while self.running:
            t0 = time.monotonic()
            frame = self._get_latest_frame()
            if frame is None:
                await asyncio.sleep(YOLO_INTERVAL)
                continue

            annotated, detections, ball_detections = await asyncio.to_thread(
                self.yolo.process, cv2.resize(frame, YOLO_RES), self.state
            )
            self.web.update_frame(annotated)
            self.state.last_detections = detections
            self.web.update_status(self.tts.is_speaking(), len(detections)) 

            if not self.state.is_commentary_active:
                await asyncio.sleep(max(0.01, YOLO_INTERVAL - (time.monotonic() - t0)))
                continue

            if not self.state.opening_done and len(detections) > 0:
                self.state.opening_done = True
                asyncio.create_task(self._handle_event("opening", {}, frame))

            event, data = self._detect_event()
            if event:
                asyncio.create_task(self._handle_event(event, data, frame))

            await asyncio.sleep(max(0.01, YOLO_INTERVAL - (time.monotonic() - t0)))

    async def playback_loop(self):
        while self.running:
            try:
                try:
                    commentary, audio_path = self.urgent_queue.get_nowait()
                    self.tts.stop()
                    while not self.commentary_queue.empty():
                        try:
                            _, old = self.commentary_queue.get_nowait()
                            try: os.remove(old)
                            except OSError: pass
                        except asyncio.QueueEmpty: break
                    print(f"   🚨 ACİL Spiker: {commentary}")
                except asyncio.QueueEmpty:
                    try:
                        commentary, audio_path = await asyncio.wait_for(self.commentary_queue.get(), timeout=0.5)
                        print(f"   🔊 Spiker: {commentary}")
                    except asyncio.TimeoutError:
                        continue

                if not audio_path or not os.path.exists(audio_path):
                    continue

                self.state.commentary_history.append(commentary)
                self.state.total_commentaries += 1
                await self.tts.play(audio_path)
                await self.tts.wait_until_done()
                try: os.remove(audio_path)
                except OSError: pass
                print(f"   ✅ Yorum #{self.state.total_commentaries} tamamlandi\n")

            except Exception as e:
                print(f"   ⚠️  Playback hata (devam ediyor): {e}")
                await asyncio.sleep(0.5)

    def run(self):
        print("\n" + "═" * 55 + "\n  🎙️  AI SPİKER PRO — LIVE API BAŞLATILDI\n  Tarayicida ac: http://localhost:5001\n" + "═" * 55 + "\n")
        self._warmup_camera()
        self.web.start()
        
        loop = asyncio.new_event_loop()
        
        def run_async():
            asyncio.set_event_loop(loop)
            
            async def main():
                # Önce Live API'ye bağlan
                await self.live.connect()
                
                # Bütün loopları aynı anda çalıştır
                await asyncio.gather(
                    self.camera_loop(), 
                    self.yolo_loop(), 
                    self.video_stream_loop(), # Yeni: Videoyu Live'a aktarır
                    self.live.receive_loop(), # Yeni: Live'dan metin dinler
                    self.process_live_text_loop(), # Yeni: Gelen metni TTS kuyruğuna koyar
                    self.playback_loop()
                )
                
            loop.run_until_complete(main())
            
        async_thread = threading.Thread(target=run_async, daemon=True)
        async_thread.start()
        try: async_thread.join()
        except KeyboardInterrupt: pass
        finally:
            self.running = False
            self.tts.stop()
            loop.run_until_complete(self.live.disconnect())
            self.cap.release()
            print("\n✅ Kapatildi.")

if __name__ == "__main__":
    if not GEMINI_API_KEY:
        print("❌ GEMINI_API_KEY eksik")
        raise SystemExit(1)
    if not ELEVEN_API_KEY:
        print("❌ ELEVEN_API_KEY eksik")
        raise SystemExit(1)
        
    pipeline = CommentatorPipeline()
    pipeline.run()