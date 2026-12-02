import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
from collections import deque
import threading
import queue
import os
from datetime import datetime
import dip_lbp as lbp  # <-- Импорт нашего ручного модуля LBP

# --- 1. ФУНКЦИЯ ДЛЯ ВЫЧИСЛЕНИЯ УГЛОВ ---
def get_head_pose(face_landmarks, w, h):
    model_points = np.array([
        (0.0, 0.0, 0.0), (0.0, -330.0, -65.0), (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0), (-150.0, -150.0, -125.0), (150.0, -150.0, -125.0)
    ], dtype=np.float64)
    landmark_indices = [1, 152, 33, 263, 61, 291]
    image_points = np.array([
        (face_landmarks[i].x * w, face_landmarks[i].y * h) for i in landmark_indices
    ], dtype=np.float64)
    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))
    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    rmat, _ = cv2.Rodrigues(rotation_vector)
    proj_matrix = np.hstack((rmat, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
    euler_angles = euler_angles.flatten()
    pitch, yaw, roll = euler_angles
    pitch = pitch - 180 if pitch > 90 else pitch
    yaw = yaw - 180 if yaw > 90 else yaw
    return pitch, yaw, roll

class ProctorEngine(threading.Thread):
    def __init__(self, student_name, frame_queue, log_queue):
        super().__init__()
        self.student_name = student_name
        self.frame_queue = frame_queue
        self.log_queue = log_queue
        self.running = True
        
        self.is_oral_mode = False 
        self.YAW_THRESHOLD = 20.0
        self.PITCH_THRESHOLD = 15.0
        self.TIME_WARNING = 1.0
        self.TIME_VIOLATION = 3.0
        self.MOUTH_OPEN_THRESHOLD = 0.3
        
        # --- Настройки для LBP анализа глаз ---
        self.LBP_EVERY = 3            # анализ глаз каждый 3-й кадр
        self.lbp_counter = 0
        self.eyes_closed_since = None # время, когда глаза стали закрыты
        self.eye_state_last = "OPEN"
        self.BLINK_MAX_SEC = 0.25     # моргание — не нарушение
        self.SLEEP_MIN_SEC = 2.0      # закрыты дольше — нарушение
        self.metrics = {}             # метрики для GUI
        
        self.session_start_time = time.time()
        self.violation_time = 0.0
        self.last_frame_time = time.time()
        
        if not os.path.exists("logs"):
            os.makedirs("logs")
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        safe_name = "".join([c for c in student_name if c.isalpha() or c.isdigit() or c==' ']).rstrip().replace(' ', '_')
        self.log_filename = f"logs/{safe_name}_{timestamp}.txt"
        with open(self.log_filename, "w", encoding="utf-8") as f:
            f.write(f"=== СЕССИЯ ПРОКТОРИНГА ===\n")
            f.write(f"Студент: {student_name}\n")
            f.write(f"Начало сессии: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("===========================\n\n")

    def stop(self):
        self.running = False

    def set_exam_mode(self, is_oral):
        self.is_oral_mode = is_oral
        mode_text = "Устный (речь разрешена)" if is_oral else "Письменный (речь запрещена)"
        self.log_event(f"СМЕНА РЕЖИМА: {mode_text}")

    def log_event(self, event_type):
        current_time = datetime.now().strftime("%H:%M:%S")
        log_msg = f"[{current_time}] {event_type}"
        self.log_queue.put(log_msg)
        with open(self.log_filename, "a", encoding="utf-8") as f:
            f.write(log_msg + "\n")

    def run(self):
        base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
        options = vision.FaceLandmarkerOptions(
            base_options=base_options, num_faces=2, output_face_blendshapes=True
        )
        detector = vision.FaceLandmarker.create_from_options(options)
        
        bad_pose_start_time = None
        no_face_start_time = None
        yaw_history = deque(maxlen=5)
        pitch_history = deque(maxlen=5)
        mouth_open_count = 0       
        last_mouth_state = False   
        mouth_history = deque(maxlen=30) 
        
        cap = cv2.VideoCapture(0)
        last_logged_status = "NORMAL"
        self.session_start_time = time.time()
        self.last_frame_time = time.time()
        
        while cap.isOpened() and self.running:
            success, image = cap.read()
            if not success:
                continue
                
            h, w, _ = image.shape
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
            detection_result = detector.detect(mp_image)
            
            current_time = time.time()
            delta_time = current_time - self.last_frame_time
            self.last_frame_time = current_time
            
            status = "NORMAL"
            status_color = (0, 255, 0)
            is_talking = False
            
            num_faces = len(detection_result.face_landmarks) if detection_result.face_landmarks else 0
            
            if num_faces == 0:
                if no_face_start_time is None:
                    no_face_start_time = current_time
                else:
                    duration = current_time - no_face_start_time
                    if duration > self.TIME_VIOLATION:
                        status = "НАРУШЕНИЕ: ЛИЦО НЕ ОБНАРУЖЕНО"
                        status_color = (0, 0, 255)
                    elif duration > self.TIME_WARNING:
                        status = "ВНИМАНИЕ: ЛИЦО НЕ ОБНАРУЖЕНО"
                        status_color = (0, 165, 255)
                bad_pose_start_time = None
                yaw_history.clear()
                pitch_history.clear()
                mouth_history.clear()
            elif num_faces > 1:
                status = "НАРУШЕНИЕ: ОБНАРУЖЕНО НЕСКОЛЬКО ЛИЦ"
                status_color = (0, 0, 255)
                no_face_start_time = None
                bad_pose_start_time = None
            else:
                no_face_start_time = None
                face_landmarks = detection_result.face_landmarks[0]
                
                raw_pitch, raw_yaw, roll = get_head_pose(face_landmarks, w, h)
                yaw_history.append(raw_yaw)
                pitch_history.append(raw_pitch)
                yaw = sum(yaw_history) / len(yaw_history)
                pitch = sum(pitch_history) / len(pitch_history)
                
                for idx in [1, 152, 33, 263, 61, 291]:
                    x, y = int(face_landmarks[idx].x * w), int(face_landmarks[idx].y * h)
                    cv2.circle(image, (x, y), 2, (0, 0, 255), -1)
                
                # --- АНАЛИЗ ГЛАЗ ЧЕРЕЗ РУЧНОЙ LBP ---
                self.lbp_counter += 1
                if self.lbp_counter % self.LBP_EVERY == 0:
                    gray = lbp.rgb_to_gray_manual(rgb_image)
                    res = lbp.analyze_eyes(gray, face_landmarks)
                    
                    both_closed = (res["state_left"] == "CLOSED" and res["state_right"] == "CLOSED")
                    
                    now = time.time()
                    if both_closed:
                        if self.eyes_closed_since is None:
                            self.eyes_closed_since = now
                        dur = now - self.eyes_closed_since
                        if dur > self.SLEEP_MIN_SEC and self.eye_state_last != "SLEEP":
                            self.eye_state_last = "SLEEP"
                            self.log_event(f"НАРУШЕНИЕ: ГЛАЗА ЗАКРЫТЫ {dur:.1f}с")
                    else:
                        if self.eyes_closed_since is not None:
                            dur = now - self.eyes_closed_since
                            if dur > self.BLINK_MAX_SEC:
                                self.log_event(f"ВНИМАНИЕ: ДЛИТЕЛЬНОЕ МОРГАНИЕ {dur:.2f}с")
                            self.eyes_closed_since = None
                        if self.eye_state_last == "SLEEP":
                            self.eye_state_last = "OPEN"
                            self.log_event("НОРМА: Глаза открыты")
                            
                    self.metrics["eye_left"]  = res["state_left"]
                    self.metrics["eye_right"] = res["state_right"]
                    self.metrics["eye_flat"]  = (res["left"]["flat"]  if res["left"]  else 0)
                    self.metrics["eye_flat_r"]= (res["right"]["flat"] if res["right"] else 0)
                    self.metrics["eye_asym"]  = res["asym"]
                    
                    # Визуализация рамок глаз
                    for f, name in ((res["left"], "Л"), (res["right"], "П")):
                        if f:
                            x0, y0, x1, y1 = f["box"]
                            is_closed = (name == "Л" and res["state_left"] == "CLOSED") or \
                                        (name == "П" and res["state_right"] == "CLOSED")
                            col = (0, 0, 255) if is_closed else (0, 255, 0)
                            cv2.rectangle(image, (x0, y0), (x1, y1), col, 2)
                
                jaw_open_value = 0.0
                if detection_result.face_blendshapes:
                    blendshapes = detection_result.face_blendshapes[0]
                    for shape in blendshapes:
                        if shape.category_name == 'jawOpen':
                            jaw_open_value = shape.score
                            break
                
                if not self.is_oral_mode:
                    is_mouth_open = jaw_open_value > self.MOUTH_OPEN_THRESHOLD
                    if is_mouth_open and not last_mouth_state:
                        mouth_open_count += 1
                        mouth_history.append(current_time)
                    last_mouth_state = is_mouth_open
                    while mouth_history and current_time - mouth_history[0] > 3.0:
                        mouth_history.popleft()
                    if len(mouth_history) >= 3:
                        is_talking = True
                else:
                    is_talking = False
                    last_mouth_state = False
                    mouth_history.clear()
                
                if abs(yaw) > self.YAW_THRESHOLD or abs(pitch) > self.PITCH_THRESHOLD:
                    if bad_pose_start_time is None:
                        bad_pose_start_time = current_time
                    duration = current_time - bad_pose_start_time
                    if duration > self.TIME_VIOLATION:
                        status = "НАРУШЕНИЕ: ОТВЛЕЧЕНИЕ ВЗГЛЯДА"
                        status_color = (0, 0, 255)
                    elif duration > self.TIME_WARNING:
                        status = "ВНИМАНИЕ: ОТВЛЕЧЕНИЕ ВЗГЛЯДА"
                        status_color = (0, 165, 255)
                else:
                    bad_pose_start_time = None
                
                if is_talking:
                    status = "ВНИМАНИЕ: ОБНАРУЖЕНА РЕЧЬ"
                    status_color = (0, 165, 255)
                    
            if status != "NORMAL":
                self.violation_time += delta_time
                
            if status != last_logged_status:
                if status != "NORMAL": 
                    self.log_event(status)
                elif last_logged_status != "NORMAL":
                    self.log_event("НОРМА: Студент вернулся в нормальное положение")
                last_logged_status = status
                
            cv2.rectangle(image, (0, 0), (w, 50), status_color, -1)
            cv2.putText(image, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if num_faces == 1:
                cv2.putText(image, f"Поворот (Yaw): {int(yaw)}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                cv2.putText(image, f"Наклон (Pitch): {int(pitch)}", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                cv2.putText(image, f"Открытие рта: {jaw_open_value:.2f}", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                if not self.is_oral_mode:
                    cv2.putText(image, f"Активность речи: {len(mouth_history)}/3", (20, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                else:
                    cv2.putText(image, "РЕЖИМ: УСТНЫЙ", (20, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Вывод метрик LBP на видео
                y_offset = 180
                if "eye_left" in self.metrics:
                    cv2.putText(image, f"Лев. глаз: {self.metrics['eye_left']}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                    cv2.putText(image, f"Пр. глаз: {self.metrics['eye_right']}", (20, y_offset+25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                    cv2.putText(image, f"LBP flat: {self.metrics['eye_flat']:.2f} / {self.metrics['eye_flat_r']:.2f}", (20, y_offset+50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                    cv2.putText(image, f"Асимметрия: {self.metrics['eye_asym']:.2f}", (20, y_offset+75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                    
            self.frame_queue.put(image)
            
        cap.release()
        total_session_time = time.time() - self.session_start_time
        if total_session_time > 0:
            violation_percent = (self.violation_time / total_session_time) * 100
        else:
            violation_percent = 0.0
            
        with open(self.log_filename, "a", encoding="utf-8") as f:
            f.write(f"\n===========================\n")
            f.write(f"Конец сессии: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Общее время сессии: {total_session_time:.2f} сек.\n")
            f.write(f"Время с нарушениями: {self.violation_time:.2f} сек.\n")
            f.write(f"Процент нарушений: {violation_percent:.1f}%\n\n")
            f.write("=== ИТОГОВЫЙ ВЕРДИКТ ===\n")
            if violation_percent > 35.0:
                f.write("ВЕРДИКТ: КРИТИЧЕСКИЕ НАРУШЕНИЯ!\n")
                f.write("Студент вел себя крайне подозрительно. Зафиксированы серьезные нарушения. Требуется вмешательство преподавателя.\n")
            elif violation_percent > 20.0:
                f.write("ВЕРДИКТ: ПОДОЗРИТЕЛЬНОЕ ПОВЕДЕНИЕ.\n")
                f.write("Студент вел себя подозрительно. Рекомендуется обратить внимание на записи с нарушениями.\n")
            else:
                f.write("ВЕРДИКТ: НАРУШЕНИЙ НЕ ВЫЯВЛЕНО.\n")
                f.write("Студент вел себя в пределах нормы. Экзамен пройден без подозрительных активностей.\n")
# import cv2
# import mediapipe as mp
# from mediapipe.tasks import python
# from mediapipe.tasks.python import vision
# import numpy as np
# import time
# from collections import deque
# import threading
# import queue
# import os
# from datetime import datetime 
# import dip_lbp as lbp
# import time
# import dip_manual as dip

# # --- 1. ФУНКЦИЯ ДЛЯ ВЫЧИСЛЕНИЯ УГЛОВ (БЕЗ ИЗМЕНЕНИЙ) ---
# def get_head_pose(face_landmarks, w, h):
#     model_points = np.array([
#         (0.0, 0.0, 0.0), (0.0, -330.0, -65.0), (-225.0, 170.0, -135.0),
#         (225.0, 170.0, -135.0), (-150.0, -150.0, -125.0), (150.0, -150.0, -125.0)
#     ], dtype=np.float64)

#     landmark_indices = [1, 152, 33, 263, 61, 291]
#     image_points = np.array([
#         (face_landmarks[i].x * w, face_landmarks[i].y * h) for i in landmark_indices
#     ], dtype=np.float64)

#     focal_length = w
#     center = (w / 2, h / 2)
#     camera_matrix = np.array([[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]], dtype=np.float64)
#     dist_coeffs = np.zeros((4, 1))

#     success, rotation_vector, translation_vector = cv2.solvePnP(
#         model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
#     )

#     rmat, _ = cv2.Rodrigues(rotation_vector)
#     proj_matrix = np.hstack((rmat, translation_vector))
#     _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
    
#     euler_angles = euler_angles.flatten()
#     pitch, yaw, roll = euler_angles
#     pitch = pitch - 180 if pitch > 90 else pitch
#     yaw = yaw - 180 if yaw > 90 else yaw
    
#     return pitch, yaw, roll

# class ProctorEngine(threading.Thread):
#     def __init__(self, student_name, frame_queue, log_queue):
#         super().__init__()
#         self.student_name = student_name
#         self.frame_queue = frame_queue
#         self.log_queue = log_queue
#         self.running = True
        
#         # --- НОВОЕ: Флаг режима экзамена ---
#         self.is_oral_mode = False 

#         self.YAW_THRESHOLD = 20.0
#         self.PITCH_THRESHOLD = 15.0
#         self.TIME_WARNING = 1.0
#         self.TIME_VIOLATION = 3.0
#         self.MOUTH_OPEN_THRESHOLD = 0.3 
        
#         self.MANUAL_EVERY = 6          # анализ каждый 6-й кадр (скорость)
#         self.MANUAL_MIN_AREA = 0.02    # доля кадра, ниже которой «лица нет»
#         self.manual_counter = 0
#         self.manual_last_state = "NORMAL"
        
        
#         self.LBP_EVERY = 3            # анализ глаз каждый 3-й кадр
#         self.lbp_counter = 0
#         self.eyes_closed_since = None # время, когда глаза стали закрыты
#         self.eye_state_last = "OPEN"
#         self.BLINK_MAX_SEC = 0.25     # моргание — не нарушение
#         self.SLEEP_MIN_SEC = 2.0  
 

#         self.session_start_time = time.time()
#         self.violation_time = 0.0
#         self.last_frame_time = time.time()

#         if not os.path.exists("logs"):
#             os.makedirs("logs")
#         timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
#         safe_name = "".join([c for c in student_name if c.isalpha() or c.isdigit() or c==' ']).rstrip().replace(' ', '_')
#         self.log_filename = f"logs/{safe_name}_{timestamp}.txt"
        
#         with open(self.log_filename, "w", encoding="utf-8") as f:
#             f.write(f"=== СЕССИЯ ПРОКТОРИНГА ===\n")
#             f.write(f"Студент: {student_name}\n")
#             f.write(f"Начало сессии: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
#             f.write("===========================\n\n")

#     def stop(self):
#         self.running = False

#     # --- НОВЫЙ МЕТОД ДЛЯ ПЕРЕКЛЮЧЕНИЯ РЕЖИМА ---
#     def set_exam_mode(self, is_oral):
#         self.is_oral_mode = is_oral
#         mode_text = "УСТНЫЙ (речь разрешена)" if is_oral else "ПИСЬМЕННЫЙ (речь запрещена)"
#         self.log_event(f"СМЕНА РЕЖИМА: {mode_text}")

#     def log_event(self, event_type):
#         current_time = datetime.now().strftime("%H:%M:%S")
#         log_msg = f"[{current_time}] {event_type}"
        
#         self.log_queue.put(log_msg)
        
#         with open(self.log_filename, "a", encoding="utf-8") as f:
#             f.write(log_msg + "\n")

#     def run(self):
#         base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
#         options = vision.FaceLandmarkerOptions(
#             base_options=base_options, num_faces=2, output_face_blendshapes=True
#         )
#         detector = vision.FaceLandmarker.create_from_options(options)

#         bad_pose_start_time = None
#         no_face_start_time = None
#         yaw_history = deque(maxlen=5)
#         pitch_history = deque(maxlen=5)
#         mouth_open_count = 0       
#         last_mouth_state = False   
#         mouth_history = deque(maxlen=30) 

#         cap = cv2.VideoCapture(0)
#         last_logged_status = "NORMAL"
        
#         self.session_start_time = time.time()
#         self.last_frame_time = time.time()

#         while cap.isOpened() and self.running:
#             success, image = cap.read()
#             if not success:
#                 continue

#             h, w, _ = image.shape
#             rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) 
            
#             self.manual_counter += 1
#             if self.manual_counter % self.MANUAL_EVERY == 0:
#                 small = dip.downscale_manual(rgb_image, 4)          # ~160x120
#                 ratio, center, bbox = dip.analyze_face_presence(small)
#                 hs, ws = small.shape[:2]
#                 manual_status = "NORMAL"
#                 if ratio < self.MANUAL_MIN_AREA or center is None:
#                     manual_status = "MANUAL: NO FACE (color segm.)"
#                 else:
#                     nx, ny = center[0] / ws, center[1] / hs
#                     if nx < 0.2 or nx > 0.8:
#                         manual_status = f"MANUAL: FACE SHIFTED X={nx:.2f}"
#                     elif ny > 0.8:
#                         manual_status = f"MANUAL: FACE SHIFTED Y={ny:.2f}"
#                 if manual_status != self.manual_last_state:
#                     if manual_status != "NORMAL":
#                         self.log_event(manual_status)   # события идут в журнал эксперту
#                     self.manual_last_state = manual_status
#                 if bbox is not None:                    # показать эксперту на видео
#                     x0, y0, x1, y1 = [int(v * w / ws) for v in bbox]
#                     cv2.rectangle(image, (x0, y0), (x1, y1), (255, 0, 255), 2) 
        
#             mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
#             detection_result = detector.detect(mp_image)
            
#             current_time = time.time()
#             delta_time = current_time - self.last_frame_time
#             self.last_frame_time = current_time
            
#             status = "NORMAL"
#             status_color = (0, 255, 0)
#             is_talking = False
            
#             num_faces = len(detection_result.face_landmarks) if detection_result.face_landmarks else 0 
            
            
            
#             if num_faces == 0:
#                 if no_face_start_time is None:
#                     no_face_start_time = current_time
#                 else:
#                     duration = current_time - no_face_start_time
#                     if duration > self.TIME_VIOLATION:
#                         status = "VIOLATION: NO FACE DETECTED"
#                         status_color = (0, 0, 255)
#                     elif duration > self.TIME_WARNING:
#                         status = "WARNING: NO FACE"
#                         status_color = (0, 165, 255)
                        
#                 bad_pose_start_time = None
#                 yaw_history.clear()
#                 pitch_history.clear()
#                 mouth_history.clear()
                
#             elif num_faces > 1:
#                 status = "VIOLATION: MULTIPLE FACES"
#                 status_color = (0, 0, 255)
#                 no_face_start_time = None
#                 bad_pose_start_time = None
                
#             else:
#                 no_face_start_time = None
#                 face_landmarks = detection_result.face_landmarks[0]
                
#                 raw_pitch, raw_yaw, roll = get_head_pose(face_landmarks, w, h)
#                 yaw_history.append(raw_yaw)
#                 pitch_history.append(raw_pitch)
#                 yaw = sum(yaw_history) / len(yaw_history)
#                 pitch = sum(pitch_history) / len(pitch_history)
                
#                 for idx in [1, 152, 33, 263, 61, 291]:
#                     x, y = int(face_landmarks[idx].x * w), int(face_landmarks[idx].y * h)
#                     cv2.circle(image, (x, y), 2, (0, 0, 255), -1)

#                 jaw_open_value = 0.0
#                 if detection_result.face_blendshapes:
#                     blendshapes = detection_result.face_blendshapes[0]
#                     for shape in blendshapes:
#                         if shape.category_name == 'jawOpen':
#                             jaw_open_value = shape.score
#                             break
                
#                 # --- НОВОЕ: Проверяем режим экзамена перед анализом речи ---
#                 if not self.is_oral_mode:
#                     is_mouth_open = jaw_open_value > self.MOUTH_OPEN_THRESHOLD
                    
#                     if is_mouth_open and not last_mouth_state:
#                         mouth_open_count += 1
#                         mouth_history.append(current_time)
                    
#                     last_mouth_state = is_mouth_open
                    
#                     while mouth_history and current_time - mouth_history[0] > 3.0:
#                         mouth_history.popleft()
                        
#                     if len(mouth_history) >= 3:
#                         is_talking = True
#                 else:
#                     is_talking = False
#                     last_mouth_state = False
#                     mouth_history.clear() # Сбрасываем историю, если переключились в устный режим

#                 if abs(yaw) > self.YAW_THRESHOLD or abs(pitch) > self.PITCH_THRESHOLD:
#                     if bad_pose_start_time is None:
#                         bad_pose_start_time = current_time
#                     duration = current_time - bad_pose_start_time
                    
#                     if duration > self.TIME_VIOLATION:
#                         status = "VIOLATION: LOOKING AWAY"
#                         status_color = (0, 0, 255)
#                     elif duration > self.TIME_WARNING:
#                         status = "WARNING: LOOKING AWAY"
#                         status_color = (0, 165, 255)
#                 else:
#                     bad_pose_start_time = None

#                 if is_talking:
#                     status = "WARNING: TALKING DETECTED"
#                     status_color = (0, 165, 255)

#             if status != "NORMAL":
#                 self.violation_time += delta_time

#             if status != last_logged_status:
#                 if status != "NORMAL": 
#                     self.log_event(status)
#                 elif last_logged_status != "NORMAL":
#                     self.log_event("NORMAL: Student returned to normal")
#                 last_logged_status = status

#             cv2.rectangle(image, (0, 0), (w, 50), status_color, -1)
#             cv2.putText(image, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
#             if num_faces == 1:
#                 cv2.putText(image, f"Yaw: {int(yaw)}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
#                 cv2.putText(image, f"Pitch: {int(pitch)}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
#                 cv2.putText(image, f"Jaw Open: {jaw_open_value:.2f}", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
#                 if not self.is_oral_mode:
#                     cv2.putText(image, f"Talk activity: {len(mouth_history)}/3", (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
#                 else:
#                     cv2.putText(image, f"MODE: ORAL", (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

#             self.frame_queue.put(image)

#         cap.release()
        
#         total_session_time = time.time() - self.session_start_time
#         if total_session_time > 0:
#             violation_percent = (self.violation_time / total_session_time) * 100
#         else:
#             violation_percent = 0.0

#         with open(self.log_filename, "a", encoding="utf-8") as f:
#             f.write(f"\n===========================\n")
#             f.write(f"Конец сессии: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
#             f.write(f"Общее время сессии: {total_session_time:.2f} сек.\n")
#             f.write(f"Время с нарушениями: {self.violation_time:.2f} сек.\n")
#             f.write(f"Процент нарушений: {violation_percent:.1f}%\n\n")
            
#             f.write("=== ИТОГОВЫЙ ВЕРДИКТ ===\n")
#             if violation_percent > 35.0:
#                 f.write("ВЕРДИКТ: КРИТИЧЕСКИЕ НАРУШЕНИЯ!\n")
#                 f.write("Студент вел себя крайне подозрительно. Зафиксированы супер-серьезные нарушения. Требуется вмешательство преподавателя.\n")
#             elif violation_percent > 20.0:
#                 f.write("ВЕРДИКТ: ПОДОЗРИТЕЛЬНОЕ ПОВЕДЕНИЕ.\n")
#                 f.write("В целом студент как-то очень подозрительно себя вел. Рекомендуется обратить внимание на записи с нарушениями.\n")
#             else:
#                 f.write("ВЕРДИКТ: НАРУШЕНИЙ НЕ ВЫЯВЛЕНО.\n")
#                 f.write("Студент вел себя в пределах нормы. Экзамен пройден без подозрительных активностей.\n")
