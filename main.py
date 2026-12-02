import tkinter as tk
from gui import LoginWindow

if __name__ == "__main__":
    root = tk.Tk()
    app = LoginWindow(root)
    root.mainloop()
# import cv2
# import mediapipe as mp
# from mediapipe.tasks import python
# from mediapipe.tasks.python import vision
# import numpy as np
# import time
# from collections import deque

# # --- 1. ФУНКЦИЯ ДЛЯ ВЫЧИСЛЕНИЯ УГЛОВ ---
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

# # --- 2. НАСТРОЙКА ДЕТЕКТОРА (Включаем Blendshapes для рта) ---
# base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
# options = vision.FaceLandmarkerOptions(
#     base_options=base_options, 
#     num_faces=2,
#     output_face_blendshapes=True # <--- ВАЖНО: включаем анализ мимики
# )
# detector = vision.FaceLandmarker.create_from_options(options)

# # --- 3. ПЕРЕМЕННЫЕ И НАСТРОЙКИ ---
# YAW_THRESHOLD = 20.0
# PITCH_THRESHOLD = 15.0
# TIME_WARNING = 1.0
# TIME_VIOLATION = 3.0

# bad_pose_start_time = None
# no_face_start_time = None
# yaw_history = deque(maxlen=5)
# pitch_history = deque(maxlen=5)

# # Настройки детектора речи
# MOUTH_OPEN_THRESHOLD = 0.3 # Порог открытия рта (от 0 до 1)
# mouth_open_count = 0       # Счетчик открытий рта
# last_mouth_state = False   # Был ли рот открыт в прошлом кадре
# mouth_history = deque(maxlen=30) # История открытий рта (для таймера)

# cap = cv2.VideoCapture(0)

# while cap.isOpened():
#     success, image = cap.read()
#     if not success:
#         continue

#     h, w, _ = image.shape
#     rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#     mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
#     detection_result = detector.detect(mp_image)
    
#     current_time = time.time()
    
#     status = "NORMAL"
#     status_color = (0, 255, 0) # Зеленый
#     is_talking = False
    
#     num_faces = len(detection_result.face_landmarks) if detection_result.face_landmarks else 0
    
#     # --- ЛОГИКА НАРУШЕНИЙ ---
#     if num_faces == 0:
#         if no_face_start_time is None:
#             no_face_start_time = current_time
#         else:
#             duration = current_time - no_face_start_time
#             if duration > TIME_VIOLATION:
#                 status = "VIOLATION: NO FACE DETECTED"
#                 status_color = (0, 0, 255)
#             elif duration > TIME_WARNING:
#                 status = "WARNING: NO FACE"
#                 status_color = (0, 165, 255)
                
#         bad_pose_start_time = None
#         yaw_history.clear()
#         pitch_history.clear()
#         mouth_history.clear()
        
#     elif num_faces > 1:
#         status = "VIOLATION: MULTIPLE FACES"
#         status_color = (0, 0, 255)
#         no_face_start_time = None
#         bad_pose_start_time = None
        
#     else:
#         # Один человек
#         no_face_start_time = None
#         face_landmarks = detection_result.face_landmarks[0]
        
#         # --- АНАЛИЗ ПОЗЫ ---
#         raw_pitch, raw_yaw, roll = get_head_pose(face_landmarks, w, h)
#         yaw_history.append(raw_yaw)
#         pitch_history.append(raw_pitch)
#         yaw = sum(yaw_history) / len(yaw_history)
#         pitch = sum(pitch_history) / len(pitch_history)
        
#         # Рисуем точки
#         for idx in [1, 152, 33, 263, 61, 291]:
#             x, y = int(face_landmarks[idx].x * w), int(face_landmarks[idx].y * h)
#             cv2.circle(image, (x, y), 2, (0, 0, 255), -1)

#         # --- АНАЛИЗ РЕЧИ (МИМИКИ) ---
#         # Достаем jawOpen из blendshapes
#         jaw_open_value = 0.0
#         if detection_result.face_blendshapes:
#             blendshapes = detection_result.face_blendshapes[0]
#             for shape in blendshapes:
#                 if shape.category_name == 'jawOpen':
#                     jaw_open_value = shape.score
#                     break
        
#         is_mouth_open = jaw_open_value > MOUTH_OPEN_THRESHOLD
        
#         # Считаем "хлопки" рта (открылся-закрылся)
#         if is_mouth_open and not last_mouth_state:
#             mouth_open_count += 1
#             mouth_history.append(current_time)
        
#         last_mouth_state = is_mouth_open
        
#         # Убираем из истории старые открытия (старше 3 секунд)
#         while mouth_history and current_time - mouth_history[0] > 3.0:
#             mouth_history.popleft()
            
#         # Если рот открывался 3 и более раз за 3 секунды - человек говорит
#         if len(mouth_history) >= 3:
#             is_talking = True

#         # --- ВЫСТАВЛЕНИЕ СТАТУСА ---
#         if abs(yaw) > YAW_THRESHOLD or abs(pitch) > PITCH_THRESHOLD:
#             if bad_pose_start_time is None:
#                 bad_pose_start_time = current_time
#             duration = current_time - bad_pose_start_time
            
#             if duration > TIME_VIOLATION:
#                 status = "VIOLATION: LOOKING AWAY"
#                 status_color = (0, 0, 255)
#             elif duration > TIME_WARNING:
#                 status = "WARNING: LOOKING AWAY"
#                 status_color = (0, 165, 255)
#         else:
#             bad_pose_start_time = None

#         # Если человек говорит, перекрываем статус предупреждением о речи
#         if is_talking:
#             status = "WARNING: TALKING DETECTED"
#             status_color = (0, 165, 255) # Оранжевый

#     # --- ОТРИСОВКА ИНТЕРФЕЙСА ---
#     cv2.rectangle(image, (0, 0), (w, 50), status_color, -1)
#     cv2.putText(image, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
#     if num_faces == 1:
#         cv2.putText(image, f"Yaw: {int(yaw)}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
#         cv2.putText(image, f"Pitch: {int(pitch)}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
#         cv2.putText(image, f"Jaw Open: {jaw_open_value:.2f}", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
#         # Выводим количество "открытий" рта
#         cv2.putText(image, f"Talk activity: {len(mouth_history)}/3", (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

#     cv2.imshow('Proctoring System (2 Zones + Speech)', image)
#     if cv2.waitKey(5) & 0xFF == 27:
#         break

# cap.release()
# cv2.destroyAllWindows()