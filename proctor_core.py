"""
Модуль ядра системы прокторинга.

Отвечает за:
- Захват видеопотока с веб-камеры;
- Детекцию лиц и landmarks через MediaPipe FaceLandmarker;
- Вычисление позы головы (yaw/pitch/roll) методом solvePnP;
- Анализ состояния глаз через ручной LBP-алгоритм (dip_lbp);
- Анализ присутствия/положения лица через цветовую сегментацию (dip_manual);
- Детекцию речи по blendshape jawOpen;
- Формирование журнала событий и итогового ОЦЕНКАа.

Работает в отдельном потоке (threading.Thread), общается с GUI
через два queue.Queue: frame_queue (кадры для отображения) и
log_queue (события для журнала).
"""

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

# Импорты ручных алгоритмов ЦОИ (тема курсовой: метод "не из коробки")
import dip_lbp as lbp
import dip_manual as dip


# ---------------------------------------------------------------------------
# Константы модели головы (3D-точки в мм, стандартная антропометрическая модель)
# ---------------------------------------------------------------------------
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),          # кончик носа
    (0.0, -330.0, -65.0),     # подбородок
    (-225.0, 170.0, -135.0),  # левый угол глаза
    (225.0, 170.0, -135.0),   # правый угол глаза
    (-150.0, -150.0, -125.0), # левый угол рта
    (150.0, -150.0, -125.0),  # правый угол рта
], dtype=np.float64)

# Индексы MediaPipe FaceMesh, соответствующие MODEL_POINTS
LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]


def get_head_pose(face_landmarks, w, h):
    """
    Вычисляет углы поворота головы (pitch, yaw, roll) в градусах
    методом PnP (Perspective-n-Point).

    Алгоритм:
    1. Берём 6 3D-точек модели и соответствующие им 2D-landmarks.
    2. Строим матрицу камеры (focal_length = ширина кадра, центр = середина).
    3. cv2.solvePnP находит вектор вращения и вектор трансляции.
    4. Rodrigues -> матрица вращения -> decomposeProjectionMatrix -> углы Эйлера.
    5. Нормализуем pitch/yaw в диапазон [-90, 90].

    Args:
        face_landmarks: список landmarks MediaPipe для одного лица.
        w, h: ширина и высота кадра в пикселях.

    Returns:
        (pitch, yaw, roll) — углы в градусах.
    """
    image_points = np.array([
        (face_landmarks[i].x * w, face_landmarks[i].y * h)
        for i in LANDMARK_INDICES
    ], dtype=np.float64)

    focal_length = float(w)
    center = (w / 2.0, h / 2.0)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))

    success, rotation_vector, translation_vector = cv2.solvePnP(
        MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return 0.0, 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rotation_vector)
    proj_matrix = np.hstack((rmat, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
    pitch, yaw, roll = euler_angles.flatten()

    # Нормализация в [-90, 90]
    pitch = pitch - 180 if pitch > 90 else pitch
    yaw = yaw - 180 if yaw > 90 else yaw
    return float(pitch), float(yaw), float(roll)


class ProctorEngine(threading.Thread):
    """
    Поток обработки видеопотока прокторинга.

    Атрибуты конфигурации (можно менять из GUI):
        is_oral_mode        — режим устного экзамена (речь разрешена).
        YAW_THRESHOLD       — порог по yaw для детекции отвлечения (градусы).
        PITCH_THRESHOLD     — порог по pitch.
        TIME_WARNING        — время до статуса "ВНИМАНИЕ" (сек).
        TIME_VIOLATION      — время до статуса "НАРУШЕНИЕ" (сек).
        MOUTH_OPEN_THRESHOLD— порог blendshape jawOpen.
        LBP_EVERY           — частота анализа глаз (каждый N-й кадр).
        MANUAL_EVERY        — частота цветового анализа (каждый N-й кадр).
        SLEEP_MIN_SEC       — минимальное время закрытых глаз для нарушения.
        BLINK_MAX_SEC       — максимальное время моргания (не нарушение).
    """

    # --- Пороги детекции позы головы ---
    YAW_THRESHOLD = 20.0
    PITCH_THRESHOLD = 15.0
    TIME_WARNING = 1.0
    TIME_VIOLATION = 3.0

    # --- Пороги детекции речи ---
    MOUTH_OPEN_THRESHOLD = 0.3

    # --- Частота ручных алгоритмов ЦОИ ---
    LBP_EVERY = 10      # анализ глаз
    MANUAL_EVERY = 15    # цветовая сегментация

    # --- Временные пороги для глаз ---
    SLEEP_MIN_SEC = 2.0
    BLINK_MAX_SEC = 0.25

    # --- Минимальная доля кадра, которую должно занимать кожное пятно ---
    MANUAL_MIN_AREA = 0.02

    def __init__(self, student_name, frame_queue, log_queue):
        """
        Args:
            student_name: ФИО студента (для имени файла лога).
            frame_queue: queue.Queue для передачи обработанных кадров в GUI.
            log_queue:   queue.Queue для передачи событий в журнал GUI.
        """
        super().__init__(daemon=True)
        self.student_name = student_name
        self.frame_queue = frame_queue
        self.log_queue = log_queue
        self.running = True

        self.is_oral_mode = False

        # Счётчики и состояния для LBP-анализа глаз
        self.lbp_counter = 0
        self.eyes_closed_since = None
        self.eye_state_last = "OPEN"
        self.metrics = {}  # метрики для отображения на видео

        # Счётчики и состояния для цветового анализа
        self.manual_counter = 0
        self.manual_last_state = "NORMAL"

        # Таймеры сессии
        self.session_start_time = time.time()
        self.violation_time = 0.0
        self.last_frame_time = time.time()

        # Подготовка файла логов
        if not os.path.exists("logs"):
            os.makedirs("logs")
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        safe_name = "".join(
            c for c in student_name if c.isalpha() or c.isdigit() or c == ' '
        ).rstrip().replace(' ', '_')
        self.log_filename = f"logs/{safe_name}_{timestamp}.txt"
        self._log_file = open(self.log_filename, "w", encoding="utf-8")
        self._log_file.write(
            f"=== СЕССИЯ ПРОКТОРИНГА ===\n"
            f"Студент: {student_name}\n"
            f"Начало сессии: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"===========================\n\n"
        )
        self._log_file.flush()

    # ------------------------------------------------------------------
    # Публичные методы управления
    # ------------------------------------------------------------------

    def stop(self):
        """Остановить поток обработки (вызывается из GUI)."""
        self.running = False

    def set_exam_mode(self, is_oral):
        """
        Переключить режим экзамена.

        Args:
            is_oral: True — устный (речь разрешена), False — письменный.
        """
        self.is_oral_mode = is_oral
        mode_text = "Устный (речь разрешена)" if is_oral else "Письменный (речь запрещена)"
        self.log_event(f"СМЕНА РЕЖИМА: {mode_text}")

    def log_event(self, event_type):
        """
        Записать событие в журнал GUI и в файл лога.

        Args:
            event_type: текст события (WARNING/VIOLATION/NORMAL/...).
        """
        current_time = datetime.now().strftime("%H:%M:%S")
        log_msg = f"[{current_time}] {event_type}"
        try:
            self.log_queue.put_nowait(log_msg)
        except queue.Full:
            pass
        if self._log_file and not self._log_file.closed:
            self._log_file.write(log_msg + "\n")
            self._log_file.flush()

    # ------------------------------------------------------------------
    # Основной цикл потока
    # ------------------------------------------------------------------

    def run(self):
        """Точка входа потока: захват камеры, детекция, анализ, отрисовка."""
        base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=2,
            output_face_blendshapes=True
        )
        detector = vision.FaceLandmarker.create_from_options(options)

        # Состояния детекции
        bad_pose_start_time = None
        no_face_start_time = None
        yaw_history = deque(maxlen=5)
        pitch_history = deque(maxlen=5)
        mouth_history = deque(maxlen=30)
        last_mouth_state = False
        last_logged_status = "NORMAL"

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.log_event("ОШИБКА: не удалось открыть камеру")
            return

        self.session_start_time = time.time()
        self.last_frame_time = time.time()

        try:
            while self.running:
                success, image = cap.read()
                if not success:
                    time.sleep(0.05)
                    continue

                h, w, _ = image.shape
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                current_time = time.time()
                delta_time = current_time - self.last_frame_time
                self.last_frame_time = current_time

                # --- Детекция лиц через MediaPipe ---
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
                detection_result = detector.detect(mp_image)

                status = "NORMAL"
                status_color = (0, 255, 0)  # BGR: зелёный
                is_talking = False
                jaw_open_value = 0.0
                yaw = pitch = 0.0

                num_faces = (
                    len(detection_result.face_landmarks)
                    if detection_result.face_landmarks else 0
                )

                # ---------- Случай 0: лиц нет ----------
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

                # ---------- Случай 2+: несколько лиц ----------
                elif num_faces > 1:
                    status = "НАРУШЕНИЕ: НЕСКОЛЬКО ЛИЦ"
                    status_color = (0, 0, 255)
                    no_face_start_time = None
                    bad_pose_start_time = None

                # ---------- Случай 1: одно лицо ----------
                else:
                    no_face_start_time = None
                    face_landmarks = detection_result.face_landmarks[0]

                    # Поза головы
                    raw_pitch, raw_yaw, _ = get_head_pose(face_landmarks, w, h)
                    yaw_history.append(raw_yaw)
                    pitch_history.append(raw_pitch)
                    yaw = sum(yaw_history) / len(yaw_history)
                    pitch = sum(pitch_history) / len(pitch_history)

                    # Отрисовка опорных точек
                    for idx in LANDMARK_INDICES:
                        x = int(face_landmarks[idx].x * w)
                        y = int(face_landmarks[idx].y * h)
                        cv2.circle(image, (x, y), 2, (0, 0, 255), -1)

                    # --- Ручной LBP-анализ глаз  ---
                    # self.lbp_counter += 1
                    # if self.lbp_counter % self.LBP_EVERY == 0:
                    #     self._analyze_eyes_lbp(rgb_image, face_landmarks, image, w, h)

                    # --- Ручной цветовой анализ присутствия лица ---
                    self.manual_counter += 1
                    if self.manual_counter % self.MANUAL_EVERY == 0:
                        self._analyze_face_color(rgb_image, image, w, h)

                    # --- Blendshape рта ---
                    if detection_result.face_blendshapes:
                        for shape in detection_result.face_blendshapes[0]:
                            if shape.category_name == 'jawOpen':
                                jaw_open_value = shape.score
                                break

                    # --- Детекция речи (только в письменном режиме) ---
                    if not self.is_oral_mode:
                        is_mouth_open = jaw_open_value > self.MOUTH_OPEN_THRESHOLD
                        if is_mouth_open and not last_mouth_state:
                            mouth_history.append(current_time)
                        last_mouth_state = is_mouth_open
                        while mouth_history and current_time - mouth_history[0] > 3.0:
                            mouth_history.popleft()
                        if len(mouth_history) >= 3:
                            is_talking = True
                    else:
                        last_mouth_state = False
                        mouth_history.clear()

                    # --- Детекция отвлечения взгляда ---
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

                    # Речь перекрывает статус (но не нарушение)
                    if is_talking and status == "NORMAL":
                        status = "ВНИМАНИЕ: ОБНАРУЖЕНА РЕЧЬ"
                        status_color = (0, 165, 255)

                # --- Подсчёт времени нарушений ---
                if status != "NORMAL":
                    self.violation_time += delta_time

                # --- Логирование смены статуса ---
                if status != last_logged_status:
                    if status != "NORMAL":
                        self.log_event(status)
                    elif last_logged_status != "NORMAL":
                        self.log_event("НОРМА: Студент вернулся в нормальное положение")
                    last_logged_status = status

                # --- Отрисовка оверлея ---
                self._draw_overlay(image, w, h, status, status_color,
                                   num_faces, yaw, pitch, jaw_open_value,
                                   mouth_history)

                self.frame_queue.put(image)

        finally:
            cap.release()
            self._finalize_log()

    # ------------------------------------------------------------------
    # Приватные методы анализа
    # ------------------------------------------------------------------

    def _analyze_eyes_lbp(self, rgb_image, face_landmarks, image, w, h):
        """
        Анализ состояния глаз через ручной uniform-LBP алгоритм.

        Детектирует закрытые глаза по резкому росту доли "плоских"
        LBP-кодов (00000000 / 11111111) и падению энтропии гистограммы
        в патче вокруг глаза.

        Результат пишется в self.metrics и визуализируется рамками на image.
        """
        gray = lbp.rgb_to_gray_manual(rgb_image)
        res = lbp.analyze_eyes(gray, face_landmarks)

        both_closed = (
            res["state_left"] == "CLOSED" and
            res["state_right"] == "CLOSED"
        )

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

        # Сохраняем метрики для GUI
        self.metrics["eye_left"]  = res["state_left"]
        self.metrics["eye_right"] = res["state_right"]
        self.metrics["eye_flat"]  = res["left"]["flat"]  if res["left"]  else 0.0
        self.metrics["eye_flat_r"]= res["right"]["flat"] if res["right"] else 0.0
        self.metrics["eye_asym"]  = res["asym"]

        # Рамки вокруг глаз
        for feat, name in ((res["left"], "Л"), (res["right"], "П")):
            if feat is None:
                continue
            x0, y0, x1, y1 = feat["box"]
            is_closed = (
                (name == "Л" and res["state_left"] == "CLOSED") or
                (name == "П" and res["state_right"] == "CLOSED")
            )
            color = (0, 0, 255) if is_closed else (0, 255, 0)
            cv2.rectangle(image, (x0, y0), (x1, y1), color, 2)

    def _analyze_face_color(self, rgb_image, image, w, h):
        """
        Анализ присутствия и положения лица через ручную цветовую
        сегментацию кожи (RGB->YCbCr + порог + морфология + связные компоненты).

        Независимый от MediaPipe "второй канал" проверки:
        - если площадь кожного пятна < MANUAL_MIN_AREA — "лицо не обнаружено";
        - если центр пятна ушёл за пределы 20–80% по X или ниже 80% по Y —
          "лицо смещено" (студент наклонился к телефону/шпаргалке).
        """
        small = dip.downscale_manual(rgb_image, 4)
        ratio, center, bbox = dip.analyze_face_presence(small)
        hs, ws = small.shape[:2]

        manual_status = "NORMAL"
        if ratio < self.MANUAL_MIN_AREA or center is None:
            manual_status = "MANUAL: ЛИЦО НЕ ОБНАРУЖЕНО (цвет. сегм.)"
        else:
            nx, ny = center[0] / ws, center[1] / hs
            if nx < 0.2 or nx > 0.8:
                manual_status = f"MANUAL: ЛИЦО СМЕЩЕНО X={nx:.2f}"
            elif ny > 0.8:
                manual_status = f"MANUAL: ЛИЦО СМЕЩЕНО Y={ny:.2f}"

        if manual_status != self.manual_last_state:
            if manual_status != "NORMAL":
                self.log_event(manual_status)
            self.manual_last_state = manual_status

        if bbox is not None:
            x0 = int(bbox[0] * w / ws)
            y0 = int(bbox[1] * h / hs)
            x1 = int(bbox[2] * w / ws)
            y1 = int(bbox[3] * h / hs)
            cv2.rectangle(image, (x0, y0), (x1, y1), (255, 0, 255), 2)

    # ------------------------------------------------------------------
    # Отрисовка
    # ------------------------------------------------------------------

    def _draw_overlay(self, image, w, h, status, status_color,
                      num_faces, yaw, pitch, jaw_open_value, mouth_history):
        """Рисует статус-бар и метрики поверх кадра."""
        # Статус-бар сверху
        cv2.rectangle(image, (0, 0), (w, 50), status_color, -1)
        cv2.putText(image, status, (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if num_faces != 1:
            return

        y = 80
        step = 25
        lines = [
            f"Поворот (Yaw): {int(yaw)}",
            f"Наклон (Pitch): {int(pitch)}",
            f"Открытие рта: {jaw_open_value:.2f}",
        ]
        if not self.is_oral_mode:
            lines.append(f"Активность речи: {len(mouth_history)}/3")
        else:
            lines.append("РЕЖИМ: УСТНЫЙ")

        # Метрики LBP
        if "eye_left" in self.metrics:
            lines.append(f"Лев. глаз: {self.metrics['eye_left']}")
            lines.append(f"Пр. глаз: {self.metrics['eye_right']}")
            lines.append(
                f"LBP flat: {self.metrics['eye_flat']:.2f} / "
                f"{self.metrics['eye_flat_r']:.2f}"
            )
            lines.append(f"Асимметрия: {self.metrics['eye_asym']:.2f}")

        for text in lines:
            cv2.putText(image, text, (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
            y += step

    # ------------------------------------------------------------------
    # Завершение
    # ------------------------------------------------------------------

    def _finalize_log(self):
        """Записывает итоговый ОЦЕНКА и закрывает файл лога."""
        total = time.time() - self.session_start_time
        percent = (self.violation_time / total * 100) if total > 0 else 0.0

        if self._log_file and not self._log_file.closed:
            f = self._log_file
            f.write(f"\n===========================\n")
            f.write(f"Конец сессии: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Общее время сессии: {total:.2f} сек.\n")
            f.write(f"Время с нарушениями: {self.violation_time:.2f} сек.\n")
            f.write(f"Процент нарушений: {percent:.1f}%\n\n")
            f.write("=== ИТОГОВАЯ ОЦЕНКА ===\n")
            if percent > 35.0:
                f.write("ОЦЕНКА: КРИТИЧЕСКИЕ НАРУШЕНИЯ!\n")
                f.write("Студент вел себя крайне подозрительно. "
                        "Зафиксированы серьезные нарушения. "
                        "Требуется вмешательство преподавателя.\n")
            elif percent > 20.0:
                f.write("ОЦЕНКА: ПОДОЗРИТЕЛЬНОЕ ПОВЕДЕНИЕ.\n")
                f.write("Рекомендуется обратить внимание на записи "
                        "с нарушениями.\n")
            else:
                f.write("ОЦЕНКА: НАРУШЕНИЙ НЕ ВЫЯВЛЕНО.\n")
                f.write("Студент вел себя в пределах нормы.\n")
            f.flush()
            f.close()