
"""
Модуль ядра системы прокторинга.
Содержит два движка:
1. ProctorEngineMediaPipe - детекция через нейросеть + solvePnP + blendshapes.
2. ProctorEngineColor     - детекция через ручную цветовую сегментацию (dip_manual).
Оба поддерживают калибровку, проверку освещения и гарантированную запись итогового вердикта.
"""
"""
Модуль ядра системы прокторинга.
Содержит два движка:
1. ProctorEngineMediaPipe - детекция через нейросеть + solvePnP + blendshapes.
2. ProctorEngineColor     - детекция через ручную цветовую сегментацию (dip_manual).

Изменения относительно предыдущей версии:
- _finalize_log пишет вердикт И В ФАЙЛ, И В GUI-ЖУРНАЛ;
- защита от двойного вызова _finalize_log;
- в _run_calibration при провале калибровки zero_pitch = 0.0 (а не -85);
- get_head_pose: явные pitch/yaw/roll из Rodrigues, без decomposeProjectionMatrix;
- медианное сглаживание углов (окно 5), а не среднее;
- добавлен roll_dev и калибровка zero_roll;
- break при длительном отказе камеры;
- адаптивный порог освещения через Оцу (dip.is_dark_frame);
- в ProctorEngineColor пишем в оверлей режим экзамена (устный/письменный);
- в ProctorEngineColor пропускаем детекцию речи (не поддерживается — отражено в логе).
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import statistics
from collections import deque
import threading
import queue
import os
from datetime import datetime

# Импорт ручного алгоритма ЦОИ (тема курсовой)
import dip_manual as dip


# ---------------------------------------------------------------------------
# Константы модели головы для MediaPipe
# ---------------------------------------------------------------------------
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),          # кончик носа
    (0.0, -330.0, -65.0),     # подбородок
    (-225.0, 170.0, -135.0),  # левый угол глаза
    (225.0, 170.0, -135.0),   # правый угол глаза
    (-150.0, -150.0, -125.0), # левый угол рта
    (150.0, -150.0, -125.0),  # правый угол рта
], dtype=np.float64)

LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]


def get_head_pose(face_landmarks, w, h):
    """
    Вычисляет углы поворота головы (pitch, yaw, roll) методом solvePnP.
    Углы извлекаются явно из матрицы поворота (Rodrigues) — устойчивее,
    чем decomposeProjectionMatrix.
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

    ok, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return 0.0, 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rvec)
    sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
    if sy > 1e-6:
        pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
        yaw   = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))
        roll  = np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2]))
    else:
        pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
        yaw   = 0.0
        roll  = np.degrees(np.arctan2(-rmat[1, 2], rmat[1, 1]))
    return float(pitch), float(yaw), float(roll)


class BaseProctorEngine(threading.Thread):
    """Базовый класс для общих функций логирования и финализации."""

    def __init__(self, student_name, frame_queue, log_queue):
        super().__init__(daemon=True)
        self.student_name = student_name
        self.frame_queue = frame_queue
        self.log_queue = log_queue
        self.running = True
        self.is_oral_mode = False

        self.session_start_time = time.time()
        self.violation_time = 0.0
        self.last_frame_time = time.time()

        # Защита от повторной финализации
        self._finalized = False

        # Подготовка файла логов
        if not os.path.exists("logs"):
            os.makedirs("logs")
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        safe_name = "".join(
            c for c in student_name if c.isalpha() or c.isdigit() or c == ' '
        ).rstrip().replace(' ', '_')
        self.log_filename = f"logs/{safe_name}_{timestamp}.txt"
        self._log_file = open(self.log_filename, "w", encoding="utf-8")
        self._write_header()

    def _write_header(self):
        self._log_file.write(
            f"=== СЕССИЯ ПРОКТОРИНГА ===\n"
            f"Студент: {self.student_name}\n"
            f"Начало сессии: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"===========================\n\n"
        )
        self._log_file.flush()

    def stop(self):
        self.running = False

    def set_exam_mode(self, is_oral):
        self.is_oral_mode = is_oral
        mode_text = "Устный (речь разрешена)" if is_oral else "Письменный (речь запрещена)"
        self.log_event(f"СМЕНА РЕЖИМА: {mode_text}")

    def log_event(self, event_type):
        current_time = datetime.now().strftime("%H:%M:%S")
        log_msg = f"[{current_time}] {event_type}"
        try:
            self.log_queue.put_nowait(log_msg)
        except queue.Full:
            pass
        if self._log_file and not self._log_file.closed:
            self._log_file.write(log_msg + "\n")
            self._log_file.flush()

    def _finalize_log(self):
        """
        Записывает итоговую статистику и вердикт.
        Вызывается в finally внутри run() и дополнительно защищён
        флагом _finalized от двойного вызова.
        Вердикт попадает и в файл, и в GUI-журнал (log_queue).
        """
        if self._finalized:
            return
        self._finalized = True

        total = time.time() - self.session_start_time
        percent = (self.violation_time / total * 100) if total > 0 else 0.0

        if percent > 35.0:
            verdict = "ВЕРДИКТ: КРИТИЧЕСКИЕ НАРУШЕНИЯ!"
            explanation = ("Студент вёл себя крайне подозрительно. "
                           "Требуется вмешательство преподавателя.")
        elif percent > 20.0:
            verdict = "ВЕРДИКТ: ПОДОЗРИТЕЛЬНОЕ ПОВЕДЕНИЕ."
            explanation = ("Рекомендуется обратить внимание на записи "
                           "с нарушениями.")
        else:
            verdict = "ВЕРДИКТ: НАРУШЕНИЙ НЕ ВЫЯВЛЕНО."
            explanation = "Студент вёл себя в пределах нормы."

        summary_lines = [
            "===========================",
            f"Конец сессии: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Общее время сессии: {total:.2f} сек.",
            f"Время с нарушениями: {self.violation_time:.2f} сек. "
            f"({percent:.1f}%)",
            "=== ИТОГОВЫЙ ВЕРДИКТ ===",
            verdict,
            explanation,
            "===========================",
        ]
        summary = "\n".join(summary_lines)

        # 1) в GUI-журнал (построчно, чтобы не ломать виджет)
        for line in summary_lines:
            self.log_event(line)

        # 2) в файл
        if self._log_file and not self._log_file.closed:
            f = self._log_file
            f.write("\n" + summary + "\n")
            f.flush()
            f.close()


class ProctorEngineMediaPipe(BaseProctorEngine):
    """
    Метод 1: MediaPipe + solvePnP + blendshapes.
    Точная детекция позы, речи и отсутствия лица.
    """

    YAW_THRESHOLD = 30.0
    PITCH_THRESHOLD = 25.0
    ROLL_THRESHOLD = 35.0
    TIME_WARNING = 1.5
    TIME_VIOLATION = 3.5
    MOUTH_OPEN_THRESHOLD = 0.3
    CALIBRATION_DURATION = 3.0
    SMOOTH_WINDOW = 5          # медианное окно (было 15 при среднем)
    LIGHT_THRESHOLD = 40
    MAX_CONSECUTIVE_READ_FAILS = 50

    def run(self):
        base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=2,
            output_face_blendshapes=True,
        )
        detector = vision.FaceLandmarker.create_from_options(options)
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            self.log_event("ОШИБКА: не удалось открыть камеру")
            self._finalize_log()
            return

        # --- Калибровка ---
        self._run_calibration(cap, detector)

        # --- Основной цикл ---
        bad_pose_start_time = None
        no_face_start_time = None
        yaw_history = deque(maxlen=self.SMOOTH_WINDOW)
        pitch_history = deque(maxlen=self.SMOOTH_WINDOW)
        roll_history = deque(maxlen=self.SMOOTH_WINDOW)
        mouth_history = deque(maxlen=30)
        last_mouth_state = False
        last_logged_status = "NORMAL"
        self.light_warning_logged = False
        consecutive_read_fails = 0

        self.session_start_time = time.time()
        self.last_frame_time = time.time()

        try:
            while self.running:
                success, image = cap.read()
                if not success:
                    consecutive_read_fails += 1
                    if consecutive_read_fails >= self.MAX_CONSECUTIVE_READ_FAILS:
                        self.log_event("ОШИБКА: камера перестала отдавать кадры")
                        break
                    time.sleep(0.05)
                    continue
                consecutive_read_fails = 0

                h, w, _ = image.shape
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                current_time = time.time()
                delta_time = current_time - self.last_frame_time
                self.last_frame_time = current_time

                # Детектор освещения (адаптивный через Оцу)
                gray_light = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                brightness = float(gray_light.mean())
                dark_frame = dip.is_dark_frame(gray_light, self.LIGHT_THRESHOLD)
                if dark_frame and not self.light_warning_logged:
                    self.light_warning_logged = True
                    self.log_event(
                        f"ВНИМАНИЕ: ПЛОХОЕ ОСВЕЩЕНИЕ (яркость={brightness:.0f}). "
                        f"Включите свет!"
                    )
                if not dark_frame:
                    self.light_warning_logged = False

                # Детекция лиц
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                    data=rgb_image)
                detection_result = detector.detect(mp_image)

                status = "NORMAL"
                status_color = (0, 255, 0)
                is_talking = False
                jaw_open_value = 0.0
                yaw = pitch = roll = 0.0
                yaw_dev = pitch_dev = roll_dev = 0.0

                num_faces = (len(detection_result.face_landmarks)
                             if detection_result.face_landmarks else 0)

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
                    roll_history.clear()
                    mouth_history.clear()

                elif num_faces > 1:
                    status = "НАРУШЕНИЕ: НЕСКОЛЬКО ЛИЦ"
                    status_color = (0, 0, 255)
                    no_face_start_time = None
                    bad_pose_start_time = None

                else:
                    no_face_start_time = None
                    fl = detection_result.face_landmarks[0]

                    raw_pitch, raw_yaw, raw_roll = get_head_pose(fl, w, h)
                    yaw_history.append(raw_yaw)
                    pitch_history.append(raw_pitch)
                    roll_history.append(raw_roll)
                    # медианное сглаживание — не «размазывает» резкие отклонения
                    yaw = statistics.median(yaw_history)
                    pitch = statistics.median(pitch_history)
                    roll = statistics.median(roll_history)

                    # Отклонение от калиброванного нуля
                    yaw_dev = abs(yaw - self.zero_yaw)
                    pitch_dev = abs(pitch - self.zero_pitch)
                    roll_dev = abs(roll - self.zero_roll)

                    for idx in LANDMARK_INDICES:
                        x = int(fl[idx].x * w)
                        y = int(fl[idx].y * h)
                        cv2.circle(image, (x, y), 2, (0, 0, 255), -1)

                    # Blendshape рта
                    if detection_result.face_blendshapes:
                        for shape in detection_result.face_blendshapes[0]:
                            if shape.category_name == 'jawOpen':
                                jaw_open_value = shape.score
                                break

                    # Детекция речи
                    if not self.is_oral_mode:
                        is_mouth_open = jaw_open_value > self.MOUTH_OPEN_THRESHOLD
                        if is_mouth_open and not last_mouth_state:
                            mouth_history.append(current_time)
                        last_mouth_state = is_mouth_open
                        while (mouth_history
                               and current_time - mouth_history[0] > 3.0):
                            mouth_history.popleft()
                        if len(mouth_history) >= 3:
                            is_talking = True
                    else:
                        last_mouth_state = False
                        mouth_history.clear()

                    # Детекция отвлечения
                    if (yaw_dev > self.YAW_THRESHOLD
                            or pitch_dev > self.PITCH_THRESHOLD
                            or roll_dev > self.ROLL_THRESHOLD):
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

                    if is_talking and status == "NORMAL":
                        status = "ВНИМАНИЕ: ОБНАРУЖЕНА РЕЧЬ"
                        status_color = (0, 165, 255)

                if status != "NORMAL":
                    self.violation_time += delta_time

                if status != last_logged_status:
                    if status != "NORMAL":
                        self.log_event(status)
                    elif last_logged_status != "NORMAL":
                        self.log_event(
                            "НОРМА: Студент вернулся в нормальное положение"
                        )
                    last_logged_status = status

                # Отрисовка оверлея
                cv2.rectangle(image, (0, 0), (w, 50), status_color, -1)
                cv2.putText(image, status, (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                if num_faces == 1:
                    y_pos = 80
                    lines = [
                        f"Yaw: {int(yaw)} (откл: {yaw_dev:.1f})",
                        f"Pitch: {int(pitch)} (откл: {pitch_dev:.1f})",
                        f"Roll: {int(roll)} (откл: {roll_dev:.1f})",
                        f"Рот: {jaw_open_value:.2f}",
                        (f"Речь: {len(mouth_history)}/3"
                         if not self.is_oral_mode else "РЕЖИМ: УСТНЫЙ"),
                    ]
                    for line in lines:
                        cv2.putText(image, line, (20, y_pos),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                    (255, 255, 0), 2)
                        y_pos += 25

                if dark_frame:
                    cv2.rectangle(image, (0, h - 40), (w, h),
                                  (0, 165, 255), -1)
                    cv2.putText(image, "ВКЛЮЧИТЕ СВЕТ!", (20, h - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (255, 255, 255), 2)

                try:
                    self.frame_queue.put_nowait(image)
                except queue.Full:
                    try:
                        self.frame_queue.get_nowait()
                        self.frame_queue.put_nowait(image)
                    except queue.Empty:
                        pass

        finally:
            cap.release()
            self._finalize_log()

    def _run_calibration(self, cap, detector):
        self.log_event("КАЛИБРОВКА: смотрите прямо в камеру 3 секунды...")
        calib_start = time.time()
        buf_yaw, buf_pitch, buf_roll = [], [], []

        while self.running and (time.time() - calib_start) < self.CALIBRATION_DURATION:
            success, image = cap.read()
            if not success:
                time.sleep(0.03)
                continue

            h, w, _ = image.shape
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                           data=rgb))

            if res.face_landmarks and len(res.face_landmarks) == 1:
                p, y, r = get_head_pose(res.face_landmarks[0], w, h)
                buf_yaw.append(y)
                buf_pitch.append(p)
                buf_roll.append(r)

            rem = max(0.0, self.CALIBRATION_DURATION - (time.time() - calib_start))
            cv2.rectangle(image, (0, 0), (w, 80), (255, 165, 0), -1)
            cv2.putText(image, f"КАЛИБРОВКА: ({rem:.1f}с)", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(image, f"Кадров: {len(buf_yaw)}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            try:
                self.frame_queue.put_nowait(image)
            except queue.Full:
                pass
            time.sleep(0.03)

        if len(buf_yaw) >= 10:
            self.zero_yaw = statistics.median(buf_yaw)
            self.zero_pitch = statistics.median(buf_pitch)
            self.zero_roll = statistics.median(buf_roll)
            self.log_event(
                f"КАЛИБРОВКА ЗАВЕРШЕНА: yaw={self.zero_yaw:.1f}, "
                f"pitch={self.zero_pitch:.1f}, roll={self.zero_roll:.1f}"
            )
        else:
            # Ноль по умолчанию — 0.0, а не -85 (иначе любое отклонение
            # даст огромный pitch_dev).
            self.zero_yaw = 0.0
            self.zero_pitch = 0.0
            self.zero_roll = 0.0
            self.log_event(
                "КАЛИБРОВКА ПРЕРВАНА: использован дефолтный ноль (0,0,0). "
                "Детекция отвлечения может быть неточной."
            )


class ProctorEngineColor(BaseProctorEngine):
    """
    Метод 2: Ручная цветовая сегментация (dip_manual).
    Без нейросетей. Детектирует наличие лица и его смещение.
    Детекция речи в этом методе не поддерживается (ограничение метода).
    """

    MANUAL_EVERY = 5
    MANUAL_MIN_AREA = 0.02
    SHIFT_THRESHOLD_X = 0.15
    SHIFT_THRESHOLD_Y = 0.15
    CALIBRATION_DURATION = 3.0
    TIME_WARNING = 1.5
    TIME_VIOLATION = 3.5
    LIGHT_THRESHOLD = 40
    MAX_CONSECUTIVE_READ_FAILS = 50

    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.log_event("ОШИБКА: не удалось открыть камеру")
            self._finalize_log()
            return

        # --- Калибровка ---
        self._run_calibration(cap)

        # --- Основной цикл ---
        no_face_start_time = None
        bad_pose_start_time = None
        last_logged_status = "NORMAL"
        self.light_warning_logged = False
        self.manual_counter = 0
        consecutive_read_fails = 0

        self.session_start_time = time.time()
        self.last_frame_time = time.time()

        # Явно фиксируем в логе ограничение метода
        self.log_event(
            "МЕТОД: цветовая сегментация. Детекция речи не поддерживается."
        )

        try:
            while self.running:
                success, image = cap.read()
                if not success:
                    consecutive_read_fails += 1
                    if consecutive_read_fails >= self.MAX_CONSECUTIVE_READ_FAILS:
                        self.log_event("ОШИБКА: камера перестала отдавать кадры")
                        break
                    time.sleep(0.05)
                    continue
                consecutive_read_fails = 0

                h, w, _ = image.shape
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                current_time = time.time()
                delta_time = current_time - self.last_frame_time
                self.last_frame_time = current_time

                # Детектор освещения (адаптивный через Оцу)
                gray_light = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                brightness = float(gray_light.mean())
                dark_frame = dip.is_dark_frame(gray_light, self.LIGHT_THRESHOLD)
                if dark_frame and not self.light_warning_logged:
                    self.light_warning_logged = True
                    self.log_event(
                        f"ВНИМАНИЕ: ПЛОХОЕ ОСВЕЩЕНИЕ (яркость={brightness:.0f}). "
                        f"Включите свет!"
                    )
                if not dark_frame:
                    self.light_warning_logged = False

                status = "NORMAL"
                status_color = (0, 255, 0)
                ratio, center, bbox = 0.0, None, None
                nx, ny, dx, dy = 0.0, 0.0, 0.0, 0.0
                hs = ws = 1  # защита от деления на 0 ниже

                self.manual_counter += 1
                if self.manual_counter % self.MANUAL_EVERY == 0:
                    small = dip.downscale_manual(rgb_image, 4)
                    ratio, center, bbox = dip.analyze_face_presence(small)
                    hs, ws = small.shape[:2]

                    if ratio < self.MANUAL_MIN_AREA or center is None:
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
                    else:
                        no_face_start_time = None
                        nx, ny = center[0] / ws, center[1] / hs
                        dx = abs(nx - self.zero_cx)
                        dy = abs(ny - self.zero_cy)

                        if (dx > self.SHIFT_THRESHOLD_X
                                or dy > self.SHIFT_THRESHOLD_Y):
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

                if status != "NORMAL":
                    self.violation_time += delta_time

                if status != last_logged_status:
                    if status != "NORMAL":
                        self.log_event(status)
                    elif last_logged_status != "NORMAL":
                        self.log_event(
                            "НОРМА: Студент вернулся в нормальное положение"
                        )
                    last_logged_status = status

                # Отрисовка bbox
                if bbox is not None:
                    x0 = int(bbox[0] * w / ws)
                    y0 = int(bbox[1] * h / hs)
                    x1 = int(bbox[2] * w / ws)
                    y1 = int(bbox[3] * h / hs)
                    cv2.rectangle(image, (x0, y0), (x1, y1),
                                  (255, 0, 255), 2)

                cv2.rectangle(image, (0, 0), (w, 50), status_color, -1)
                cv2.putText(image, status, (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                y_pos = 80
                cv2.putText(image, f"Площадь кожи: {ratio:.3f}", (20, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
                y_pos += 25
                if center is not None:
                    cv2.putText(image, f"Центр: ({nx:.2f}, {ny:.2f})",
                                (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (255, 255, 0), 2)
                    y_pos += 25
                    cv2.putText(image, f"Отклонение: ({dx:.2f}, {dy:.2f})",
                                (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (255, 255, 0), 2)
                    y_pos += 25
                cv2.putText(image,
                            f"Режим: {'УСТНЫЙ' if self.is_oral_mode else 'ПИСЬМЕННЫЙ'}",
                            (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (255, 255, 0), 2)

                if dark_frame:
                    cv2.rectangle(image, (0, h - 40), (w, h),
                                  (0, 165, 255), -1)
                    cv2.putText(image, "ВКЛЮЧИТЕ СВЕТ!", (20, h - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (255, 255, 255), 2)

                try:
                    self.frame_queue.put_nowait(image)
                except queue.Full:
                    try:
                        self.frame_queue.get_nowait()
                        self.frame_queue.put_nowait(image)
                    except queue.Empty:
                        pass

        finally:
            cap.release()
            self._finalize_log()

    def _run_calibration(self, cap):
        self.log_event("КАЛИБРОВКА: смотрите прямо в камеру 3 секунды...")
        calib_start = time.time()
        buf_cx, buf_cy = [], []

        while self.running and (time.time() - calib_start) < self.CALIBRATION_DURATION:
            success, image = cap.read()
            if not success:
                time.sleep(0.03)
                continue

            h, w, _ = image.shape
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            small = dip.downscale_manual(rgb, 4)
            ratio, center, _ = dip.analyze_face_presence(small)

            if center is not None and ratio > self.MANUAL_MIN_AREA:
                hs, ws = small.shape[:2]
                buf_cx.append(center[0] / ws)
                buf_cy.append(center[1] / hs)

            rem = max(0.0, self.CALIBRATION_DURATION - (time.time() - calib_start))
            cv2.rectangle(image, (0, 0), (w, 80), (255, 165, 0), -1)
            cv2.putText(image, f"КАЛИБРОВКА: ({rem:.1f}с)", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(image, f"Кадров: {len(buf_cx)}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            try:
                self.frame_queue.put_nowait(image)
            except queue.Full:
                pass
            time.sleep(0.03)

        if len(buf_cx) >= 10:
            self.zero_cx = statistics.median(buf_cx)
            self.zero_cy = statistics.median(buf_cy)
            self.log_event(
                f"КАЛИБРОВКА ЗАВЕРШЕНА: центр=({self.zero_cx:.2f}, "
                f"{self.zero_cy:.2f})"
            )
        else:
            self.zero_cx = 0.5
            self.zero_cy = 0.5
            self.log_event(
                "КАЛИБРОВКА ПРЕРВАНА: использован дефолтный центр (0.5, 0.5)"
            )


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

# # Импорт ручного алгоритма ЦОИ (тема курсовой)
# import dip_manual as dip


# # ---------------------------------------------------------------------------
# # Константы модели головы для MediaPipe
# # ---------------------------------------------------------------------------
# MODEL_POINTS = np.array([
#     (0.0, 0.0, 0.0),          # кончик носа
#     (0.0, -330.0, -65.0),     # подбородок
#     (-225.0, 170.0, -135.0),  # левый угол глаза
#     (225.0, 170.0, -135.0),   # правый угол глаза
#     (-150.0, -150.0, -125.0), # левый угол рта
#     (150.0, -150.0, -125.0),  # правый угол рта
# ], dtype=np.float64)

# LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]


# def get_head_pose(face_landmarks, w, h):
#     """Вычисляет углы поворота головы (pitch, yaw, roll) методом PnP."""
#     image_points = np.array([
#         (face_landmarks[i].x * w, face_landmarks[i].y * h)
#         for i in LANDMARK_INDICES
#     ], dtype=np.float64)

#     focal_length = float(w)
#     center = (w / 2.0, h / 2.0)
#     camera_matrix = np.array([
#         [focal_length, 0, center[0]],
#         [0, focal_length, center[1]],
#         [0, 0, 1]
#     ], dtype=np.float64)
#     dist_coeffs = np.zeros((4, 1))

#     success, rotation_vector, translation_vector = cv2.solvePnP(
#         MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
#         flags=cv2.SOLVEPNP_ITERATIVE
#     )
#     if not success:
#         return 0.0, 0.0, 0.0

#     rmat, _ = cv2.Rodrigues(rotation_vector)
#     proj_matrix = np.hstack((rmat, translation_vector))
#     _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
#     pitch, yaw, roll = euler_angles.flatten()

#     # Нормализация в [-90, 90]
#     pitch = pitch - 180 if pitch > 90 else pitch
#     yaw = yaw - 180 if yaw > 90 else yaw
#     return float(pitch), float(yaw), float(roll)


# class BaseProctorEngine(threading.Thread):
#     """Базовый класс для общих функций логирования и финализации."""

#     def __init__(self, student_name, frame_queue, log_queue):
#         super().__init__(daemon=True)
#         self.student_name = student_name
#         self.frame_queue = frame_queue
#         self.log_queue = log_queue
#         self.running = True
#         self.is_oral_mode = False
        
#         self.session_start_time = time.time()
#         self.violation_time = 0.0
#         self.last_frame_time = time.time()

#         # Подготовка файла логов
#         if not os.path.exists("logs"):
#             os.makedirs("logs")
#         timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
#         safe_name = "".join(c for c in student_name if c.isalpha() or c.isdigit() or c == ' ').rstrip().replace(' ', '_')
#         self.log_filename = f"logs/{safe_name}_{timestamp}.txt"
#         self._log_file = open(self.log_filename, "w", encoding="utf-8")
#         self._write_header()

#     def _write_header(self):
#         self._log_file.write(
#             f"=== СЕССИЯ ПРОКТОРИНГА ===\n"
#             f"Студент: {self.student_name}\n"
#             f"Начало сессии: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
#             f"===========================\n\n"
#         )
#         self._log_file.flush()

#     def stop(self):
#         self.running = False

#     def set_exam_mode(self, is_oral):
#         self.is_oral_mode = is_oral
#         mode_text = "Устный (речь разрешена)" if is_oral else "Письменный (речь запрещена)"
#         self.log_event(f"СМЕНА РЕЖИМА: {mode_text}")

#     def log_event(self, event_type):
#         current_time = datetime.now().strftime("%H:%M:%S")
#         log_msg = f"[{current_time}] {event_type}"
#         try:
#             self.log_queue.put_nowait(log_msg)
#         except queue.Full:
#             pass
#         if self._log_file and not self._log_file.closed:
#             self._log_file.write(log_msg + "\n")
#             self._log_file.flush()

#     def _finalize_log(self):
#         """Записывает итоговую статистику и вердикт. Вызывается в finally."""
#         total = time.time() - self.session_start_time
#         percent = (self.violation_time / total * 100) if total > 0 else 0.0

#         if self._log_file and not self._log_file.closed:
#             f = self._log_file
#             f.write(f"\n===========================\n")
#             f.write(f"Конец сессии: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
#             f.write(f"Общее время сессии: {total:.2f} сек.\n")
#             f.write(f"Время с нарушениями: {self.violation_time:.2f} сек.\n")
#             f.write(f"Процент нарушений: {percent:.1f}%\n\n")
#             f.write("=== ИТОГОВЫЙ ВЕРДИКТ ===\n")
            
#             if percent > 35.0:
#                 f.write("ВЕРДИКТ: КРИТИЧЕСКИЕ НАРУШЕНИЯ!\n")
#                 f.write("Студент вел себя крайне подозрительно. Требуется вмешательство преподавателя.\n")
#             elif percent > 20.0:
#                 f.write("ВЕРДИКТ: ПОДОЗРИТЕЛЬНОЕ ПОВЕДЕНИЕ.\n")
#                 f.write("Рекомендуется обратить внимание на записи с нарушениями.\n")
#             else:
#                 f.write("ВЕРДИКТ: НАРУШЕНИЙ НЕ ВЫЯВЛЕНО.\n")
#                 f.write("Студент вел себя в пределах нормы.\n")
            
#             f.flush()
#             f.close()


# class ProctorEngineMediaPipe(BaseProctorEngine):
#     """
#     Метод 1: MediaPipe + solvePnP + blendshapes.
#     Точная детекция позы, речи и отсутствия лица.
#     """
    
#     YAW_THRESHOLD = 30.0       # Увеличено с 20.0
#     PITCH_THRESHOLD = 25.0     # Увеличено с 15.0
#     TIME_WARNING = 1.5
#     TIME_VIOLATION = 3.5
#     MOUTH_OPEN_THRESHOLD = 0.3
#     CALIBRATION_DURATION = 3.0
#     SMOOTH_WINDOW = 15         # Увеличено с 5
#     LIGHT_THRESHOLD = 40

#     def run(self):
#         base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
#         options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=2, output_face_blendshapes=True)
#         detector = vision.FaceLandmarker.create_from_options(options)
#         cap = cv2.VideoCapture(0)
        
#         if not cap.isOpened():
#             self.log_event("ОШИБКА: не удалось открыть камеру")
#             return

#         # --- Калибровка ---
#         self._run_calibration(cap, detector)

#         # --- Основной цикл ---
#         bad_pose_start_time = None
#         no_face_start_time = None
#         yaw_history = deque(maxlen=self.SMOOTH_WINDOW)
#         pitch_history = deque(maxlen=self.SMOOTH_WINDOW)
#         mouth_history = deque(maxlen=30)
#         last_mouth_state = False
#         last_logged_status = "NORMAL"
#         self.light_warning_logged = False

#         self.session_start_time = time.time()
#         self.last_frame_time = time.time()

#         try:
#             while self.running:
#                 success, image = cap.read()
#                 if not success:
#                     time.sleep(0.05)
#                     continue

#                 h, w, _ = image.shape
#                 rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#                 current_time = time.time()
#                 delta_time = current_time - self.last_frame_time
#                 self.last_frame_time = current_time

#                 # Детектор освещения
#                 gray_light = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#                 brightness = float(gray_light.mean())
#                 if brightness < self.LIGHT_THRESHOLD and not self.light_warning_logged:
#                     self.light_warning_logged = True
#                     self.log_event(f"ВНИМАНИЕ: ПЛОХОЕ ОСВЕЩЕНИЕ (яркость={brightness:.0f}). Включите свет!")
#                 if brightness >= self.LIGHT_THRESHOLD + 10:
#                     self.light_warning_logged = False

#                 # Детекция лиц
#                 mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
#                 detection_result = detector.detect(mp_image)

#                 status = "NORMAL"
#                 status_color = (0, 255, 0)
#                 is_talking = False
#                 jaw_open_value = 0.0
#                 yaw = pitch = yaw_dev = pitch_dev = 0.0

#                 num_faces = len(detection_result.face_landmarks) if detection_result.face_landmarks else 0

#                 if num_faces == 0:
#                     if no_face_start_time is None:
#                         no_face_start_time = current_time
#                     else:
#                         duration = current_time - no_face_start_time
#                         if duration > self.TIME_VIOLATION:
#                             status = "НАРУШЕНИЕ: ЛИЦО НЕ ОБНАРУЖЕНО"
#                             status_color = (0, 0, 255)
#                         elif duration > self.TIME_WARNING:
#                             status = "ВНИМАНИЕ: ЛИЦО НЕ ОБНАРУЖЕНО"
#                             status_color = (0, 165, 255)
#                     bad_pose_start_time = None
#                     yaw_history.clear()
#                     pitch_history.clear()
#                     mouth_history.clear()

#                 elif num_faces > 1:
#                     status = "НАРУШЕНИЕ: НЕСКОЛЬКО ЛИЦ"
#                     status_color = (0, 0, 255)
#                     no_face_start_time = None
#                     bad_pose_start_time = None

#                 else:
#                     no_face_start_time = None
#                     fl = detection_result.face_landmarks[0]
                    
#                     raw_pitch, raw_yaw, _ = get_head_pose(fl, w, h)
#                     yaw_history.append(raw_yaw)
#                     pitch_history.append(raw_pitch)
#                     yaw = sum(yaw_history) / len(yaw_history)
#                     pitch = sum(pitch_history) / len(pitch_history)
                    
#                     # Отклонение от калиброванного нуля
#                     yaw_dev = abs(yaw - self.zero_yaw)
#                     pitch_dev = abs(pitch - self.zero_pitch)

#                     for idx in LANDMARK_INDICES:
#                         x = int(fl[idx].x * w)
#                         y = int(fl[idx].y * h)
#                         cv2.circle(image, (x, y), 2, (0, 0, 255), -1)

#                     # Blendshape рта
#                     if detection_result.face_blendshapes:
#                         for shape in detection_result.face_blendshapes[0]:
#                             if shape.category_name == 'jawOpen':
#                                 jaw_open_value = shape.score
#                                 break

#                     # Детекция речи
#                     if not self.is_oral_mode:
#                         is_mouth_open = jaw_open_value > self.MOUTH_OPEN_THRESHOLD
#                         if is_mouth_open and not last_mouth_state:
#                             mouth_history.append(current_time)
#                         last_mouth_state = is_mouth_open
#                         while mouth_history and current_time - mouth_history[0] > 3.0:
#                             mouth_history.popleft()
#                         if len(mouth_history) >= 3:
#                             is_talking = True
#                     else:
#                         last_mouth_state = False
#                         mouth_history.clear()

#                     # Детекция отвлечения
#                     if yaw_dev > self.YAW_THRESHOLD or pitch_dev > self.PITCH_THRESHOLD:
#                         if bad_pose_start_time is None:
#                             bad_pose_start_time = current_time
#                         duration = current_time - bad_pose_start_time
#                         if duration > self.TIME_VIOLATION:
#                             status = "НАРУШЕНИЕ: ОТВЛЕЧЕНИЕ ВЗГЛЯДА"
#                             status_color = (0, 0, 255)
#                         elif duration > self.TIME_WARNING:
#                             status = "ВНИМАНИЕ: ОТВЛЕЧЕНИЕ ВЗГЛЯДА"
#                             status_color = (0, 165, 255)
#                     else:
#                         bad_pose_start_time = None

#                     if is_talking and status == "NORMAL":
#                         status = "ВНИМАНИЕ: ОБНАРУЖЕНА РЕЧЬ"
#                         status_color = (0, 165, 255)

#                 if status != "NORMAL":
#                     self.violation_time += delta_time

#                 if status != last_logged_status:
#                     if status != "NORMAL":
#                         self.log_event(status)
#                     elif last_logged_status != "NORMAL":
#                         self.log_event("НОРМА: Студент вернулся в нормальное положение")
#                     last_logged_status = status

#                 # Отрисовка оверлея
#                 cv2.rectangle(image, (0, 0), (w, 50), status_color, -1)
#                 cv2.putText(image, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
#                 if num_faces == 1:
#                     y_pos = 80
#                     lines = [
#                         f"Yaw: {int(yaw)} (откл: {yaw_dev:.1f})",
#                         f"Pitch: {int(pitch)} (откл: {pitch_dev:.1f})",
#                         f"Рот: {jaw_open_value:.2f}",
#                         f"Речь: {len(mouth_history)}/3" if not self.is_oral_mode else "РЕЖИМ: УСТНЫЙ"
#                     ]
#                     for line in lines:
#                         cv2.putText(image, line, (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
#                         y_pos += 25
                
#                 if brightness < self.LIGHT_THRESHOLD:
#                     cv2.rectangle(image, (0, h - 40), (w, h), (0, 165, 255), -1)
#                     cv2.putText(image, "ВКЛЮЧИТЕ СВЕТ!", (20, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

#                 try:
#                     self.frame_queue.put_nowait(image)
#                 except queue.Full:
#                     try:
#                         self.frame_queue.get_nowait()
#                         self.frame_queue.put_nowait(image)
#                     except queue.Empty:
#                         pass

#         finally:
#             cap.release()
#             self._finalize_log()

#     def _run_calibration(self, cap, detector):
#         self.log_event("КАЛИБРОВКА: смотрите прямо в камеру 3 секунды...")
#         calib_start = time.time()
#         buf_yaw, buf_pitch = [], []
        
#         while self.running and (time.time() - calib_start) < self.CALIBRATION_DURATION:
#             success, image = cap.read()
#             if not success: continue
            
#             h, w, _ = image.shape
#             rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#             res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            
#             if res.face_landmarks and len(res.face_landmarks) == 1:
#                 p, y, _ = get_head_pose(res.face_landmarks[0], w, h)
#                 buf_yaw.append(y)
#                 buf_pitch.append(p)
            
#             rem = max(0.0, self.CALIBRATION_DURATION - (time.time() - calib_start))
#             cv2.rectangle(image, (0, 0), (w, 80), (255, 165, 0), -1)
#             cv2.putText(image, f"КАЛИБРОВКА: ({rem:.1f}с)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
#             cv2.putText(image, f"Кадров: {len(buf_yaw)}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
#             try: self.frame_queue.put_nowait(image)
#             except queue.Full: pass
#             time.sleep(0.03)

#         if len(buf_yaw) >= 10:
#             self.zero_yaw = sum(buf_yaw) / len(buf_yaw)
#             self.zero_pitch = sum(buf_pitch) / len(buf_pitch)
#             self.log_event(f"КАЛИБРОВКА ЗАВЕРШЕНА: yaw={self.zero_yaw:.1f}, pitch={self.zero_pitch:.1f}")
#         else:
#             self.zero_yaw = 0.0
#             self.zero_pitch = -85.0
#             self.log_event("КАЛИБРОВКА ПРЕРВАНА: использован дефолтный ноль")


# class ProctorEngineColor(BaseProctorEngine):
#     """
#     Метод 2: Ручная цветовая сегментация (dip_manual).
#     Без нейросетей. Детектирует наличие лица и его смещение.
#     """
    
#     MANUAL_EVERY = 5
#     MANUAL_MIN_AREA = 0.02
#     SHIFT_THRESHOLD_X = 0.15
#     SHIFT_THRESHOLD_Y = 0.15
#     CALIBRATION_DURATION = 3.0
#     TIME_WARNING = 1.5
#     TIME_VIOLATION = 3.5
#     LIGHT_THRESHOLD = 40

#     def run(self):
#         cap = cv2.VideoCapture(0)
#         if not cap.isOpened():
#             self.log_event("ОШИБКА: не удалось открыть камеру")
#             return

#         # --- Калибровка ---
#         self._run_calibration(cap)

#         # --- Основной цикл ---
#         no_face_start_time = None
#         bad_pose_start_time = None
#         last_logged_status = "NORMAL"
#         self.light_warning_logged = False
#         self.manual_counter = 0

#         self.session_start_time = time.time()
#         self.last_frame_time = time.time()

#         try:
#             while self.running:
#                 success, image = cap.read()
#                 if not success:
#                     time.sleep(0.05)
#                     continue

#                 h, w, _ = image.shape
#                 rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#                 current_time = time.time()
#                 delta_time = current_time - self.last_frame_time
#                 self.last_frame_time = current_time

#                 # Детектор освещения
#                 gray_light = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#                 brightness = float(gray_light.mean())
#                 if brightness < self.LIGHT_THRESHOLD and not self.light_warning_logged:
#                     self.light_warning_logged = True
#                     self.log_event(f"ВНИМАНИЕ: ПЛОХОЕ ОСВЕЩЕНИЕ (яркость={brightness:.0f}). Включите свет!")
#                 if brightness >= self.LIGHT_THRESHOLD + 10:
#                     self.light_warning_logged = False

#                 status = "NORMAL"
#                 status_color = (0, 255, 0)
#                 ratio, center, bbox = 0.0, None, None
#                 nx, ny, dx, dy = 0.0, 0.0, 0.0, 0.0

#                 self.manual_counter += 1
#                 if self.manual_counter % self.MANUAL_EVERY == 0:
#                     small = dip.downscale_manual(rgb_image, 4)
#                     ratio, center, bbox = dip.analyze_face_presence(small)
#                     hs, ws = small.shape[:2]

#                     if ratio < self.MANUAL_MIN_AREA or center is None:
#                         if no_face_start_time is None:
#                             no_face_start_time = current_time
#                         else:
#                             duration = current_time - no_face_start_time
#                             if duration > self.TIME_VIOLATION:
#                                 status = "НАРУШЕНИЕ: ЛИЦО НЕ ОБНАРУЖЕНО"
#                                 status_color = (0, 0, 255)
#                             elif duration > self.TIME_WARNING:
#                                 status = "ВНИМАНИЕ: ЛИЦО НЕ ОБНАРУЖЕНО"
#                                 status_color = (0, 165, 255)
#                         bad_pose_start_time = None
#                     else:
#                         no_face_start_time = None
#                         nx, ny = center[0] / ws, center[1] / hs
#                         dx = abs(nx - self.zero_cx)
#                         dy = abs(ny - self.zero_cy)

#                         if dx > self.SHIFT_THRESHOLD_X or dy > self.SHIFT_THRESHOLD_Y:
#                             if bad_pose_start_time is None:
#                                 bad_pose_start_time = current_time
#                             duration = current_time - bad_pose_start_time
#                             if duration > self.TIME_VIOLATION:
#                                 status = "НАРУШЕНИЕ: ОТВЛЕЧЕНИЕ ВЗГЛЯДА"
#                                 status_color = (0, 0, 255)
#                             elif duration > self.TIME_WARNING:
#                                 status = "ВНИМАНИЕ: ОТВЛЕЧЕНИЕ ВЗГЛЯДА"
#                                 status_color = (0, 165, 255)
#                         else:
#                             bad_pose_start_time = None

#                 if status != "NORMAL":
#                     self.violation_time += delta_time

#                 if status != last_logged_status:
#                     if status != "NORMAL":
#                         self.log_event(status)
#                     elif last_logged_status != "NORMAL":
#                         self.log_event("НОРМА: Студент вернулся в нормальное положение")
#                     last_logged_status = status

#                 # Отрисовка
#                 if bbox is not None:
#                     x0 = int(bbox[0] * w / ws)
#                     y0 = int(bbox[1] * h / hs)
#                     x1 = int(bbox[2] * w / ws)
#                     y1 = int(bbox[3] * h / hs)
#                     cv2.rectangle(image, (x0, y0), (x1, y1), (255, 0, 255), 2)

#                 cv2.rectangle(image, (0, 0), (w, 50), status_color, -1)
#                 cv2.putText(image, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

#                 y_pos = 80
#                 cv2.putText(image, f"Площадь кожи: {ratio:.3f}", (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
#                 y_pos += 25
#                 if center is not None:
#                     cv2.putText(image, f"Центр: ({nx:.2f}, {ny:.2f})", (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
#                     y_pos += 25
#                     cv2.putText(image, f"Отклонение: ({dx:.2f}, {dy:.2f})", (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
                
#                 if brightness < self.LIGHT_THRESHOLD:
#                     cv2.rectangle(image, (0, h - 40), (w, h), (0, 165, 255), -1)
#                     cv2.putText(image, "ВКЛЮЧИТЕ СВЕТ!", (20, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

#                 try:
#                     self.frame_queue.put_nowait(image)
#                 except queue.Full:
#                     try:
#                         self.frame_queue.get_nowait()
#                         self.frame_queue.put_nowait(image)
#                     except queue.Empty:
#                         pass

#         finally:
#             cap.release()
#             self._finalize_log()

#     def _run_calibration(self, cap):
#         self.log_event("КАЛИБРОВКА: смотрите прямо в камеру 3 секунды...")
#         calib_start = time.time()
#         buf_cx, buf_cy = [], []
        
#         while self.running and (time.time() - calib_start) < self.CALIBRATION_DURATION:
#             success, image = cap.read()
#             if not success: continue
            
#             h, w, _ = image.shape
#             rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#             small = dip.downscale_manual(rgb, 4)
#             ratio, center, _ = dip.analyze_face_presence(small)
            
#             if center is not None and ratio > self.MANUAL_MIN_AREA:
#                 hs, ws = small.shape[:2]
#                 buf_cx.append(center[0] / ws)
#                 buf_cy.append(center[1] / hs)
            
#             rem = max(0.0, self.CALIBRATION_DURATION - (time.time() - calib_start))
#             cv2.rectangle(image, (0, 0), (w, 80), (255, 165, 0), -1)
#             cv2.putText(image, f"КАЛИБРОВКА: ({rem:.1f}с)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
#             cv2.putText(image, f"Кадров: {len(buf_cx)}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
#             try: self.frame_queue.put_nowait(image)
#             except queue.Full: pass
#             time.sleep(0.03)

#         if len(buf_cx) >= 10:
#             self.zero_cx = sum(buf_cx) / len(buf_cx)
#             self.zero_cy = sum(buf_cy) / len(buf_cy)
#             self.log_event(f"КАЛИБРОВКА ЗАВЕРШЕНА: центр=({self.zero_cx:.2f}, {self.zero_cy:.2f})")
#         else:
#             self.zero_cx = 0.5
#             self.zero_cy = 0.5
#             self.log_event("КАЛИБРОВКА ПРЕРВАНА: использован дефолтный центр (0.5, 0.5)")

# # """
# # Ядро системы прокторинга. Содержит два независимых движка:
# # 1. ProctorEngineMediaPipe - детекция через нейросеть + solvePnP + blendshapes.
# # 2. ProctorEngineColor     - детекция через ручную цветовую сегментацию (dip_manual).

# # Оба движка поддерживают калибровку "прямого взгляда" и запись итогового вердикта в лог.
# # """

# # import cv2
# # import mediapipe as mp
# # from mediapipe.tasks import python
# # from mediapipe.tasks.python import vision
# # import numpy as np
# # import time
# # from collections import deque
# # import threading
# # import queue
# # import os
# # from datetime import datetime

# # # Импорт ручного алгоритма ЦОИ (тема курсовой)
# # import dip_manual as dip


# # # ---------------------------------------------------------------------------
# # # Общие константы модели головы для MediaPipe
# # # ---------------------------------------------------------------------------
# # MODEL_POINTS = np.array([
# #     (0.0, 0.0, 0.0),          # кончик носа
# #     (0.0, -330.0, -65.0),     # подбородок
# #     (-225.0, 170.0, -135.0),  # левый угол глаза
# #     (225.0, 170.0, -135.0),   # правый угол глаза
# #     (-150.0, -150.0, -125.0), # левый угол рта
# #     (150.0, -150.0, -125.0),  # правый угол рта
# # ], dtype=np.float64)

# # LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]


# # def get_head_pose(face_landmarks, w, h):
# #     """Вычисляет углы поворота головы (pitch, yaw, roll) методом PnP."""
# #     image_points = np.array([
# #         (face_landmarks[i].x * w, face_landmarks[i].y * h)
# #         for i in LANDMARK_INDICES
# #     ], dtype=np.float64)

# #     focal_length = float(w)
# #     center = (w / 2.0, h / 2.0)
# #     camera_matrix = np.array([
# #         [focal_length, 0, center[0]],
# #         [0, focal_length, center[1]],
# #         [0, 0, 1]
# #     ], dtype=np.float64)
# #     dist_coeffs = np.zeros((4, 1))

# #     success, rotation_vector, translation_vector = cv2.solvePnP(
# #         MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
# #         flags=cv2.SOLVEPNP_ITERATIVE
# #     )
# #     if not success:
# #         return 0.0, 0.0, 0.0

# #     rmat, _ = cv2.Rodrigues(rotation_vector)
# #     proj_matrix = np.hstack((rmat, translation_vector))
# #     _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
# #     pitch, yaw, roll = euler_angles.flatten()

# #     # Нормализация в [-90, 90]
# #     pitch = pitch - 180 if pitch > 90 else pitch
# #     yaw = yaw - 180 if yaw > 90 else yaw
# #     return float(pitch), float(yaw), float(roll)


# # class BaseProctorEngine(threading.Thread):
# #     """Базовый класс для общих функций логирования и финализации."""

# #     def __init__(self, student_name, frame_queue, log_queue):
# #         super().__init__(daemon=True)
# #         self.student_name = student_name
# #         self.frame_queue = frame_queue
# #         self.log_queue = log_queue
# #         self.running = True
# #         self.is_oral_mode = False
        
# #         self.session_start_time = time.time()
# #         self.violation_time = 0.0
# #         self.last_frame_time = time.time()

# #         # Подготовка файла логов
# #         if not os.path.exists("logs"):
# #             os.makedirs("logs")
# #         timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
# #         safe_name = "".join(c for c in student_name if c.isalpha() or c.isdigit() or c == ' ').rstrip().replace(' ', '_')
# #         self.log_filename = f"logs/{safe_name}_{timestamp}.txt"
# #         self._log_file = open(self.log_filename, "w", encoding="utf-8")
# #         self._write_header()

# #     def _write_header(self):
# #         self._log_file.write(
# #             f"=== СЕССИЯ ПРОКТОРИНГА ===\n"
# #             f"Студент: {self.student_name}\n"
# #             f"Начало сессии: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
# #             f"===========================\n\n"
# #         )
# #         self._log_file.flush()

# #     def stop(self):
# #         self.running = False

# #     def set_exam_mode(self, is_oral):
# #         self.is_oral_mode = is_oral
# #         mode_text = "Устный (речь разрешена)" if is_oral else "Письменный (речь запрещена)"
# #         self.log_event(f"СМЕНА РЕЖИМА: {mode_text}")

# #     def log_event(self, event_type):
# #         current_time = datetime.now().strftime("%H:%M:%S")
# #         log_msg = f"[{current_time}] {event_type}"
# #         try:
# #             self.log_queue.put_nowait(log_msg)
# #         except queue.Full:
# #             pass
# #         if self._log_file and not self._log_file.closed:
# #             self._log_file.write(log_msg + "\n")
# #             self._log_file.flush()

# #     def _finalize_log(self):
# #         """Записывает итоговую статистику и вердикт. Вызывается в finally."""
# #         total = time.time() - self.session_start_time
# #         percent = (self.violation_time / total * 100) if total > 0 else 0.0

# #         if self._log_file and not self._log_file.closed:
# #             f = self._log_file
# #             f.write(f"\n===========================\n")
# #             f.write(f"Конец сессии: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
# #             f.write(f"Общее время сессии: {total:.2f} сек.\n")
# #             f.write(f"Время с нарушениями: {self.violation_time:.2f} сек.\n")
# #             f.write(f"Процент нарушений: {percent:.1f}%\n\n")
# #             f.write("=== ИТОГОВЫЙ ВЕРДИКТ ===\n")
            
# #             if percent > 35.0:
# #                 f.write("ВЕРДИКТ: КРИТИЧЕСКИЕ НАРУШЕНИЯ!\n")
# #                 f.write("Студент вел себя крайне подозрительно. Требуется вмешательство преподавателя.\n")
# #             elif percent > 20.0:
# #                 f.write("ВЕРДИКТ: ПОДОЗРИТЕЛЬНОЕ ПОВЕДЕНИЕ.\n")
# #                 f.write("Рекомендуется обратить внимание на записи с нарушениями.\n")
# #             else:
# #                 f.write("ВЕРДИКТ: НАРУШЕНИЙ НЕ ВЫЯВЛЕНО.\n")
# #                 f.write("Студент вел себя в пределах нормы.\n")
            
# #             f.flush()
# #             f.close()


# # class ProctorEngineMediaPipe(BaseProctorEngine):
# #     """
# #     Метод 1: MediaPipe + solvePnP + blendshapes.
# #     Точная детекция позы, речи и отсутствия лица.
# #     """
    
# #     YAW_THRESHOLD = 30.0
# #     PITCH_THRESHOLD = 25.0
# #     TIME_WARNING = 1.5
# #     TIME_VIOLATION = 3.5
# #     MOUTH_OPEN_THRESHOLD = 0.3
# #     CALIBRATION_DURATION = 3.0
# #     SMOOTH_WINDOW = 15
# #     LIGHT_THRESHOLD = 40

# #     def run(self):
# #         base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
# #         options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=2, output_face_blendshapes=True)
# #         detector = vision.FaceLandmarker.create_from_options(options)
# #         cap = cv2.VideoCapture(0)
        
# #         if not cap.isOpened():
# #             self.log_event("ОШИБКА: не удалось открыть камеру")
# #             return

# #         # --- Калибровка ---
# #         self._run_calibration(cap, detector)

# #         # --- Основной цикл ---
# #         bad_pose_start_time = None
# #         no_face_start_time = None
# #         yaw_history = deque(maxlen=self.SMOOTH_WINDOW)
# #         pitch_history = deque(maxlen=self.SMOOTH_WINDOW)
# #         mouth_history = deque(maxlen=30)
# #         last_mouth_state = False
# #         last_logged_status = "NORMAL"
# #         self.light_warning_logged = False

# #         self.session_start_time = time.time()
# #         self.last_frame_time = time.time()

# #         try:
# #             while self.running:
# #                 success, image = cap.read()
# #                 if not success:
# #                     time.sleep(0.05)
# #                     continue

# #                 h, w, _ = image.shape
# #                 rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# #                 current_time = time.time()
# #                 delta_time = current_time - self.last_frame_time
# #                 self.last_frame_time = current_time

# #                 # Детектор освещения
# #                 gray_light = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
# #                 brightness = float(gray_light.mean())
# #                 if brightness < self.LIGHT_THRESHOLD and not self.light_warning_logged:
# #                     self.light_warning_logged = True
# #                     self.log_event(f"ВНИМАНИЕ: ПЛОХОЕ ОСВЕЩЕНИЕ (яркость={brightness:.0f}). Включите свет!")
# #                 if brightness >= self.LIGHT_THRESHOLD + 10:
# #                     self.light_warning_logged = False

# #                 # Детекция лиц
# #                 mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
# #                 detection_result = detector.detect(mp_image)

# #                 status = "NORMAL"
# #                 status_color = (0, 255, 0)
# #                 is_talking = False
# #                 jaw_open_value = 0.0
# #                 yaw = pitch = yaw_dev = pitch_dev = 0.0

# #                 num_faces = len(detection_result.face_landmarks) if detection_result.face_landmarks else 0

# #                 if num_faces == 0:
# #                     if no_face_start_time is None:
# #                         no_face_start_time = current_time
# #                     else:
# #                         duration = current_time - no_face_start_time
# #                         if duration > self.TIME_VIOLATION:
# #                             status = "НАРУШЕНИЕ: ЛИЦО НЕ ОБНАРУЖЕНО"
# #                             status_color = (0, 0, 255)
# #                         elif duration > self.TIME_WARNING:
# #                             status = "ВНИМАНИЕ: ЛИЦО НЕ ОБНАРУЖЕНО"
# #                             status_color = (0, 165, 255)
# #                     bad_pose_start_time = None
# #                     yaw_history.clear()
# #                     pitch_history.clear()
# #                     mouth_history.clear()

# #                 elif num_faces > 1:
# #                     status = "НАРУШЕНИЕ: НЕСКОЛЬКО ЛИЦ"
# #                     status_color = (0, 0, 255)
# #                     no_face_start_time = None
# #                     bad_pose_start_time = None

# #                 else:
# #                     no_face_start_time = None
# #                     fl = detection_result.face_landmarks[0]
                    
# #                     raw_pitch, raw_yaw, _ = get_head_pose(fl, w, h)
# #                     yaw_history.append(raw_yaw)
# #                     pitch_history.append(raw_pitch)
# #                     yaw = sum(yaw_history) / len(yaw_history)
# #                     pitch = sum(pitch_history) / len(pitch_history)
                    
# #                     yaw_dev = abs(yaw - self.zero_yaw)
# #                     pitch_dev = abs(pitch - self.zero_pitch)

# #                     for idx in LANDMARK_INDICES:
# #                         x = int(fl[idx].x * w)
# #                         y = int(fl[idx].y * h)
# #                         cv2.circle(image, (x, y), 2, (0, 0, 255), -1)

# #                     # Blendshape рта
# #                     if detection_result.face_blendshapes:
# #                         for shape in detection_result.face_blendshapes[0]:
# #                             if shape.category_name == 'jawOpen':
# #                                 jaw_open_value = shape.score
# #                                 break

# #                     # Детекция речи
# #                     if not self.is_oral_mode:
# #                         is_mouth_open = jaw_open_value > self.MOUTH_OPEN_THRESHOLD
# #                         if is_mouth_open and not last_mouth_state:
# #                             mouth_history.append(current_time)
# #                         last_mouth_state = is_mouth_open
# #                         while mouth_history and current_time - mouth_history[0] > 3.0:
# #                             mouth_history.popleft()
# #                         if len(mouth_history) >= 3:
# #                             is_talking = True
# #                     else:
# #                         last_mouth_state = False
# #                         mouth_history.clear()

# #                     # Детекция отвлечения
# #                     if yaw_dev > self.YAW_THRESHOLD or pitch_dev > self.PITCH_THRESHOLD:
# #                         if bad_pose_start_time is None:
# #                             bad_pose_start_time = current_time
# #                         duration = current_time - bad_pose_start_time
# #                         if duration > self.TIME_VIOLATION:
# #                             status = "НАРУШЕНИЕ: ОТВЛЕЧЕНИЕ ВЗГЛЯДА"
# #                             status_color = (0, 0, 255)
# #                         elif duration > self.TIME_WARNING:
# #                             status = "ВНИМАНИЕ: ОТВЛЕЧЕНИЕ ВЗГЛЯДА"
# #                             status_color = (0, 165, 255)
# #                     else:
# #                         bad_pose_start_time = None

# #                     if is_talking and status == "NORMAL":
# #                         status = "ВНИМАНИЕ: ОБНАРУЖЕНА РЕЧЬ"
# #                         status_color = (0, 165, 255)

# #                 if status != "NORMAL":
# #                     self.violation_time += delta_time

# #                 if status != last_logged_status:
# #                     if status != "NORMAL":
# #                         self.log_event(status)
# #                     elif last_logged_status != "NORMAL":
# #                         self.log_event("НОРМА: Студент вернулся в нормальное положение")
# #                     last_logged_status = status

# #                 # Отрисовка оверлея
# #                 cv2.rectangle(image, (0, 0), (w, 50), status_color, -1)
# #                 cv2.putText(image, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
# #                 if num_faces == 1:
# #                     y_pos = 80
# #                     lines = [
# #                         f"Yaw: {int(yaw)} (откл: {yaw_dev:.1f})",
# #                         f"Pitch: {int(pitch)} (откл: {pitch_dev:.1f})",
# #                         f"Рот: {jaw_open_value:.2f}",
# #                         f"Речь: {len(mouth_history)}/3" if not self.is_oral_mode else "РЕЖИМ: УСТНЫЙ"
# #                     ]
# #                     for line in lines:
# #                         cv2.putText(image, line, (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
# #                         y_pos += 25
                
# #                 if brightness < self.LIGHT_THRESHOLD:
# #                     cv2.rectangle(image, (0, h - 40), (w, h), (0, 165, 255), -1)
# #                     cv2.putText(image, "ВКЛЮЧИТЕ СВЕТ!", (20, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

# #                 try:
# #                     self.frame_queue.put_nowait(image)
# #                 except queue.Full:
# #                     try:
# #                         self.frame_queue.get_nowait()
# #                         self.frame_queue.put_nowait(image)
# #                     except queue.Empty:
# #                         pass

# #         finally:
# #             cap.release()
# #             self._finalize_log()

# #     def _run_calibration(self, cap, detector):
# #         self.log_event("КАЛИБРОВКА: смотрите прямо в камеру 3 секунды...")
# #         calib_start = time.time()
# #         buf_yaw, buf_pitch = [], []
        
# #         while self.running and (time.time() - calib_start) < self.CALIBRATION_DURATION:
# #             success, image = cap.read()
# #             if not success: continue
            
# #             h, w, _ = image.shape
# #             rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# #             res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            
# #             if res.face_landmarks and len(res.face_landmarks) == 1:
# #                 p, y, _ = get_head_pose(res.face_landmarks[0], w, h)
# #                 buf_yaw.append(y)
# #                 buf_pitch.append(p)
            
# #             rem = max(0.0, self.CALIBRATION_DURATION - (time.time() - calib_start))
# #             cv2.rectangle(image, (0, 0), (w, 80), (255, 165, 0), -1)
# #             cv2.putText(image, f"КАЛИБРОВКА: ({rem:.1f}с)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
# #             cv2.putText(image, f"Кадров: {len(buf_yaw)}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
# #             try: self.frame_queue.put_nowait(image)
# #             except queue.Full: pass
# #             time.sleep(0.03)

# #         if len(buf_yaw) >= 10:
# #             self.zero_yaw = sum(buf_yaw) / len(buf_yaw)
# #             self.zero_pitch = sum(buf_pitch) / len(buf_pitch)
# #             self.log_event(f"КАЛИБРОВКА ЗАВЕРШЕНА: yaw={self.zero_yaw:.1f}, pitch={self.zero_pitch:.1f}")
# #         else:
# #             self.zero_yaw = 0.0
# #             self.zero_pitch = -85.0
# #             self.log_event("КАЛИБРОВКА ПРЕРВАНА: использован дефолтный ноль")


# # class ProctorEngineColor(BaseProctorEngine):
# #     """
# #     Метод 2: Ручная цветовая сегментация (dip_manual).
# #     Без нейросетей. Детектирует наличие лица и его смещение.
# #     """
    
# #     MANUAL_EVERY = 5
# #     MANUAL_MIN_AREA = 0.02
# #     SHIFT_THRESHOLD_X = 0.15
# #     SHIFT_THRESHOLD_Y = 0.15
# #     CALIBRATION_DURATION = 3.0
# #     TIME_WARNING = 1.5
# #     TIME_VIOLATION = 3.5
# #     LIGHT_THRESHOLD = 40

# #     def run(self):
# #         cap = cv2.VideoCapture(0)
# #         if not cap.isOpened():
# #             self.log_event("ОШИБКА: не удалось открыть камеру")
# #             return

# #         # --- Калибровка ---
# #         self._run_calibration(cap)

# #         # --- Основной цикл ---
# #         no_face_start_time = None
# #         bad_pose_start_time = None
# #         last_logged_status = "NORMAL"
# #         self.light_warning_logged = False
# #         self.manual_counter = 0

# #         self.session_start_time = time.time()
# #         self.last_frame_time = time.time()

# #         try:
# #             while self.running:
# #                 success, image = cap.read()
# #                 if not success:
# #                     time.sleep(0.05)
# #                     continue

# #                 h, w, _ = image.shape
# #                 rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# #                 current_time = time.time()
# #                 delta_time = current_time - self.last_frame_time
# #                 self.last_frame_time = current_time

# #                 # Детектор освещения
# #                 gray_light = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
# #                 brightness = float(gray_light.mean())
# #                 if brightness < self.LIGHT_THRESHOLD and not self.light_warning_logged:
# #                     self.light_warning_logged = True
# #                     self.log_event(f"ВНИМАНИЕ: ПЛОХОЕ ОСВЕЩЕНИЕ (яркость={brightness:.0f}). Включите свет!")
# #                 if brightness >= self.LIGHT_THRESHOLD + 10:
# #                     self.light_warning_logged = False

# #                 status = "NORMAL"
# #                 status_color = (0, 255, 0)
# #                 ratio, center, bbox = 0.0, None, None
# #                 nx, ny, dx, dy = 0.0, 0.0, 0.0, 0.0

# #                 self.manual_counter += 1
# #                 if self.manual_counter % self.MANUAL_EVERY == 0:
# #                     small = dip.downscale_manual(rgb_image, 4)
# #                     ratio, center, bbox = dip.analyze_face_presence(small)
# #                     hs, ws = small.shape[:2]

# #                     if ratio < self.MANUAL_MIN_AREA or center is None:
# #                         if no_face_start_time is None:
# #                             no_face_start_time = current_time
# #                         else:
# #                             duration = current_time - no_face_start_time
# #                             if duration > self.TIME_VIOLATION:
# #                                 status = "НАРУШЕНИЕ: ЛИЦО НЕ ОБНАРУЖЕНО"
# #                                 status_color = (0, 0, 255)
# #                             elif duration > self.TIME_WARNING:
# #                                 status = "ВНИМАНИЕ: ЛИЦО НЕ ОБНАРУЖЕНО"
# #                                 status_color = (0, 165, 255)
# #                         bad_pose_start_time = None
# #                     else:
# #                         no_face_start_time = None
# #                         nx, ny = center[0] / ws, center[1] / hs
# #                         dx = abs(nx - self.zero_cx)
# #                         dy = abs(ny - self.zero_cy)

# #                         if dx > self.SHIFT_THRESHOLD_X or dy > self.SHIFT_THRESHOLD_Y:
# #                             if bad_pose_start_time is None:
# #                                 bad_pose_start_time = current_time
# #                             duration = current_time - bad_pose_start_time
# #                             if duration > self.TIME_VIOLATION:
# #                                 status = "НАРУШЕНИЕ: ОТВЛЕЧЕНИЕ ВЗГЛЯДА"
# #                                 status_color = (0, 0, 255)
# #                             elif duration > self.TIME_WARNING:
# #                                 status = "ВНИМАНИЕ: ОТВЛЕЧЕНИЕ ВЗГЛЯДА"
# #                                 status_color = (0, 165, 255)
# #                         else:
# #                             bad_pose_start_time = None

# #                 if status != "NORMAL":
# #                     self.violation_time += delta_time

# #                 if status != last_logged_status:
# #                     if status != "NORMAL":
# #                         self.log_event(status)
# #                     elif last_logged_status != "NORMAL":
# #                         self.log_event("НОРМА: Студент вернулся в нормальное положение")
# #                     last_logged_status = status

# #                 # Отрисовка
# #                 if bbox is not None:
# #                     x0 = int(bbox[0] * w / ws)
# #                     y0 = int(bbox[1] * h / hs)
# #                     x1 = int(bbox[2] * w / ws)
# #                     y1 = int(bbox[3] * h / hs)
# #                     cv2.rectangle(image, (x0, y0), (x1, y1), (255, 0, 255), 2)

# #                 cv2.rectangle(image, (0, 0), (w, 50), status_color, -1)
# #                 cv2.putText(image, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

# #                 y_pos = 80
# #                 cv2.putText(image, f"Площадь кожи: {ratio:.3f}", (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
# #                 y_pos += 25
# #                 if center is not None:
# #                     cv2.putText(image, f"Центр: ({nx:.2f}, {ny:.2f})", (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
# #                     y_pos += 25
# #                     cv2.putText(image, f"Отклонение: ({dx:.2f}, {dy:.2f})", (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
                
# #                 if brightness < self.LIGHT_THRESHOLD:
# #                     cv2.rectangle(image, (0, h - 40), (w, h), (0, 165, 255), -1)
# #                     cv2.putText(image, "ВКЛЮЧИТЕ СВЕТ!", (20, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

# #                 try:
# #                     self.frame_queue.put_nowait(image)
# #                 except queue.Full:
# #                     try:
# #                         self.frame_queue.get_nowait()
# #                         self.frame_queue.put_nowait(image)
# #                     except queue.Empty:
# #                         pass

# #         finally:
# #             cap.release()
# #             self._finalize_log()

# #     def _run_calibration(self, cap):
# #         self.log_event("КАЛИБРОВКА: смотрите прямо в камеру 3 секунды...")
# #         calib_start = time.time()
# #         buf_cx, buf_cy = [], []
        
# #         while self.running and (time.time() - calib_start) < self.CALIBRATION_DURATION:
# #             success, image = cap.read()
# #             if not success: continue
            
# #             h, w, _ = image.shape
# #             rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# #             small = dip.downscale_manual(rgb, 4)
# #             ratio, center, _ = dip.analyze_face_presence(small)
            
# #             if center is not None and ratio > self.MANUAL_MIN_AREA:
# #                 hs, ws = small.shape[:2]
# #                 buf_cx.append(center[0] / ws)
# #                 buf_cy.append(center[1] / hs)
            
# #             rem = max(0.0, self.CALIBRATION_DURATION - (time.time() - calib_start))
# #             cv2.rectangle(image, (0, 0), (w, 80), (255, 165, 0), -1)
# #             cv2.putText(image, f"КАЛИБРОВКА: ({rem:.1f}с)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
# #             cv2.putText(image, f"Кадров: {len(buf_cx)}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
# #             try: self.frame_queue.put_nowait(image)
# #             except queue.Full: pass
# #             time.sleep(0.03)

# #         if len(buf_cx) >= 10:
# #             self.zero_cx = sum(buf_cx) / len(buf_cx)
# #             self.zero_cy = sum(buf_cy) / len(buf_cy)
# #             self.log_event(f"КАЛИБРОВКА ЗАВЕРШЕНА: центр=({self.zero_cx:.2f}, {self.zero_cy:.2f})")
# #         else:
# #             self.zero_cx = 0.5
# #             self.zero_cy = 0.5
# #             self.log_event("КАЛИБРОВКА ПРЕРВАНА: использован дефолтный центр (0.5, 0.5)")

