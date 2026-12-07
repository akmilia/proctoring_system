"""
Модуль графического интерфейса системы прокторинга.

Содержит два окна:
- LoginWindow: ввод ФИО студента перед началом сессии.
- MainWindow:  основное окно с видеопотоком, журналом событий и
               управлением режимом экзамена.

Используется ttk с темой 'clam' для современного вида (без "пиксельности"
Windows XP). Шрифт — Segoe UI (стандарт Windows 10/11).
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
from PIL import Image, ImageTk
import queue
import cv2
from proctor_core import ProctorEngine

class LoginWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("Авторизация - Система Прокторинга")
        self.root.geometry("450x300")
        self.root.resizable(False, False)
        self.root.configure(bg="#f5f5f5")
        
        self._setup_styles()
        self._build_ui()

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TFrame', background='#f5f5f5')
        style.configure('TLabel', background='#f5f5f5', font=('Segoe UI', 12))
        style.configure('Title.TLabel', font=('Segoe UI', 18, 'bold'), background='#f5f5f5')
        style.configure('TButton', font=('Segoe UI', 12), padding=10)
        style.configure('Green.TButton', font=('Segoe UI', 12, 'bold'), padding=10, 
                       background='#4CAF50', foreground='white')
        style.map('Green.TButton', background=[('active', '#45a049')])

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack(fill=tk.BOTH, expand=True) 
        ttk.Label(main_frame, text="Вход в систему", style='Title.TLabel').pack(pady=30)
        ttk.Label(main_frame, text="Введите ФИО студента:").pack(pady=5)
                 
                 
        ttk.Label(main_frame, text="Выберите метод прокторинга:").pack(pady=10)
        
        self.method_var = tk.StringVar(value="mediapipe")
        ttk.Radiobutton(main_frame, text="MediaPipe (точный, с нейросетью)", 
                       variable=self.method_var, value="mediapipe").pack(anchor=tk.W)
        ttk.Radiobutton(main_frame, text="Цветовая сегментация (быстрый, без нейросети)", 
                       variable=self.method_var, value="color").pack(anchor=tk.W) 
        
        self.name_entry = ttk.Entry(main_frame, width=40, font=('Segoe UI', 11))
        self.name_entry.pack(pady=10)
        self.name_entry.focus_set()
        self.name_entry.bind('<Return>', lambda e: self.start_session())
        
        ttk.Button(main_frame, text="Начать сессию", style='Green.TButton', 
                  command=self.start_session).pack(pady=20) 
        
    def start_session(self):
        name = self.name_entry.get().strip()
        method = self.method_var.get()
        if not name:
            messagebox.showerror("Ошибка", "Пожалуйста, введите ФИО!")
            return
        self.root.destroy()
        main_root = tk.Tk()
        MainWindow(main_root, name, method)  # <-- передаём метод
        main_root.mainloop()




class MainWindow:
    def __init__(self, root, student_name):
        self.root = root
        self.root.title(f"Прокторинг - {student_name}")
        self.root.geometry("1000x650")
        self.root.configure(bg="#f5f5f5")
        
        self.frame_queue = queue.Queue(maxsize=2)
        self.log_queue = queue.Queue(maxsize=200)
        if method == "mediapipe":
            self.engine = ProctorEngineMediaPipe(student_name, self.frame_queue, self.log_queue)
        else:
            self.engine = ProctorEngineColor(student_name, self.frame_queue, self.log_queue)
        self.engine.start()
        
        self._setup_styles()
        self._build_ui()
        self._schedule_update()

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TFrame', background='#f5f5f5')
        style.configure('TLabel', background='#f5f5f5', font=('Segoe UI', 11))
        style.configure('Red.TButton', font=('Segoe UI', 12, 'bold'), padding=10,
                       background='#f44336', foreground='white')
        style.map('Red.TButton', 
                 background=[('active', '#d32f2f')],
                 foreground=[('active', 'white')])
        style.configure('TCheckbutton', background='#f5f5f5', font=('Segoe UI', 11))

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Левая часть: видео + индикатор загрузки
        video_frame = ttk.Frame(main_frame)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Индикатор загрузки (показывается пока нет кадров)
        self.loading_label = tk.Label(video_frame, text="⏳ Загрузка модели и инициализация камеры...\nПожалуйста, подождите 5-15 секунд", 
                                      bg="#2c2c2c", fg="white", font=('Segoe UI', 14),
                                      justify=tk.CENTER)
        self.loading_label.pack(fill=tk.BOTH, expand=True)
        
        # Видео (скрыто до первого кадра)
        self.video_label = tk.Label(video_frame, bg="black")
        # Не pack'уем сразу
        
        # Правая панель
        right_frame = ttk.Frame(main_frame, width=320)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y)
        right_frame.pack_propagate(False)
        
        ttk.Label(right_frame, text="Журнал событий:", font=('Segoe UI', 12, 'bold')).pack(anchor=tk.W, pady=(0, 5))
        
        self.log_text = scrolledtext.ScrolledText(right_frame, width=38, height=28,
                                                  font=('Segoe UI', 9), bd=1, relief=tk.SUNKEN)
        self.log_text.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        self.log_text.config(state=tk.DISABLED)
        
        self.oral_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(right_frame, text="Режим устного экзамена", 
                       variable=self.oral_var, command=self._toggle_mode).pack(anchor=tk.W, pady=5)
        
        ttk.Button(right_frame, text="Завершить сессию", style='Red.TButton',
                  command=self._stop_session).pack(fill=tk.X, pady=10)

    def _toggle_mode(self):
        self.engine.set_exam_mode(self.oral_var.get())

    def _schedule_update(self):
        self._update_gui()
        self.root.after(100, self._schedule_update)  # Увеличил с 15 до 100 мс

    def _update_gui(self):
        # Видео
        frame = None
        try:
            while True:
                frame = self.frame_queue.get_nowait()
        except queue.Empty:
            pass
        
        if frame is not None:
            # Скрываем индикатор загрузки, показываем видео
            self.loading_label.pack_forget()
            if not self.video_label.winfo_ismapped():
                self.video_label.pack(fill=tk.BOTH, expand=True)
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img = img.resize((640, 480), Image.Resampling.LANCZOS)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)
        
        # Журнал
        try:
            while True:
                log_msg = self.log_queue.get_nowait()
                self.log_text.config(state=tk.NORMAL)
                self.log_text.insert(tk.END, log_msg + "\n")
                self.log_text.see(tk.END)
                self.log_text.config(state=tk.DISABLED)
        except queue.Empty:
            pass

    def _stop_session(self):
        if not messagebox.askyesno("Завершение", "Вы уверены, что хотите завершить сессию?"):
            return
        self.engine.stop()
        self.root.destroy() 
        
        
class ProctorEngineColor(threading.Thread):
    """
    Детекция аномалий через цветовую сегментацию кожи.
    
    Алгоритм:
    1. Каждый кадр: RGB -> YCbCr -> маска кожи -> морфология -> связные компоненты
    2. Если площадь самого большого пятна < MANUAL_MIN_AREA → "ЛИЦО НЕ ОБНАРУЖЕНО"
    3. Если центр пятна смещён за пределы 30-70% по X или 20-80% по Y → "ОТВЛЕЧЕНИЕ"
    4. Калибровка: первые 3 секунды запоминаем центр пятна как "норму"
    """
    
    MANUAL_EVERY = 5  # анализ каждые 5 кадров
    MANUAL_MIN_AREA = 0.02  # минимальная доля кадра
    CENTER_X_MIN = 0.30  # левая граница нормы
    CENTER_X_MAX = 0.70  # правая граница нормы
    CENTER_Y_MIN = 0.20  # верхняя граница нормы
    CENTER_Y_MAX = 0.80  # нижняя граница нормы
    CALIBRATION_DURATION = 3.0  # секунд калибровки
    TIME_WARNING = 1.5
    TIME_VIOLATION = 3.5
    
    def __init__(self, student_name, frame_queue, log_queue):
        super().__init__(daemon=True)
        # ... инициализация ...
        self.calibration_done = False
        self.zero_cx = 0.5  # нормализованный центр X
        self.zero_cy = 0.5  # нормализованный центр Y
    
    def run(self):
        # Фаза калибровки
        self._run_calibration()
        
        # Основной цикл
        while self.running:
            success, image = cap.read()
            if not success:
                continue
            
            h, w, _ = image.shape
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Цветовой анализ
            small = dip.downscale_manual(rgb_image, 4)
            ratio, center, bbox = dip.analyze_face_presence(small)
            
            status = "NORMAL"
            status_color = (0, 255, 0)
            
            if ratio < self.MANUAL_MIN_AREA or center is None:
                # Лицо не обнаружено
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
            else:
                no_face_start_time = None
                # Проверка отвлечения
                hs, ws = small.shape[:2]
                nx, ny = center[0] / ws, center[1] / hs
                
                # Отклонение от калиброванного центра
                dx = abs(nx - self.zero_cx)
                dy = abs(ny - self.zero_cy)
                
                if dx > 0.15 or dy > 0.15:  # пороги смещения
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
            
            # Отрисовка
            if bbox is not None:
                x0 = int(bbox[0] * w / ws)
                y0 = int(bbox[1] * h / hs)
                x1 = int(bbox[2] * w / ws)
                y1 = int(bbox[3] * h / hs)
                cv2.rectangle(image, (x0, y0), (x1, y1), (255, 0, 255), 2)
            
            # Статус-бар
            cv2.rectangle(image, (0, 0), (w, 50), status_color, -1)
            cv2.putText(image, status, (20, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Метрики
            cv2.putText(image, f"Площадь: {ratio:.3f}", (20, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            if center is not None:
                cv2.putText(image, f"Центр: ({nx:.2f}, {ny:.2f})", (20, 105),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(image, f"Отклонение: ({dx:.2f}, {dy:.2f})", (20, 130),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            self.frame_queue.put(image)