"""
Модуль графического интерфейса системы прокторинга.
Содержит окна авторизации и основного режима работы.
Поддерживает переключение между методом MediaPipe и цветовой сегментацией.
"""

"""
Модуль графического интерфейса системы прокторинга.
Содержит окна авторизации и основного режима работы.
Поддерживает переключение между методом MediaPipe и цветовой сегментацией.

Изменения относительно предыдущей версии:
- закрытие окна крестиком теперь идёт через _on_close -> _stop_session,
  чтобы гарантированно дописать лог и вердикт;
- _stop_session делает engine.join(timeout=3.0) перед destroy;
- защита от двойного нажатия «Завершить сессию»;
- логи пишутся в ScrolledText моноширинным шрифтом (ровные метки времени);
- тема ttk подобрана под систему (vista на Windows, clam иначе),
  уменьшено «наследование» фона у фреймов.
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
from PIL import Image, ImageTk
import queue
import sys
import cv2
from proctor_core import ProctorEngineMediaPipe, ProctorEngineColor


def _pick_ttk_theme(style):
    """Выбирает нативную тему, если доступна, иначе clam."""
    themes = style.theme_names()
    if sys.platform.startswith("win") and "vista" in themes:
        style.theme_use("vista")
    elif sys.platform == "darwin" and "aqua" in themes:
        style.theme_use("aqua")
    else:
        style.theme_use("clam")


class LoginWindow:
    """Окно выбора метода и ввода ФИО студента."""

    def __init__(self, root):
        self.root = root
        self.root.title("Авторизация - Система Прокторинга")
        self.root.geometry("460x400")
        self.root.resizable(False, False)

        self._setup_styles()
        self._build_ui()

    def _setup_styles(self):
        style = ttk.Style()
        _pick_ttk_theme(style)
        style.configure('TLabel', font=('Segoe UI', 12))
        style.configure('Title.TLabel', font=('Segoe UI', 18, 'bold'))
        style.configure('TButton', font=('Segoe UI', 12), padding=10)
        style.configure('Green.TButton', font=('Segoe UI', 12, 'bold'),
                        padding=10)
        style.map('Green.TButton',
                  background=[('active', '#45a049')])

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(main_frame, text="Вход в систему",
                  style='Title.TLabel').pack(pady=20)

        method_frame = ttk.LabelFrame(main_frame,
                                      text="Выберите метод прокторинга:",
                                      padding=10)
        method_frame.pack(fill=tk.X, pady=10)

        self.method_var = tk.StringVar(value="mediapipe")
        ttk.Radiobutton(method_frame,
                        text="MediaPipe (точный, с нейросетью)",
                        variable=self.method_var,
                        value="mediapipe").pack(anchor=tk.W)
        ttk.Radiobutton(method_frame,
                        text="Цветовая сегментация (быстрый, без нейросети)",
                        variable=self.method_var,
                        value="color").pack(anchor=tk.W)

        name_frame = ttk.Frame(main_frame)
        name_frame.pack(fill=tk.X, pady=(10, 0))
        ttk.Label(name_frame,
                  text="Введите ФИО студента:").pack(anchor=tk.W)

        self.name_entry = ttk.Entry(name_frame, width=40,
                                    font=('Segoe UI', 11))
        self.name_entry.pack(fill=tk.X, pady=5)
        self.name_entry.focus_set()
        self.name_entry.bind('<Return>', lambda e: self.start_session())

        ttk.Button(main_frame, text="Начать сессию",
                   style='Green.TButton',
                   command=self.start_session).pack(pady=20)

    def start_session(self):
        name = self.name_entry.get().strip()
        method = self.method_var.get()
        if not name:
            messagebox.showerror("Ошибка", "Пожалуйста, введите ФИО!")
            return
        self.root.destroy()
        main_root = tk.Tk()
        MainWindow(main_root, name, method)
        main_root.mainloop()


class MainWindow:
    """Основное окно прокторинга с видеопотоком и журналом."""

    def __init__(self, root, student_name, method):
        self.root = root
        self.root.title(f"Прокторинг ({method.upper()}) - {student_name}")
        self.root.geometry("1000x650")

        # Флаг, чтобы не запускать финализацию дважды
        self._closing = False

        self.frame_queue = queue.Queue(maxsize=2)
        self.log_queue = queue.Queue(maxsize=200)

        if method == "mediapipe":
            self.engine = ProctorEngineMediaPipe(
                student_name, self.frame_queue, self.log_queue)
        else:
            self.engine = ProctorEngineColor(
                student_name, self.frame_queue, self.log_queue)

        self.engine.start()

        self._setup_styles()
        self._build_ui()
        self._schedule_update()

        # Закрытие крестиком — через общий _on_close
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _setup_styles(self):
        style = ttk.Style()
        _pick_ttk_theme(style)
        style.configure('TLabel', font=('Segoe UI', 11))
        style.configure('Red.TButton', font=('Segoe UI', 12, 'bold'),
                        padding=10)
        style.map('Red.TButton',
                  background=[('active', '#d32f2f')],
                  foreground=[('active', 'white')])
        style.configure('TCheckbutton', font=('Segoe UI', 11))

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        video_frame = ttk.Frame(main_frame)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH,
                         expand=True, padx=(0, 10))

        self.loading_label = tk.Label(
            video_frame,
            text="⏳ Инициализация камеры и калибровка...\n"
                 "Пожалуйста, подождите 3-5 секунд",
            bg="#2c2c2c", fg="white",
            font=('Segoe UI', 14), justify=tk.CENTER)
        self.loading_label.pack(fill=tk.BOTH, expand=True)

        self.video_label = tk.Label(video_frame, bg="black")

        right_frame = ttk.Frame(main_frame, width=320)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y)
        right_frame.pack_propagate(False)

        ttk.Label(right_frame, text="Журнал событий:",
                  font=('Segoe UI', 12, 'bold')).pack(anchor=tk.W,
                                                      pady=(0, 5))

        # Моноширинный шрифт — ровные метки времени
        self.log_text = scrolledtext.ScrolledText(
            right_frame, width=40, height=28,
            font=('Consolas', 9), bd=1, relief=tk.SUNKEN)
        self.log_text.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        self.log_text.config(state=tk.DISABLED)

        self.oral_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(right_frame,
                        text="Режим устного экзамена",
                        variable=self.oral_var,
                        command=self._toggle_mode).pack(anchor=tk.W, pady=5)

        self.stop_button = ttk.Button(right_frame,
                                      text="Завершить сессию",
                                      style='Red.TButton',
                                      command=self._stop_session)
        self.stop_button.pack(fill=tk.X, pady=10)

    def _toggle_mode(self):
        self.engine.set_exam_mode(self.oral_var.get())

    def _schedule_update(self):
        self._update_gui()
        self.root.after(100, self._schedule_update)

    def _update_gui(self):
        # Обновление видео (берём только последний кадр)
        frame = None
        try:
            while True:
                frame = self.frame_queue.get_nowait()
        except queue.Empty:
            pass

        if frame is not None:
            self.loading_label.pack_forget()
            if not self.video_label.winfo_ismapped():
                self.video_label.pack(fill=tk.BOTH, expand=True)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img = img.resize((640, 480), Image.Resampling.LANCZOS)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

        # Обновление журнала
        try:
            while True:
                log_msg = self.log_queue.get_nowait()
                self.log_text.config(state=tk.NORMAL)
                self.log_text.insert(tk.END, log_msg + "\n")
                self.log_text.see(tk.END)
                self.log_text.config(state=tk.DISABLED)
        except queue.Empty:
            pass

    def _on_close(self):
        """Крестик окна — тот же путь, что и кнопка, но без подтверждения."""
        self._stop_session(confirm=False)

    def _stop_session(self, confirm=True):
        if self._closing:
            return
        if confirm and not messagebox.askyesno(
                "Завершение",
                "Вы уверены, что хотите завершить сессию?"):
            return
        self._closing = True
        self.stop_button.config(state=tk.DISABLED)

        # 1) просим поток остановиться
        self.engine.stop()
        # 2) ждём, пока он допишет финальный вердикт в лог и файл
        self.engine.join(timeout=3.0)
        # 3) один финальный «дренаж» очереди логов, чтобы вердикт
        #    гарантированно попал в ScrolledText до закрытия окна
        try:
            while True:
                log_msg = self.log_queue.get_nowait()
                self.log_text.config(state=tk.NORMAL)
                self.log_text.insert(tk.END, log_msg + "\n")
                self.log_text.see(tk.END)
                self.log_text.config(state=tk.DISABLED)
        except queue.Empty:
            pass

        self.root.destroy()

# import tkinter as tk
# from tkinter import ttk, messagebox, scrolledtext
# from PIL import Image, ImageTk
# import queue
# import cv2
# from proctor_core import ProctorEngineMediaPipe, ProctorEngineColor


# class LoginWindow:
#     """Окно выбора метода и ввода ФИО студента."""

#     def __init__(self, root):
#         self.root = root
#         self.root.title("Авторизация - Система Прокторинга")
#         self.root.geometry("450x380")
#         self.root.resizable(False, False)
#         self.root.configure(bg="#f5f5f5")
        
#         self._setup_styles()
#         self._build_ui()

#     def _setup_styles(self):
#         style = ttk.Style()
#         style.theme_use('clam')
#         style.configure('TFrame', background='#f5f5f5')
#         style.configure('TLabel', background='#f5f5f5', font=('Segoe UI', 12))
#         style.configure('Title.TLabel', font=('Segoe UI', 18, 'bold'), background='#f5f5f5')
#         style.configure('TButton', font=('Segoe UI', 12), padding=10)
#         style.configure('Green.TButton', font=('Segoe UI', 12, 'bold'), padding=10, 
#                        background='#4CAF50', foreground='white')
#         style.map('Green.TButton', background=[('active', '#45a049')])

#     def _build_ui(self):
#         main_frame = ttk.Frame(self.root, padding=20)
#         main_frame.pack(fill=tk.BOTH, expand=True) 
        
#         ttk.Label(main_frame, text="Вход в систему", style='Title.TLabel').pack(pady=20)
        
#         # Выбор метода
#         method_frame = ttk.LabelFrame(main_frame, text="Выберите метод прокторинга:", padding=10)
#         method_frame.pack(fill=tk.X, pady=10)
        
#         self.method_var = tk.StringVar(value="mediapipe")
#         ttk.Radiobutton(method_frame, text="MediaPipe (точный, с нейросетью)", 
#                        variable=self.method_var, value="mediapipe").pack(anchor=tk.W)
#         ttk.Radiobutton(method_frame, text="Цветовая сегментация (быстрый, без нейросети)", 
#                        variable=self.method_var, value="color").pack(anchor=tk.W) 
        
#         # Поле ввода ФИО
#         name_frame = ttk.Frame(main_frame)
#         name_frame.pack(fill=tk.X, pady=(10, 0))
#         ttk.Label(name_frame, text="Введите ФИО студента:").pack(anchor=tk.W)
                 
#         self.name_entry = ttk.Entry(name_frame, width=40, font=('Segoe UI', 11))
#         self.name_entry.pack(fill=tk.X, pady=5)
#         self.name_entry.focus_set()
#         self.name_entry.bind('<Return>', lambda e: self.start_session())
        
#         ttk.Button(main_frame, text="Начать сессию", style='Green.TButton', 
#                   command=self.start_session).pack(pady=20) 
        
#     def start_session(self):
#         name = self.name_entry.get().strip()
#         method = self.method_var.get()
#         if not name:
#             messagebox.showerror("Ошибка", "Пожалуйста, введите ФИО!")
#             return
#         self.root.destroy()
#         main_root = tk.Tk()
#         MainWindow(main_root, name, method)
#         main_root.mainloop()


# class MainWindow:
#     """Основное окно прокторинга с видеопотоком и журналом."""

#     def __init__(self, root, student_name, method):
#         self.root = root
#         self.root.title(f"Прокторинг ({method.upper()}) - {student_name}")
#         self.root.geometry("1000x650")
#         self.root.configure(bg="#f5f5f5")
        
#         self.frame_queue = queue.Queue(maxsize=2)
#         self.log_queue = queue.Queue(maxsize=200)
        
#         # Создаем нужный движок в зависимости от выбора
#         if method == "mediapipe":
#             self.engine = ProctorEngineMediaPipe(student_name, self.frame_queue, self.log_queue)
#         else:
#             self.engine = ProctorEngineColor(student_name, self.frame_queue, self.log_queue)
            
#         self.engine.start()
        
#         self._setup_styles()
#         self._build_ui()
#         self._schedule_update()

#     def _setup_styles(self):
#         style = ttk.Style()
#         style.theme_use('clam')
#         style.configure('TFrame', background='#f5f5f5')
#         style.configure('TLabel', background='#f5f5f5', font=('Segoe UI', 11))
#         style.configure('Red.TButton', font=('Segoe UI', 12, 'bold'), padding=10,
#                        background='#f44336', foreground='white')
#         style.map('Red.TButton', 
#                  background=[('active', '#d32f2f')],
#                  foreground=[('active', 'white')])
#         style.configure('TCheckbutton', background='#f5f5f5', font=('Segoe UI', 11))

#     def _build_ui(self):
#         main_frame = ttk.Frame(self.root, padding=10)
#         main_frame.pack(fill=tk.BOTH, expand=True)
        
#         # Левая часть: видео + индикатор загрузки
#         video_frame = ttk.Frame(main_frame)
#         video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
#         self.loading_label = tk.Label(video_frame, text="⏳ Инициализация камеры и калибровка...\nПожалуйста, подождите 3-5 секунд", 
#                                       bg="#2c2c2c", fg="white", font=('Segoe UI', 14),
#                                       justify=tk.CENTER)
#         self.loading_label.pack(fill=tk.BOTH, expand=True)
        
#         self.video_label = tk.Label(video_frame, bg="black")
        
#         # Правая панель
#         right_frame = ttk.Frame(main_frame, width=320)
#         right_frame.pack(side=tk.RIGHT, fill=tk.Y)
#         right_frame.pack_propagate(False)
        
#         ttk.Label(right_frame, text="Журнал событий:", font=('Segoe UI', 12, 'bold')).pack(anchor=tk.W, pady=(0, 5))
        
#         self.log_text = scrolledtext.ScrolledText(right_frame, width=38, height=28,
#                                                   font=('Segoe UI', 9), bd=1, relief=tk.SUNKEN)
#         self.log_text.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
#         self.log_text.config(state=tk.DISABLED)
        
#         self.oral_var = tk.BooleanVar(value=False)
#         ttk.Checkbutton(right_frame, text="Режим устного экзамена", 
#                        variable=self.oral_var, command=self._toggle_mode).pack(anchor=tk.W, pady=5)
        
#         ttk.Button(right_frame, text="Завершить сессию", style='Red.TButton',
#                   command=self._stop_session).pack(fill=tk.X, pady=10)

#     def _toggle_mode(self):
#         self.engine.set_exam_mode(self.oral_var.get())

#     def _schedule_update(self):
#         self._update_gui()
#         self.root.after(100, self._schedule_update)

#     def _update_gui(self):
#         # Обновление видео (берем только последний кадр)
#         frame = None
#         try:
#             while True:
#                 frame = self.frame_queue.get_nowait()
#         except queue.Empty:
#             pass
        
#         if frame is not None:
#             self.loading_label.pack_forget()
#             if not self.video_label.winfo_ismapped():
#                 self.video_label.pack(fill=tk.BOTH, expand=True)
            
#             frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             img = Image.fromarray(frame_rgb)
#             img = img.resize((640, 480), Image.Resampling.LANCZOS)
#             imgtk = ImageTk.PhotoImage(image=img)
#             self.video_label.imgtk = imgtk
#             self.video_label.configure(image=imgtk)
        
#         # Обновление журнала
#         try:
#             while True:
#                 log_msg = self.log_queue.get_nowait()
#                 self.log_text.config(state=tk.NORMAL)
#                 self.log_text.insert(tk.END, log_msg + "\n")
#                 self.log_text.see(tk.END)
#                 self.log_text.config(state=tk.DISABLED)
#         except queue.Empty:
#             pass

#     def _stop_session(self):
#         if not messagebox.askyesno("Завершение", "Вы уверены, что хотите завершить сессию?"):
#             return
#         self.engine.stop()
#         self.root.destroy()