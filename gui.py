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
        
        self.name_entry = ttk.Entry(main_frame, width=40, font=('Segoe UI', 11))
        self.name_entry.pack(pady=10)
        self.name_entry.focus_set()
        self.name_entry.bind('<Return>', lambda e: self.start_session())
        
        ttk.Button(main_frame, text="Начать сессию", style='Green.TButton', 
                  command=self.start_session).pack(pady=20)

    def start_session(self):
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showerror("Ошибка", "Пожалуйста, введите ФИО!")
            return
        self.root.destroy()
        main_root = tk.Tk()
        MainWindow(main_root, name)
        main_root.mainloop()


class MainWindow:
    def __init__(self, root, student_name):
        self.root = root
        self.root.title(f"Прокторинг - {student_name}")
        self.root.geometry("1000x650")
        self.root.configure(bg="#f5f5f5")
        
        self.frame_queue = queue.Queue(maxsize=2)
        self.log_queue = queue.Queue(maxsize=200)
        self.engine = ProctorEngine(student_name, self.frame_queue, self.log_queue)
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