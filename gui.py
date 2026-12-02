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
        
        # Настройка современных стилей
        style = ttk.Style()
        style.theme_use('clam')  # Современная тема
        style.configure('TFrame', background='#f5f5f5')
        style.configure('TLabel', background='#f5f5f5', font=('Segoe UI', 12))
        style.configure('Title.TLabel', font=('Segoe UI', 18, 'bold'), background='#f5f5f5')
        style.configure('TButton', font=('Segoe UI', 12), padding=10)
        style.configure('Green.TButton', font=('Segoe UI', 12, 'bold'), padding=10, background='#4CAF50', foreground='white')
        style.map('Green.TButton', background=[('active', '#45a049')])
        
        main_frame = ttk.Frame(root, padding=20)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(main_frame, text="Вход в систему", style='Title.TLabel').pack(pady=30)
        ttk.Label(main_frame, text="Введите ФИО студента:").pack(pady=5)
        
        self.name_entry = ttk.Entry(main_frame, width=40, font=('Segoe UI', 11))
        self.name_entry.pack(pady=10)
        self.name_entry.focus_set()
        
        self.start_btn = ttk.Button(main_frame, text="Начать сессию", style='Green.TButton', command=self.start_session)
        self.start_btn.pack(pady=20)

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
        
        self.frame_queue = queue.Queue()
        self.log_queue = queue.Queue()
        self.engine = ProctorEngine(student_name, self.frame_queue, self.log_queue)
        self.engine.start()
        
        self.setup_ui()
        self.update_gui()

    def setup_ui(self):
        # Настройка стилей для главного окна
        style = ttk.Style()
        style.configure('Red.TButton', font=('Segoe UI', 12, 'bold'), padding=10, background='#f44336', foreground='white')
        style.map('Red.TButton', background=[('active', '#d32f2f')])
        
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Видео
        video_frame = ttk.Frame(main_frame)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        self.video_label = tk.Label(video_frame, bg="black")
        self.video_label.pack(fill=tk.BOTH, expand=True)
        
        # Правая панель
        right_frame = ttk.Frame(main_frame, width=300)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y)
        right_frame.pack_propagate(False)
        
        ttk.Label(right_frame, text="Журнал событий:", font=('Segoe UI', 12, 'bold')).pack(anchor=tk.W, pady=(0, 5))
        
        self.log_text = scrolledtext.ScrolledText(right_frame, width=35, height=25, font=('Segoe UI', 9), bd=1, relief=tk.SUNKEN)
        self.log_text.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        self.log_text.config(state=tk.DISABLED)
        
        # Чекбокс
        self.oral_var = tk.BooleanVar(value=False)
        self.oral_check = ttk.Checkbutton(right_frame, text="Режим устного экзамена", variable=self.oral_var, command=self.toggle_mode)
        self.oral_check.pack(anchor=tk.W, pady=5)
        
        # Кнопка завершения
        self.stop_btn = ttk.Button(right_frame, text="Завершить сессию", style='Red.TButton', command=self.stop_session)
        self.stop_btn.pack(fill=tk.X, pady=10)

    def toggle_mode(self):
        self.engine.set_exam_mode(self.oral_var.get())

    def update_gui(self):
        try:
            frame = self.frame_queue.get_nowait()
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) 
            img = Image.fromarray(frame)
            img = img.resize((640, 480), Image.Resampling.LANCZOS)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)
        except queue.Empty:
            pass
            
        try:
            while True:
                log_msg = self.log_queue.get_nowait()
                self.log_text.config(state=tk.NORMAL)
                self.log_text.insert(tk.END, log_msg + "\n")
                self.log_text.see(tk.END)
                self.log_text.config(state=tk.DISABLED)
        except queue.Empty:
            pass
            
        self.root.after(15, self.update_gui)

    def stop_session(self):
        if messagebox.askyesno("Завершение", "Вы уверены, что хотите завершить сессию?"):
            self.engine.stop()
            self.root.destroy()
# import tkinter as tk
# from tkinter import messagebox, scrolledtext
# from PIL import Image, ImageTk
# import queue
# import cv2
# from proctor_core import ProctorEngine

# class LoginWindow:
#     def __init__(self, root):
#         self.root = root
#         self.root.title("Авторизация - Система Прокторинга")
#         self.root.geometry("400x250")
#         self.root.resizable(False, False)
        
#         tk.Label(root, text="Вход в систему", font=("Arial", 16, "bold")).pack(pady=20)
#         tk.Label(root, text="Введите ФИО студента:", font=("Arial", 10)).pack()
        
#         self.name_entry = tk.Entry(root, width=40, font=("Arial", 11))
#         self.name_entry.pack(pady=10)
        
#         self.start_btn = tk.Button(root, text="Начать сессию", font=("Arial", 11, "bold"), 
#                                    bg="#4CAF50", fg="white", command=self.start_session)
#         self.start_btn.pack(pady=20)

#     def start_session(self):
#         name = self.name_entry.get().strip()
#         if not name:
#             messagebox.showerror("Ошибка", "Пожалуйста, введите ФИО!")
#             return
        
#         self.root.destroy()
#         main_root = tk.Tk()
#         MainWindow(main_root, name)
#         main_root.mainloop()

# class MainWindow:
#     def __init__(self, root, student_name):
#         self.root = root
#         self.root.title(f"Прокторинг - {student_name}")
#         self.root.geometry("900x600")
        
#         self.frame_queue = queue.Queue()
#         self.log_queue = queue.Queue()
        
#         self.engine = ProctorEngine(student_name, self.frame_queue, self.log_queue)
#         self.engine.start()
        
#         self.setup_ui()
#         self.update_gui()

#     def setup_ui(self):
#         self.video_label = tk.Label(self.root, bg="black")
#         self.video_label.place(x=10, y=10, width=640, height=480)
        
#         tk.Label(self.root, text="Журнал нарушений:", font=("Arial", 12, "bold")).place(x=670, y=10)
#         self.log_text = scrolledtext.ScrolledText(self.root, width=30, height=22, font=("Arial", 9))
#         self.log_text.place(x=670, y=40)
#         self.log_text.config(state=tk.DISABLED)
        
#         # --- НОВОЕ: Галочка для устного экзамена ---
#         self.oral_var = tk.BooleanVar(value=False)
#         self.oral_check = tk.Checkbutton(
#             self.root, 
#             text="Режим устного экзамена", 
#             variable=self.oral_var, 
#             command=self.toggle_mode,
#             font=("Arial", 11, "bold"),
#             bg="#e0e0e0"
#         )
#         self.oral_check.place(x=670, y=460, width=200, height=30)

#         self.stop_btn = tk.Button(self.root, text="Завершить сессию", font=("Arial", 12, "bold"),
#                                   bg="#f44336", fg="white", command=self.stop_session)
#         self.stop_btn.place(x=670, y=510, width=200, height=40)

#     def toggle_mode(self):
#         # Передаем текущее состояние галочки в движок
#         self.engine.set_exam_mode(self.oral_var.get())

#     def update_gui(self):
#         try:
#             frame = self.frame_queue.get_nowait()
#             frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) 
#             img = Image.fromarray(frame)
#             img = img.resize((640, 480), Image.Resampling.LANCZOS)
#             imgtk = ImageTk.PhotoImage(image=img)
            
#             self.video_label.imgtk = imgtk
#             self.video_label.configure(image=imgtk)
#         except queue.Empty:
#             pass

#         try:
#             while True:
#                 log_msg = self.log_queue.get_nowait()
#                 self.log_text.config(state=tk.NORMAL)
#                 self.log_text.insert(tk.END, log_msg + "\n\n")
#                 self.log_text.see(tk.END)
#                 self.log_text.config(state=tk.DISABLED)
#         except queue.Empty:
#             pass

#         self.root.after(15, self.update_gui)

#     def stop_session(self):
#         if messagebox.askyesno("Завершение", "Вы уверены, что хотите завершить сессию?"):
#             self.engine.stop()
#             self.root.destroy() 
            