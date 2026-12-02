import tkinter as tk
from tkinter import messagebox, scrolledtext
from PIL import Image, ImageTk
import queue
import cv2
from proctor_core import ProctorEngine

class LoginWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("Авторизация - Система Прокторинга")
        self.root.geometry("400x250")
        self.root.resizable(False, False)
        
        tk.Label(root, text="Вход в систему", font=("Arial", 16, "bold")).pack(pady=20)
        tk.Label(root, text="Введите ФИО студента:", font=("Arial", 10)).pack()
        
        self.name_entry = tk.Entry(root, width=40, font=("Arial", 11))
        self.name_entry.pack(pady=10)
        
        self.start_btn = tk.Button(root, text="Начать сессию", font=("Arial", 11, "bold"), 
                                   bg="#4CAF50", fg="white", command=self.start_session)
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
        self.root.geometry("900x600")
        
        self.frame_queue = queue.Queue()
        self.log_queue = queue.Queue()
        
        self.engine = ProctorEngine(student_name, self.frame_queue, self.log_queue)
        self.engine.start()
        
        self.setup_ui()
        self.update_gui()

    def setup_ui(self):
        self.video_label = tk.Label(self.root, bg="black")
        self.video_label.place(x=10, y=10, width=640, height=480)
        
        tk.Label(self.root, text="Журнал нарушений:", font=("Arial", 12, "bold")).place(x=670, y=10)
        self.log_text = scrolledtext.ScrolledText(self.root, width=30, height=22, font=("Arial", 9))
        self.log_text.place(x=670, y=40)
        self.log_text.config(state=tk.DISABLED)
        
        # --- НОВОЕ: Галочка для устного экзамена ---
        self.oral_var = tk.BooleanVar(value=False)
        self.oral_check = tk.Checkbutton(
            self.root, 
            text="Режим устного экзамена", 
            variable=self.oral_var, 
            command=self.toggle_mode,
            font=("Arial", 11, "bold"),
            bg="#e0e0e0"
        )
        self.oral_check.place(x=670, y=460, width=200, height=30)

        self.stop_btn = tk.Button(self.root, text="Завершить сессию", font=("Arial", 12, "bold"),
                                  bg="#f44336", fg="white", command=self.stop_session)
        self.stop_btn.place(x=670, y=510, width=200, height=40)

    def toggle_mode(self):
        # Передаем текущее состояние галочки в движок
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
                self.log_text.insert(tk.END, log_msg + "\n\n")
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
# import cv2  # <--- Добавили cv2 для конвертации цвета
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
#         self.log_text = scrolledtext.ScrolledText(self.root, width=30, height=25, font=("Arial", 9))
#         self.log_text.place(x=670, y=40)
#         self.log_text.config(state=tk.DISABLED)
        
#         self.stop_btn = tk.Button(self.root, text="Завершить сессию", font=("Arial", 12, "bold"),
#                                   bg="#f44336", fg="white", command=self.stop_session)
#         self.stop_btn.place(x=670, y=520, width=200, height=40)

#     def update_gui(self):
#         try:
#             frame = self.frame_queue.get_nowait()
            
#             # --- ИСПРАВЛЕНИЕ ЦВЕТОВ ---
#             # OpenCV отдает BGR, а Tkinter ждет RGB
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