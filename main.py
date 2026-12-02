"""
Точка входа приложения системы прокторинга.

Запускает окно авторизации (LoginWindow), после ввода ФИО
создаёт MainWindow с потоком обработки видео.
"""

import tkinter as tk
from gui import LoginWindow


def main():
    root = tk.Tk()
    # Центрирование окна на экране
    root.update_idletasks()
    w, h = 450, 300
    x = (root.winfo_screenwidth() - w) // 2
    y = (root.winfo_screenheight() - h) // 2
    root.geometry(f"{w}x{h}+{x}+{y}")
    app = LoginWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()