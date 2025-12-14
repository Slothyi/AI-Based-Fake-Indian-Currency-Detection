import os
import shutil
from pathlib import Path
import tkinter as tk
from tkinter import Label
from PIL import Image, ImageTk

UNLABELED = Path("dataset_chars/real_unlabeled")
LABELED = Path("dataset_chars/real_labeled")

# Ensure folders exist
for c in list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
    (LABELED / c).mkdir(parents=True, exist_ok=True)

# Load all unlabeled images
images = [p for p in UNLABELED.iterdir() if p.suffix.lower() in [".png", ".jpg", ".jpeg"]]
current_index = 0

# History to support UNDO
history = []   # Each entry: {"src": path, "dst": path or None, "action": "label"|"skip"}

def load_image(path):
    img = Image.open(path).convert("RGB").resize((200, 200))
    return ImageTk.PhotoImage(img)

def undo_last_action():
    global current_index

    if not history:
        print("No previous action to undo.")
        return

    last = history.pop()

    if last["action"] == "skip":
        # Skip undo → go back to previous image index
        current_index = max(0, current_index - 1)
        print("Undo skip → Restoring previous image.")
        refresh_image()
        return

    if last["action"] == "label":
        # Move file back to unlabeled
        print(f"Undo label: moving {last['dst'].name} back to unlabeled.")
        shutil.move(str(last["dst"]), str(UNLABELED / last["dst"].name))

        # Reset index back to previous image
        current_index = max(0, current_index - 1)
        refresh_image()
        return

def label_char(event):
    global current_index

    key = event.char.upper()

    # Quit
    if key == 'Q':
        root.destroy()
        return

    # Undo (Left Arrow)
    if event.keysym == "Left":
        undo_last_action()
        return

    # Skip (Backspace)
    if event.keysym == "BackSpace":
        print("Skipped:", images[current_index].name)
        history.append({"src": images[current_index], "dst": None, "action": "skip"})
        next_image()
        return

    # Accept digits/letters
    if key.isalnum() and len(key) == 1:
        src = images[current_index]
        dst = LABELED / key / src.name
        shutil.move(str(src), str(dst))

        print(f"Labeled {src.name} as {key}")
        history.append({"src": src, "dst": dst, "action": "label"})
        next_image()
        return

    print("Invalid key:", event.keysym)

def next_image():
    global current_index
    current_index += 1
    if current_index >= len(images):
        print("No more images. Labeling complete.")
        root.destroy()
        return
    refresh_image()

def refresh_image():
    img_path = images[current_index]
    img_tk = load_image(img_path)
    img_label.config(image=img_tk)
    img_label.image = img_tk
    counter_label.config(text=f"{current_index+1}/{len(images)}")

# --------------------------- TKINTER GUI -----------------------------

root = tk.Tk()
root.title("Serial Character Labeling Tool (With Undo)")
root.geometry("300x300")

if not images:
    print("No images found in:", UNLABELED)
    root.destroy()
else:
    # Display first image
    img_tk = load_image(images[current_index])
    img_label = Label(root, image=img_tk)
    img_label.pack(pady=10)

    counter_label = Label(root, text=f"1/{len(images)}", font=("Arial", 12))
    counter_label.pack()

    info = Label(root,
                 text="Keys: 0-9, A-Z to label\nBackspace = skip\nLeft Arrow = undo\nQ = quit",
                 font=("Arial", 10))
    info.pack(pady=10)

    root.bind("<Key>", label_char)
    root.bind("<Left>", label_char)

    root.mainloop()
