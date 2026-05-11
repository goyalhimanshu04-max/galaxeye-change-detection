import os

print("CWD:", os.getcwd())
print("Contents:", os.listdir("."))
print()

for split in ["train", "val", "test"]:
    for sub in ["pre-event", "post-event", "target"]:
        path = os.path.join("data", split, sub)
        if os.path.exists(path):
            files = os.listdir(path)
            exts  = set(os.path.splitext(f)[1] for f in files)
            first = files[0] if files else "EMPTY"
            print(f"{path}: {len(files)} files | ext={exts} | first={first}")
        else:
            print(f"{path}: FOLDER DOES NOT EXIST")