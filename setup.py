from cx_Freeze import setup, Executable

setup(name="Bidirectional translation", executables=[Executable("Bidirectional translation script.py")], options={"build_exe": {"excludes": ["tkinter"]}})