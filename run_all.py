"""Run the whole project in order and check that every step exits with code 0.

    python run_all.py            phase1, phase1b, phase2, phase4, ptbxl_eval (uses the data/ptbxl/ cache if present)
    python run_all.py --pdf      also compiles proof.tex twice and requires a log without warnings

Each step writes its output to output_<step>.txt. Exit code 0 only if everything passes.
"""
import os
import re
import shutil
import subprocess
import sys
import time

STEPS = [("phase1", ["phase1.py"]), ("phase1b", ["phase1b_067hz.py"]),
         ("phase2", ["phase2.py"]), ("phase4", ["phase4.py"]), ("phase3", ["ptbxl_eval.py"])]


def run(name, cmd):
    t0 = time.time()
    print(f"[{name}] {' '.join(cmd)} ...", flush=True)
    with open(f"output_{name}.txt", "w", encoding="utf-8") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONIOENCODING="utf-8")).returncode
    print(f"[{name}] {'OK' if rc == 0 else f'FAILED (code {rc})'} in {time.time() - t0:.0f} s -> output_{name}.txt", flush=True)
    return rc == 0


def pdflatex():
    exe = shutil.which("pdflatex") or os.path.expandvars(r"%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe")
    return [exe, "-interaction=nonstopmode", "-halt-on-error", "proof.tex"]


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    ok = all([run(n, [sys.executable, "-u"] + c) for n, c in STEPS])
    if "--pdf" in sys.argv:
        ok &= run("pdf", pdflatex()) and run("pdf", pdflatex())
        log = open("proof.log", encoding="latin-1").read()
        warn = re.findall(r"(Overfull|Underfull|LaTeX Warning|Package \w+ Warning)", log)
        print(f"[pdf] warnings in proof.log: {len(warn)}")
        ok &= not warn
    print("\nALL OK" if ok else "\nTHERE ARE FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
