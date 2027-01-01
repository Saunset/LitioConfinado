"""Corre todos los ejemplos y avisa si alguno falla. Tarda menos de un minuto."""
import subprocess
import sys
from pathlib import Path

fallas = 0
for ejemplo in sorted(Path(__file__).resolve().parent.glob("0*.py")):
    r = subprocess.run([sys.executable, str(ejemplo)], capture_output=True, text=True)
    print("bien " if r.returncode == 0 else "FALLA", ejemplo.name)
    if r.returncode:
        fallas += 1
        print(r.stderr)
sys.exit(fallas)
