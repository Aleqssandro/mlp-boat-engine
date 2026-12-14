from pathlib import Path
import subprocess
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent

SCRIPTS = [
    "figura08_dominio_operacional.py",
    "figura09_similaridade.py",
    "figura10_busca_arquiteturas.py",
    "figura11_validacao_1se.py",
    "figura12_desempenho_oof.py",
    "figura13_mapa_eficiencia.py",
    "figura14_inferencia_sport3.py",
]

missing = [name for name in SCRIPTS if not (SCRIPTS_DIR / name).exists()]
if missing:
    raise FileNotFoundError(
        "Scripts ausentes em 5-Graficos:\n  - "
        + "\n  - ".join(missing)
    )

failures = []

for script in SCRIPTS:
    print("\n" + "=" * 72)
    print(f"Executando: {script}")
    print("=" * 72)

    result = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / script)],
        cwd=str(SCRIPTS_DIR),
        check=False,
    )

    if result.returncode != 0:
        failures.append((script, result.returncode))

if failures:
    for script, code in failures:
        print(f"ERRO: {script} -> código {code}")
    raise SystemExit(1)

print("\nTodas as Figuras 8–14 foram geradas com sucesso.")
print(f"Saída: {SCRIPTS_DIR.parent / 'graficos'}")
