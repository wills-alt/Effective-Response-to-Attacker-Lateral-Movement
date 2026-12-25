"""drop_rows.py - remove the runs of one defender from a results file, so they can be rerun.

Usage: python drop_rows.py results.csv NOU
       python drop_rows.py results_layered.csv NOU
A backup <file>.bak is written first.
"""
import csv, shutil, sys

path, defender = sys.argv[1], sys.argv[2]
shutil.copy(path, path + ".bak")
with open(path, newline="") as f:
    reader = csv.DictReader(f)
    header, rows = reader.fieldnames, list(reader)
keep = [r for r in rows if r["defender"] != defender]
with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=header)
    w.writeheader()
    w.writerows(keep)
print(f"{path}: removed {len(rows) - len(keep)} {defender} run(s), kept {len(keep)} (backup in {path}.bak)")