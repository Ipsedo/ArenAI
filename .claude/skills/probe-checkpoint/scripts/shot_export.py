"""The probe's shot export `<prefix>_shots.csv`: one row per landed shell, paired with the shot that fired it.

`hit` is 0 or 1 (the shell touched an enemy), `miss` the shell's closest distance to an enemy over its flight (m).
An export without the `hit` column pairs a landing with the tank's oldest pending shot: it is refused.
"""
import csv


def check_shot_columns(path, columns):
    if "hit" not in columns:
        raise SystemExit(f"{path}: shot export written before the exact shot pairing (no `hit` column): "
                         "probe the save again")


def read_shots(path):
    """The export as a DataFrame."""
    import pandas as pd

    shots = pd.read_csv(path, sep=";")
    check_shot_columns(path, shots.columns)
    return shots


def shot_rows(path):
    """The export as the csv module reads it: one dict of strings per shell."""
    with open(path) as f:
        reader = csv.DictReader(f, delimiter=";")
        check_shot_columns(path, reader.fieldnames or ())
        return list(reader)
