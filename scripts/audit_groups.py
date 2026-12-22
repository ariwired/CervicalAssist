"""Audita as partições do modelo 1: grupos por base e grupos presentes em mais de uma partição."""

from __future__ import annotations

import sys
from collections import Counter
from itertools import combinations

from cervicalassist.evaluation.ledger import Ledger
from cervicalassist.evaluation.splits import SPLIT_NAMES, load_split, shared_groups, split_path

ORIGINS = ("sipakmed", "herlev")


def main() -> int:
    """Conta células e grupos e grava audit_groups.json."""
    ledger = Ledger("audit_groups")
    splits = {name: load_split(name) for name in SPLIT_NAMES}
    for name in SPLIT_NAMES:
        ledger.add_input(split_path(name))

    for name, rows in splits.items():
        for origin in ORIGINS:
            subset = [r for r in rows if r.origin == origin]
            sizes = Counter(r.group for r in subset)
            ledger.add_value(name, origin, "n_cells", len(subset))
            ledger.add_value(name, origin, "n_groups", len(sizes))
            ledger.add_value(name, origin, "max_cells_per_group", max(sizes.values()) if sizes else 0)
            for label in ("HSIL", "LSIL", "NILM"):
                ledger.add_value(name, origin, f"n_cells_{label}", sum(r.target_class == label for r in subset))
            print(name, origin, len(subset), "células", len(sizes), "grupos")

    for a, b in combinations(SPLIT_NAMES, 2):
        for origin in ORIGINS:
            common = shared_groups(splits[a], splits[b], origin)
            pair = f"{a}x{b}"
            ledger.add_value(pair, origin, "shared_groups", len(common))
            ledger.add_value(pair, origin, f"cells_in_shared_groups_{a}", sum(r.group in common for r in splits[a]))
            ledger.add_value(pair, origin, f"cells_in_shared_groups_{b}", sum(r.group in common for r in splits[b]))
            for label in ("HSIL", "LSIL", "NILM"):
                ledger.add_value(
                    pair,
                    origin,
                    f"cells_in_shared_groups_{b}_{label}",
                    sum(r.group in common and r.target_class == label for r in splits[b]),
                )
            print(pair, origin, "grupos em comum:", len(common))
        numbers_a = {r.group.rsplit(":", 1)[-1] for r in splits[a] if r.origin == "sipakmed"}
        numbers_b = {r.group.rsplit(":", 1)[-1] for r in splits[b] if r.origin == "sipakmed"}
        ledger.add_value(f"{a}x{b}", "sipakmed", "shared_image_numbers_ignoring_class", len(numbers_a & numbers_b))

    herlev_train = [r for r in splits["train"] if r.origin == "herlev"]
    sizes = Counter(r.group for r in herlev_train)
    exposed = [r for r in herlev_train if sizes[r.group] > 1]
    ledger.add_value("train", "herlev", "cells_with_sibling_in_train", len(exposed))
    ledger.add_value(
        "train", "herlev", "cells_with_sibling_in_train_HSIL", sum(r.target_class == "HSIL" for r in exposed)
    )
    ledger.add_value("train", "herlev", "groups_with_more_than_one_cell", sum(v > 1 for v in sizes.values()))
    ledger.tables["shared_groups_train_x_test_herlev"] = sorted(
        shared_groups(splits["train"], splits["test"], "herlev")
    )
    ledger.tables["shared_groups_val_x_test_herlev"] = sorted(shared_groups(splits["val"], splits["test"], "herlev"))
    print("gravado em", ledger.write())
    return 0


if __name__ == "__main__":
    sys.exit(main())
