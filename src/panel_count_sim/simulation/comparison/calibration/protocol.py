"""Pairing and denominator rules shared by the publication comparisons."""

from collections import defaultdict


def group(row):
    name = f"{row.study}/{row.cell}"
    return f"{name}/{row.request.spec}" if row.study == "3" else name


def comparisons(rows, gates):
    """One denominator per comparison; rows keep their own inference status."""
    groups = defaultdict(dict)
    for row in rows:
        name = group(row)
        method = row.request.method
        if method in groups[name] or row.primary != (name in gates["main_comparisons"]):
            raise ValueError("duplicate method or inconsistent primary status")
        groups[name][method] = row
    for name, members in groups.items():
        if set(members) != set(gates["success_intersection"][name.split("/")[0]]):
            raise ValueError("missing comparison member")
        if len({r.fit.design for r in members.values()}) != 1:
            raise ValueError("cross-design comparison")
    return dict(groups)
