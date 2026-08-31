from __future__ import annotations


def center_table(headers: list[str], rows: list[list[object]], sep: str = " | ") -> str:
    text_rows = [[str(v) for v in row] for row in rows]
    widths = [len(str(h)) for h in headers]
    for row in text_rows:
        widths = [max(w, len(v)) for w, v in zip(widths, row)]
    header = sep.join(str(h).center(w) for h, w in zip(headers, widths))
    bar = "-" * len(header)
    body = [sep.join(v.center(w) for v, w in zip(row, widths)) for row in text_rows]
    return "\n".join([header, bar, *body])
