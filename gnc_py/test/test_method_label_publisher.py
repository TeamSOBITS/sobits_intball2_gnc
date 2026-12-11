"""Tests for the RViz overlay label text."""
from sobits_intball2_gnc.guidance.ros.method_label_publisher import (
    LEFT_COLUMN_CHARS,
    NBSP,
    VALUE_COLOR,
    format_rows,
)


def test_format_rows_colors_values_and_aligns_columns():
    rows = (
        (("control", "HOLD"), ("direct_ipc", "(custom)")),
        (("attitude", "face_travel"), ("cap", "0.15 m/s")),
    )
    text = format_rows(rows)
    lines = text.split("<br>")
    assert len(lines) == 2
    assert '<span style="color: %s">HOLD</span>' % VALUE_COLOR in lines[0]
    # The right column starts after the same number of visible characters on each row.
    left_visible = [
        len("control HOLD") + lines[0].split("</span>", 1)[1].count(NBSP),
        len("attitude face_travel") + lines[1].split("</span>", 1)[1].count(NBSP),
    ]
    assert left_visible == [LEFT_COLUMN_CHARS, LEFT_COLUMN_CHARS]


def test_format_rows_keeps_one_space_when_the_left_cell_is_too_long():
    rows = ((("attitude", "x" * 40), ("cap", "0.15 m/s")),)
    assert NBSP in format_rows(rows)

