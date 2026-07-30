from pathlib import Path

from app.drop_support import split_drop_data, supported_files


def test_drop_parser_preserves_paths_with_spaces_and_deduplicates():
    data = "{C:/Logo Files/mark one.png} C:/logos/two.webp {C:/Logo Files/mark one.png}"
    values = split_drop_data(
        data, lambda value: (
            "C:/Logo Files/mark one.png", "C:/logos/two.webp",
            "C:/Logo Files/mark one.png"))
    assert values == [
        Path("C:/Logo Files/mark one.png"),
        Path("C:/logos/two.webp"),
    ]


def test_drop_filter_accepts_only_existing_supported_images(tmp_path):
    png = tmp_path / "logo one.png"
    avif = tmp_path / "logo.avif"
    txt = tmp_path / "notes.txt"
    for path in (png, avif, txt):
        path.write_bytes(b"x")
    assert supported_files([txt, png, tmp_path / "missing.webp", avif]) == [
        png, avif]
