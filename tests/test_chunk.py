from askdocs import chunk


def test_sentences_split_on_end_marks():
    text = "It costs 4.90 euros. Is that fine? Yes! Good."
    assert chunk.sentences(text) == ["It costs 4.90 euros.", "Is that fine?", "Yes!", "Good."]


def test_short_text_stays_whole():
    assert chunk.chunk("One sentence. Two sentences.", max_words=50) == [
        "One sentence. Two sentences."
    ]


def test_chunks_respect_the_limit_and_overlap_by_one_sentence():
    parts = [f"Sentence number {i} has six words." for i in range(10)]
    chunks = chunk.chunk(" ".join(parts), max_words=18, overlap=1)
    assert all(len(c.split()) <= 18 for c in chunks)
    assert chunks[0] == " ".join(parts[:3])
    assert chunks[1].startswith(parts[2])
    assert chunks[-1].endswith(parts[-1])
    assert all(any(p in c for c in chunks) for p in parts)


def test_a_sentence_longer_than_the_limit_is_kept_whole():
    text = "Short one. " + "word " * 30 + "end. Short two."
    chunks = chunk.chunk(text, max_words=10, overlap=0)
    assert any(len(c.split()) > 10 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_zero_keeps_everything_in_one_piece():
    text = "A. " * 500
    assert len(chunk.chunk(text, max_words=0)) == 1


def test_sections_carry_their_heading_path():
    markdown = (
        "# Shipping\n\nIntro.\n\n## Cost\n\nIt costs 5.\n\n## Time\n\nTwo days.\n# Returns\nOk."
    )
    assert chunk.sections(markdown) == [
        ("Shipping", "Intro."),
        ("Shipping > Cost", "It costs 5."),
        ("Shipping > Time", "Two days."),
        ("Returns", "Ok."),
    ]


def test_load_folder_is_sorted_and_names_sources(tmp_path):
    (tmp_path / "b.md").write_text("# B\n\nSecond file.")
    (tmp_path / "a.txt").write_text("First file.")
    (tmp_path / "skip.png").write_bytes(b"x")
    passages = chunk.load_folder(tmp_path)
    assert [(p.id, p.source, p.text) for p in passages] == [
        ("a.txt#0", "a.txt", "First file."),
        ("b.md#0", "b.md", "Second file."),
    ]
    assert passages[1].indexed == "B. Second file."
