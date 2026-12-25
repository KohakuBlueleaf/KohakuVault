"""Chinese, Japanese and Korean text is found by any part of it."""

import sqlite3

import pytest

from kohakuvault import TextVault, Vault

SENTENCE = "生態瓶裡的生物會自己合作"


def test_parts_of_a_sentence_are_found_and_it_comes_back_whole(tmp_path):
    texts = TextVault(str(tmp_path / "t.db"), columns=["title", "body"])
    assert texts.words == "cjk"
    chinese = texts.insert({"title": "KT 3.0", "body": SENTENCE}, "zh")
    japanese = texts.insert({"title": "カタカナ", "body": "琥珀はきれいです"}, "ja")
    korean = texts.insert({"title": "ko", "body": "안녕하세요 terrarium"}, "ko")

    def found(query, **options):
        return [id for id, _, _ in texts.search(query, **options)]

    for part in ("生態瓶", "合作", "生物會", "會自己", SENTENCE):
        assert found(part) == [chinese], part
    assert found("作合") == []
    assert found("カタ") == [japanese] and found("きれい") == [japanese]
    assert found("하세") == [korean] and found("terrarium") == [korean]
    assert found("合作", column="body") == [chinese] and found("合作", column="title") == []
    assert found("合作 AND 生態瓶", escape=False) == [chinese]
    assert found("生態*", escape=False) == [chinese]

    # Nothing of the breaks is ever seen.
    assert texts.get_by_id(chinese)[0] == {"title": "KT 3.0", "body": SENTENCE}
    assert texts.search_with_text("合作")[0][2]["body"] == SENTENCE
    snippet = texts.search_with_snippets("合作", snippet_column="body", snippet_tokens=30)
    assert snippet[0][2] == SENTENCE.replace("合作", "**合作**")
    texts.update(japanese, texts={"title": "", "body": "新しい言葉"})
    assert found("きれい") == [] and found("言葉") == [japanese]
    texts.close()

    with TextVault(str(tmp_path / "one.db")) as one:
        one[SENTENCE] = 1
        assert one[SENTENCE] == 1 and one.count_matches("合作") == 1
        del one[SENTENCE]
        assert len(one) == 0
        # Half a surrogate pair cannot be stored; the rest of the text can.
        one.insert("合作\ud800 ok", 2)
        assert one.search("合作")[0][2] == 2


def test_breaks_that_a_text_has_of_its_own_stay(tmp_path):
    own = [
        "生\u200b態瓶",
        "a\u200b瓶 b\u200bc",
        "\u200b\u200b生\u200b\u200b態\u200b",
        "\u200b" + "\u200b".join(SENTENCE) + "\u200b",
    ]
    with TextVault(str(tmp_path / "own.db")) as texts:
        for number, text in enumerate(own, 1):
            texts.insert(text, number)
        assert [texts.get_by_id(number)[0] for number in (1, 2, 3, 4)] == own
        # They count for nothing in a search, on either side of it.
        for part in ("生態", "生\u200b態"):
            assert sorted(value for _, _, value in texts.search(part)) == [1, 3, 4]
        assert [value for _, _, value in texts.search("合作")] == [4]
        assert texts.search_with_snippets("合作", snippet_tokens=30)[0][2].replace("**", "") in own
        found = texts.search_with_snippets("b", highlight_start="<i>", highlight_end="</i>")
        assert found[0][2] == "a\u200b瓶 <i>b</i>\u200bc"


def test_a_table_keeps_its_way(tmp_path):
    path = str(tmp_path / "old.db")
    # What releases before 1.4 made.
    plain = sqlite3.connect(path)
    plain.executescript(
        f"""
        CREATE VIRTUAL TABLE text_vault USING fts5(content, value_ref UNINDEXED);
        CREATE TABLE text_vault_values (id INTEGER PRIMARY KEY AUTOINCREMENT, value BLOB NOT NULL);
        INSERT INTO text_vault_values VALUES (1, x'31');
        INSERT INTO text_vault VALUES ('{SENTENCE}', 1);
        """
    )
    plain.close()
    with Vault(path) as vault:
        old = vault.text()
        assert old.words == "plain" and old.info()["words"] == "plain"
        assert old.search("合作") == [] and len(old.search(SENTENCE)) == 1
        assert vault.text("new").words == "cjk"
        assert vault.text("asked", words="plain").words == "plain"
    # A table whose writer broke the text up itself says so when it opens it.
    with sqlite3.connect(path) as plain:
        plain.execute("DELETE FROM text_vault")
        broken = "\u200b" + "\u200b".join(SENTENCE) + "\u200b"
        plain.execute("INSERT INTO text_vault VALUES (?, 1)", (broken,))
    plain.close()
    with TextVault(path, words="cjk") as stated:
        assert len(stated.search("合作")) == 1
        assert stated.get_by_id(2 if stated.exists(2) else 1)[0] == SENTENCE
    with TextVault(path) as again:
        assert again.words == "plain"
    with TextVault(path, "asked", words="cjk") as marked:
        assert marked.words == "plain"
    with pytest.raises(ValueError):
        TextVault(path, words="thai")
