"""Exhaustive checks on the two small, original public lesson banks."""

import re
from datetime import date, timedelta

import pytest

from velveteen.language_lessons import DOMAINS, lesson


@pytest.mark.parametrize("domain", DOMAINS)
def test_reproducible_short_lessons_keep_review_out_of_every_cycle(domain):
    examples = [lesson(domain, i) for i in range(4104)]
    assert len(set(examples)) == len(examples)
    assert all(45 <= len(text.encode()) <= 180 and text == text.strip() and "\n" in text for text in examples)
    assert [lesson(domain, i) for i in reversed(range(4104))] == examples[::-1]
    assert [lesson(domain, 4104 + i) for i in range(4096)] == examples[:4096]
    assert lesson(domain, 2**80 + 8) == examples[0]
    # Each review exercise includes an unfamiliar word, situation or quantity.
    markers = {
        "languages": ("elétrico", "régua", "caught", "luces", "Bretagne", "Häuser", "駅", "abacaxi"),
        "dialogue": ("Alba", "violet", "Otto", "pier", "coach", "diary", "ducks", "23 minutos"),
    }
    training = "\n".join(examples[:4096])
    for text, marker in zip(examples[4096:], markers[domain], strict=True):
        assert marker in text and marker not in training


def test_languages_include_natural_exchanges_translation_and_grammar_in_each_unit():
    assert DOMAINS == ("languages", "dialogue")
    for start in range(0, 4096, 16):
        texts = [lesson("languages", i) for i in range(start, start + 16)]
        for phrase in ("O que vais fazer", "Where did you last see", "¿has visto",
                       "où est", "Bilde eine Frage", "何をする予定ですか", "Translate into Portuguese"):
            assert any(phrase in text for text in texts)
        assert re.fullmatch(r"Make this negative\. I’ll (.+)\.\nI won’t \1\.", texts[7])
        assert re.fullmatch(r"Pasa la frase al plural\. Voy a (.+)\.\nVamos a \1\.", texts[11])
        assert re.fullmatch(r"Passa para a terceira pessoa\. Vou (.+)\.\nEla vai \1\.", texts[13])
        statement, question = texts[4].removeprefix("Bilde eine Frage. ").split(".\n")
        subject, place = statement.split(" ist ")
        assert question == f"Ist {subject[0].lower() + subject[1:]} {place}?"
    training = "\n".join(lesson("languages", i) for i in range(4096))
    for phrase in ("apanhar o comboio", "o telemóvel", "a chávena", "o celular", "a xícara",
                   "O livro está em cima da mesa»?\nThe book is on the table.",
                   "本はテーブルの上にあります» mean?\nThe book is on the table."):
        assert phrase in training


def _dialogues(kind):
    return (lesson("dialogue", i).splitlines() for i in range(kind, 4096, 16))


def test_dialogue_tracks_turns_referents_and_logical_direction():
    for facts, question, reply in _dialogues(0):
        first, last = re.findall(r"(\w+) arrived", facts)
        assert reply.startswith((first if "first" in question else last) + ".")
    for _, _, correction, reply in _dialogues(1):
        assert reply.endswith(" " + correction.removeprefix("Sorry, I meant "))
    for fact, _, reply in _dialogues(2):
        item, recipient = re.search(r"handed (.+) to her brother (\w+)\.", fact).groups()
        assert reply.startswith(f"{recipient} put away {item}.")
    for request, _, detail, reply in _dialogues(6):
        assert detail.split()[1].rstrip(".") in reply
        assert reply.endswith(request.split("for ")[1])
    for facts, clue, reply in _dialogues(9):
        people = set(re.search(r"Either (\w+) or (\w+) has", facts).groups())
        assert people - {clue.split()[0]} == {reply.split()[0]}
    for facts, question, reply in _dialogues(15):
        person = question.split()[1]
        if question.startswith("Can"):
            assert f"{person} is in the choir" in facts and reply.startswith("Yes.")
        else:
            assert f"{person} can read music" in facts and reply.startswith("No.")


def _numbers(lines):
    return list(map(int, re.findall(r"\d+", " ".join(lines))))


def test_dialogue_answers_match_counts_constraints_and_plans():
    for facts, _, reply in _dialogues(3):
        available, needed = _numbers([facts])
        assert reply.startswith("Yes" if available >= needed else "No")
        assert _numbers([reply]) == ([abs(available - needed)] if needed != available else [])
    for *turns, reply in _dialogues(4):
        assert int(reply.split()[0]) == sum(_numbers(turns))
    for *turns, reply in _dialogues(5):
        hour, minute, duration = _numbers(turns)
        leave_hour, leave_minute, allowance = _numbers([reply])
        assert allowance == duration
        assert 60 * leave_hour + leave_minute + duration == 60 * hour + minute
    for facts, _, reply in _dialogues(7):
        hour, duration = _numbers([facts])
        end_hour, end_minute, elapsed = _numbers([reply])
        assert elapsed == duration
        assert 60 * end_hour + end_minute == 60 * hour + duration
    for facts, question, reply in _dialogues(10):
        day, days = _numbers([facts, question])
        expected = date(2026, 6, day) + timedelta(days=days)
        month = {6: "June", 7: "July"}[expected.month]
        assert reply.startswith(f"{expected.day} {month}.")
    for facts, reply in _dialogues(11):
        width, thickness = _numbers([facts])
        count, used, left = _numbers([reply])
        assert (count, left) == divmod(width, thickness)
        assert used + left == width


@pytest.mark.parametrize("domain,index", [("chat", 1), ("languages", -1), ("dialogue", True), ("dialogue", 1.5)])
def test_invalid_lesson(domain, index):
    with pytest.raises(ValueError):
        lesson(domain, index)
