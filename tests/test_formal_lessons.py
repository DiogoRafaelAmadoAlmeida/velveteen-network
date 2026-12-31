"""Check original lessons without running generated code or fetching reference material."""
import ast
from fractions import Fraction
import re

import pytest

from velveteen.formal_lessons import DOMAINS, _parameters, lesson


@pytest.mark.parametrize("domain", DOMAINS)
def test_study_and_review_have_distinct_questions_and_bounded_utf8(domain):
    seen = set()
    for i in range(16_384 + 8):
        text = lesson(domain, i)
        assert 45 <= len(text.encode("utf-8")) <= 180
        assert text.strip() == text and "\n\n" not in text
        lines = text.splitlines()
        assert lines[0].endswith("?") and lines[-1].endswith(".")
        # Different answers or explanations for one question must not count twice.
        question = lines[1] if domain == "programming" else lines[0]
        assert question not in seen
        seen.add(question)
    sample = [0, 4095, 4096, 4103, 4104, 10**5000]
    saved = [lesson(domain, i) for i in sample]
    assert saved[::-1] == [lesson(domain, i) for i in reversed(sample)]


def test_review_operands_stay_out_of_study_even_after_the_first_cycle():
    assert DOMAINS == ("mathematics", "science", "programming")
    review, study = set(), set()
    for i in range(2 * 16_384 + 8):
        _, a, b = _parameters(i)
        target = review if 4096 <= i < 4104 else study
        target.update((a, b))
    assert len(review) == 16 and study.isdisjoint(review)


@pytest.mark.parametrize("domain,index", [("unknown", 0), ("science", -1), ("mathematics", True),
                                           ("programming", 1.0), ("science", "7")])
def test_invalid_lesson_requests_fail(domain, index):
    with pytest.raises(ValueError):
        lesson(domain, index)


@pytest.mark.parametrize("domain,answers", [
    ("mathematics", ("7", "5 stamps", "216 tiles", "6 beads", "14/15", "476", "2007 cm", "1398 minutes",
                     "x = 59", "53", "102 cm", "90 m²", "15", "38 pens", "12/43", "16 boxes")),
    ("science", ("2 m/s", "80 N", "216 J", "66 L", "238 days", "45 °C", "7 cm", "41 g",
                 "26 g/L", "232 cm/s", "6878 m", "90", "54 C", "5400 minutes", "31 years", "150 mm")),
])
def test_first_worked_answers_and_units_for_each_task(domain, answers):
    for i, expected in enumerate(answers):
        question, answer = lesson(domain, i).splitlines()
        result, explanation = answer.split(". ", 1)
        assert result == expected, question
        assert len(explanation.split()) >= 4


def test_recompute_fractions_algebra_and_round_trip_from_the_stated_questions():
    for i in range(4104):
        task, _, _ = _parameters(i)
        if task in (4, 8, 14):
            question, answer = lesson("mathematics", i).splitlines()
            values = [int(n) for n in re.findall(r"[0-9]+", question)]
            result = answer.split(".")[0]
            if task == 4:
                assert result == str(Fraction(*values))
            elif task == 8:
                factor, offset, total = values
                assert factor * int(result.removeprefix("x = ")) + offset == total
            else:
                assert Fraction(result) == Fraction(values[0], sum(values))
        if task == 10:
            question, answer = lesson("science", i).splitlines()
            speed, seconds = map(int, re.findall(r"[0-9]+", question))
            assert 2 * int(answer.split()[0]) == speed * seconds


def test_python_examples_are_single_prints_with_exact_outputs():
    expected = ("7", "[5, 21, 37]", "[27, 0]", "6", "17", "[0, 17, 28]", "(29, 4)", "59",
                "[55, 56, 57]", "37", "3219", "525", "6", "20", "True", "5")
    for i in range(4104):
        _, snippet, output, explanation = lesson("programming", i).splitlines()
        statement, = ast.parse(snippet).body
        assert isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
        assert statement.value.func.id == "print" and len(statement.value.args) == 1
        assert len(explanation.split()) >= 4
        if i < len(expected):
            assert output == expected[i], snippet
        if " < " in snippet:
            a, b = map(int, re.findall(r"[0-9]+", snippet))
            assert output == str(a < b)
