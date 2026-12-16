from __future__ import annotations

import math

from velveteen.config import ModelConfig
from velveteen.evaluation import evaluate_generations, evaluate_next_token_loss, evaluate_sessions, tokenizer_metrics
from velveteen.model import VelveteenLM
from velveteen.tokenizer import ByteBPETokenizer


def test_heldout_language_metrics_and_tokenizer_coverage_are_measured():
    text = ["A little bird found a seed and carried it home. " * 20]
    tokenizer = ByteBPETokenizer.train(text, vocab_size=300, chat_format=True)
    model = VelveteenLM(ModelConfig(
        vocab_size=tokenizer.vocab_size, context_length=16, d_model=32, n_layers=1, n_heads=4,
    ))
    metrics = evaluate_next_token_loss(model, tokenizer, text, batch_size=2)
    token_stats = tokenizer_metrics(tokenizer, ["Olá, mundo! — 🐑"])
    assert metrics["tokens"] > 0
    assert math.isfinite(metrics["mean_negative_log_likelihood"])
    assert metrics["perplexity"] >= 1
    assert token_stats["byte_coverage_percent"] == 100
    assert token_stats["vocabulary_size"] == tokenizer.vocab_size


def test_generation_evaluation_records_actual_output_and_expected_match():
    tokenizer = ByteBPETokenizer.train(["Hello there. A dog has four legs." * 8], vocab_size=300, chat_format=True)
    model = VelveteenLM(ModelConfig(
        vocab_size=tokenizer.vocab_size, context_length=16, d_model=32, n_layers=1, n_heads=4,
    ))
    report = evaluate_generations(
        model,
        tokenizer,
        [{"id": "dog-legs", "category": "question_answering", "messages": [
            {"role": "user", "content": "How many legs does a dog have?"},
        ], "expected": "four"}],
        seed=3,
        max_new_tokens=3,
        top_k=10,
    )
    output = report["outputs"][0]
    assert output["case_id"] == "dog-legs"
    assert isinstance(output["response"], str)
    assert output["generated_tokens"] <= 3
    assert "exact_match" in output
    assert report["category_metrics"]["question_answering"]["cases"] == 1


def test_multi_turn_evaluation_uses_the_model_generated_prior_turn():
    tokenizer = ByteBPETokenizer.train(["My name is Mira. Your name is Mira." * 8], vocab_size=300, chat_format=True)
    model = VelveteenLM(ModelConfig(
        vocab_size=tokenizer.vocab_size, context_length=16, d_model=32, n_layers=1, n_heads=4,
    ))
    report = evaluate_sessions(
        model,
        tokenizer,
        [{"id": "retention", "category": "context_retention", "user_messages": [
            "My name is Mira.", "What is my name?",
        ], "expected_responses": ["Mira", "Mira"]}],
        seed=5,
        max_new_tokens=2,
        top_k=10,
    )
    turns = report["outputs"][0]["turns"]
    assert len(turns) == 2
    assert turns[1]["messages"][1]["content"] == turns[0]["response"]
    assert turns[1]["messages"][-1]["content"] == "What is my name?"
