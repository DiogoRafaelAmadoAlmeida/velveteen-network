"""Reproducible local language metrics and genuine generation records."""

from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from typing import Any, Iterable

import torch

from .conversation import encode_chat_prompt
from .model import VelveteenLM
from .tokenizer import ByteBPETokenizer


def evaluate_next_token_loss(
    model: VelveteenLM,
    tokenizer: ByteBPETokenizer,
    documents: Iterable[str],
    *,
    batch_size: int = 4,
    maximum_tokens: int | None = None,
) -> dict[str, float | int]:
    if batch_size < 1:
        raise ValueError("evaluation batch size must be positive")
    documents = list(documents)
    utf8_bytes = sum(len(document.encode("utf-8")) for document in documents)
    token_ids = tokenizer.encode_documents(documents)
    if maximum_tokens is not None:
        if maximum_tokens < model.config.context_length + 1:
            raise ValueError("maximum token count is smaller than the configured context window")
        token_ids = token_ids[:maximum_tokens + 1]
    context = model.config.context_length
    windows: list[tuple[list[int], list[int]]] = []
    for start in range(0, len(token_ids) - 1, context):
        inputs = token_ids[start:start + context]
        targets = token_ids[start + 1:start + context + 1]
        if not inputs or len(inputs) != len(targets):
            continue
        windows.append((inputs, targets))
    if not windows:
        raise ValueError("evaluation dataset has fewer than two encoded tokens")

    previous_mode = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            batch = windows[start:start + batch_size]
            max_length = max(len(inputs) for inputs, _ in batch)
            inputs = torch.tensor([row[0] + [tokenizer.special_token_id("<|pad|>")] * (max_length - len(row[0])) for row in batch], dtype=torch.long)
            targets = torch.tensor([row[1] + [tokenizer.special_token_id("<|pad|>")] * (max_length - len(row[1])) for row in batch], dtype=torch.long)
            lengths = torch.tensor([len(row[0]) for row in batch], dtype=torch.long)
            logits = model(inputs).float()
            losses = torch.nn.functional.cross_entropy(
                logits.reshape(-1, model.config.vocab_size),
                targets.reshape(-1),
                reduction="none",
            ).reshape(len(batch), max_length)
            mask = torch.arange(max_length).unsqueeze(0) < lengths.unsqueeze(1)
            total_loss += float((losses * mask).sum())
            total_tokens += int(mask.sum())
    model.train(previous_mode)
    mean_loss = total_loss / total_tokens
    return {
        "tokens": total_tokens,
        "mean_negative_log_likelihood": mean_loss,
        "perplexity": math.exp(min(mean_loss, 80.0)),
        "utf8_bytes": utf8_bytes,
        "bits_per_byte": total_loss / (math.log(2.0) * max(utf8_bytes, 1)),
    }


def tokenizer_metrics(tokenizer: ByteBPETokenizer, documents: Iterable[str]) -> dict[str, float | int]:
    texts = list(documents)
    token_count = sum(len(tokenizer.encode(text)) for text in texts)
    word_count = sum(len(text.split()) for text in texts)
    character_count = sum(len(text) for text in texts)
    byte_count = sum(len(text.encode("utf-8")) for text in texts)
    return {
        "vocabulary_size": tokenizer.vocab_size,
        "byte_coverage_percent": 100.0,
        "words": word_count,
        "tokens": token_count,
        "tokens_per_word": token_count / max(word_count, 1),
        "characters_per_token": character_count / max(token_count, 1),
        "utf8_bytes_per_token": byte_count / max(token_count, 1),
    }


def _normalized_answer(text: str) -> str:
    words = re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)
    return " ".join(words)


def evaluate_generations(
    model: VelveteenLM,
    tokenizer: ByteBPETokenizer,
    cases: Iterable[dict[str, Any]],
    *,
    seed: int = 17,
    max_new_tokens: int = 48,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
) -> dict[str, Any]:
    generators: list[dict[str, Any]] = []
    metrics: dict[str, list[bool]] = defaultdict(list)
    previous_mode = model.training
    model.eval()
    for index, case in enumerate(cases):
        category = case.get("category", "uncategorized")
        messages = case.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"evaluation case {index} has no prompt messages")
        if tokenizer.chat_format:
            prompt_ids = encode_chat_prompt(messages, tokenizer)
            eos_ids = (
                tokenizer.special_token_id("<|message_end|>"),
                tokenizer.special_token_id("<|conversation_end|>"),
                tokenizer.special_token_id("<|eos|>"),
            )
        else:
            prompt = "\n".join(
                f"{'User' if message['role'] == 'user' else 'Velveteen'}: {message['content']}"
                for message in messages
            ) + "\nVelveteen:"
            prompt_ids = tokenizer.encode(prompt, add_bos=True)
            eos_ids = 258
        generator = torch.Generator(device="cpu").manual_seed(seed + index)
        started = time.perf_counter()
        generated = model.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=generator,
            eos_id=eos_ids,
        )
        inference_seconds = max(time.perf_counter() - started, 1e-9)
        response = tokenizer.decode(generated[len(prompt_ids):])
        generated_tokens = len(generated) - len(prompt_ids)
        row: dict[str, Any] = {
            "case_id": case.get("id", str(index)),
            "category": category,
            "messages": messages,
            "response": response,
            "seed": seed + index,
            "checkpoint_context_tokens": min(len(prompt_ids), model.config.context_length),
            "generated_tokens": generated_tokens,
            "inference_tokens_per_second": generated_tokens / inference_seconds,
        }
        expected = case.get("expected")
        if isinstance(expected, str):
            normalized_expected = _normalized_answer(expected)
            normalized_response = _normalized_answer(response)
            correct = normalized_expected == normalized_response
            contains = (
                normalized_expected in normalized_response.split(" ")
                if " " not in normalized_expected
                else normalized_expected in normalized_response
            )
            row["expected"] = expected
            row["exact_match"] = correct
            row["contains_expected"] = contains
            metrics[str(category)].append(correct)
        generators.append(row)
    model.train(previous_mode)
    category_metrics = {
        category: {
            "cases": len(values),
            "matches": sum(values),
            "accuracy": sum(values) / len(values),
        }
        for category, values in sorted(metrics.items())
    }
    return {
        "decoding": {"seed": seed, "max_new_tokens": max_new_tokens, "temperature": temperature, "top_k": top_k, "top_p": top_p},
        "scored_cases": sum(len(values) for values in metrics.values()),
        "category_metrics": category_metrics,
        "outputs": generators,
    }


def evaluate_sessions(
    model: VelveteenLM,
    tokenizer: ByteBPETokenizer,
    sessions: Iterable[dict[str, Any]],
    *,
    seed: int = 17,
    max_new_tokens: int = 48,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
) -> dict[str, Any]:
    outputs = []
    for session_index, session in enumerate(sessions):
        user_messages = session.get("user_messages")
        expected_responses = session.get("expected_responses", [])
        if not isinstance(user_messages, list) or not user_messages or not all(isinstance(item, str) for item in user_messages):
            raise ValueError(f"session {session_index} must contain one or more user messages")
        if expected_responses and (
            not isinstance(expected_responses, list)
            or len(expected_responses) != len(user_messages)
            or not all(isinstance(item, str) for item in expected_responses)
        ):
            raise ValueError(f"session {session_index} expected responses must match the user-message count")
        history: list[dict[str, str]] = []
        session_rows = []
        for turn, user_message in enumerate(user_messages):
            case: dict[str, Any] = {
                "id": f"{session.get('id', session_index)}:{turn + 1}",
                "category": session.get("category", "conversation"),
                "messages": [*history, {"role": "user", "content": user_message}],
            }
            if expected_responses:
                case["expected"] = expected_responses[turn]
            report = evaluate_generations(
                model,
                tokenizer,
                [case],
                seed=seed + session_index * 100 + turn,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            generated = report["outputs"][0]
            session_rows.append(generated)
            history.extend((
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": generated["response"]},
            ))
        outputs.append({"session_id": session.get("id", str(session_index)), "turns": session_rows})
    all_turns = [turn for session in outputs for turn in session["turns"]]
    scored = [turn for turn in all_turns if "expected" in turn]
    return {
        "sessions": len(outputs),
        "turns": len(all_turns),
        "scored_turns": len(scored),
        "exact_matches": sum(bool(turn.get("exact_match")) for turn in scored),
        "contains_matches": sum(bool(turn.get("contains_expected")) for turn in scored),
        "outputs": outputs,
    }
