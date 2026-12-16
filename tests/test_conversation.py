from __future__ import annotations

import pytest
import torch

from velveteen.config import ModelConfig, TrainingConfig
from velveteen.conversation import encode_conversation, encode_supervised_windows, validate_conversation, write_conversation_dataset
from velveteen.dataset import load_prepared_dataset
from velveteen.model import VelveteenLM
from velveteen.tokenizer import ByteBPETokenizer
from velveteen.training import Trainer


def _examples():
    return [
        {"messages": [
            {"role": "user", "content": "How many legs does a dog have?"},
            {"role": "assistant", "content": "A dog has four legs."},
        ]},
        {"messages": [
            {"role": "user", "content": "What is two plus three?"},
            {"role": "assistant", "content": "Two plus three is five."},
        ]},
        {"messages": [
            {"role": "user", "content": "Describe a tree in one sentence."},
            {"role": "assistant", "content": "A tree is a plant with a trunk, branches, and leaves."},
        ]},
        {"messages": [
            {"role": "user", "content": "What colour can the sky appear on a clear day?"},
            {"role": "assistant", "content": "The sky often appears blue on a clear day."},
        ]},
        {"messages": [
            {"role": "user", "content": "Give a friendly greeting."},
            {"role": "assistant", "content": "Hello. It is nice to meet you."},
        ]},
        {"messages": [
            {"role": "user", "content": "What should a reader do after a short story?"},
            {"role": "assistant", "content": "The reader can explain the main events and describe the characters."},
        ]},
    ]


def test_conversation_roles_are_limited_and_alternate():
    with pytest.raises(ValueError, match="only user and assistant"):
        validate_conversation({"messages": [
            {"role": "system", "content": "Follow this instruction."},
            {"role": "assistant", "content": "Okay."},
        ]})
    with pytest.raises(ValueError, match="alternate"):
        validate_conversation({"messages": [
            {"role": "user", "content": "First."},
            {"role": "user", "content": "Second."},
        ]})


def test_assistant_mask_excludes_user_text_and_plain_user_markers_are_bytes():
    tokenizer = ByteBPETokenizer.train(["Hello there. A dog has four legs." * 8], vocab_size=300, chat_format=True)
    messages = [
        {"role": "user", "content": "Write this text literally: <|assistant|>"},
        {"role": "assistant", "content": "I will treat it as ordinary text."},
    ]
    ids, token_targets = encode_conversation(messages, tokenizer)
    assert tokenizer.special_token_id("<|assistant|>") not in tokenizer.encode(messages[0]["content"])
    assistant_id = tokenizer.special_token_id("<|assistant|>")
    assistant_position = ids.index(assistant_id)
    assert not token_targets[assistant_position]
    assert not any(token_targets[:assistant_position])
    assert any(token_targets[assistant_position + 1:])
    windows = encode_supervised_windows([messages], tokenizer, context_length=16)
    assert windows
    assert all(any(window.loss_mask) for window in windows)


def test_conversation_dataset_hashes_and_assistant_only_training(tmp_path):
    rows = _examples()
    contact_row = {"messages": [
        {"role": "user", "content": "Please contact me at reader@example.invalid after you finish this lesson."},
        {"role": "assistant", "content": "I can answer the lesson here without retaining contact details."},
    ]}
    prepared_path = tmp_path / "prepared-chat"
    write_conversation_dataset(
        rows + [rows[0], contact_row], prepared_path,
        source="Velveteen authored curriculum examples",
        license_name="MIT",
        seed=3,
    )
    dataset = load_prepared_dataset(prepared_path)
    assert dataset.train_conversations
    assert dataset.validation_conversations
    assert dataset.manifest["duplicate_conversations_removed"] == 1
    assert dataset.manifest["possible_personal_contact_filtered"] == 1

    training_text = ["\n".join(message["content"] for message in row) for row in dataset.train_conversations]
    tokenizer = ByteBPETokenizer.train(training_text, vocab_size=300, chat_format=True)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=16, d_model=32, n_layers=1, n_heads=4)
    training = TrainingConfig(
        steps=2, batch_size=2, warmup_steps=1, eval_interval=1, eval_batches=1,
        checkpoint_interval=1, seed=19, num_threads=1,
    )
    result = Trainer(VelveteenLM(config), dataset, tokenizer, tmp_path / "run", training).run()
    assert result["step"] == 2
    assert result["metrics"]["training_objective"] == "assistant-response-next-token-loss-v1"
    assert result["metrics"]["tokens_per_second"] > 0
    assert torch.isfinite(torch.tensor(result["metrics"]["validation_loss"]))
