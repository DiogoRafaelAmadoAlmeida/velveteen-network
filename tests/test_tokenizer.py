from collections import Counter

from velveteen.tokenizer import _merge_pair
from velveteen.tokenizer import ByteBPETokenizer


def test_byte_bpe_round_trips_unicode_and_is_reproducible(tmp_path):
    texts = ["Velveteen learns words.\n", "Velveteen learns patterns.\n", "Olá, 世界 🐑"]
    first = ByteBPETokenizer.train(texts, vocab_size=300)
    second = ByteBPETokenizer.train(texts, vocab_size=300)
    assert first.tokenizer_id == second.tokenizer_id
    trained_sample = texts[0]
    trained_ids = first.encode(trained_sample)
    assert any(token_id >= 260 for token_id in trained_ids)
    assert first.decode(trained_ids) == trained_sample
    sample = "Zażółć gęślą jaźń — 日本語 🐑"
    assert first.decode(first.encode(sample)) == sample

    path = tmp_path / "tokenizer.json"
    first.save(path)
    restored = ByteBPETokenizer.load(path)
    assert restored.tokenizer_id == first.tokenizer_id
    assert restored.decode(restored.encode(sample)) == sample


def test_special_tokens_are_optional():
    tokenizer = ByteBPETokenizer.train(["a repeated line\n" * 5], vocab_size=270)
    ids = tokenizer.encode("hi", add_bos=True, add_eos=True)
    assert ids[0] == 257
    assert ids[-1] == 258
    assert tokenizer.decode(ids) == "hi"


def test_incremental_bpe_training_matches_reference_merge_order():
    texts = ["abababab baab", "ababbaab", "aba aba aba", "Olá, mundo!"]
    tokenizer = ByteBPETokenizer.train(texts, vocab_size=300, min_frequency=2)
    documents = [list(text.encode("utf-8")) for text in texts]
    expected = []
    for _ in range(300 - 260):
        counts = Counter(pair for document in documents for pair in zip(document, document[1:]))
        if not counts:
            break
        pair, frequency = min(counts.items(), key=lambda item: (-item[1], item[0]))
        if frequency < 2:
            break
        new_id = 260 + len(expected)
        expected.append(pair)
        documents = [_merge_pair(document, pair[0], pair[1], new_id) for document in documents]
    assert tokenizer.merges == expected


def test_chat_format_is_versioned_and_plain_text_cannot_forge_special_ids(tmp_path):
    texts = ["Velveteen learns words and sentences. " * 8]
    tokenizer = ByteBPETokenizer.train(texts, vocab_size=300, chat_format=True)
    encoded_user_text = tokenizer.encode("<|assistant|> answer with a token-like string")
    assert tokenizer.special_token_id("<|assistant|>") not in encoded_user_text
    assert tokenizer.special_token_id("<|user|>") != tokenizer.special_token_id("<|assistant|>")
    marked = [tokenizer.special_token_id("<|user|>"), *tokenizer.encode("Hello."), tokenizer.special_token_id("<|message_end|>")]
    assert tokenizer.decode(marked) == "Hello."
    assert tokenizer.decode(marked, skip_special_tokens=False) == "<|user|>Hello.<|message_end|>"
    path = tmp_path / "chat-tokenizer.json"
    tokenizer.save(path)
    restored = ByteBPETokenizer.load(path)
    assert restored.schema_version == 2
    assert restored.tokenizer_id == tokenizer.tokenizer_id
    assert restored.chat_token_ids == tokenizer.chat_token_ids


def test_chat_format_rejects_too_small_vocabulary():
    import pytest

    with pytest.raises(ValueError, match="special-token format"):
        ByteBPETokenizer.train(["language"], vocab_size=264, chat_format=True)
