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
