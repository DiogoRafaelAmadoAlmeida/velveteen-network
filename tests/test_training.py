import json

import pytest
import torch
from safetensors.torch import load_file

from velveteen.checkpoint import load_checkpoint, read_checkpoint_metadata
from velveteen.config import ModelConfig, TrainingConfig
from velveteen.dataset import load_prepared_dataset, prepare_dataset
from velveteen.model import VelveteenLM
from velveteen.tokenizer import ByteBPETokenizer
from velveteen.training import Trainer


def test_training_checkpoint_recovery_and_resume(tmp_path):
    text = tmp_path / "seed.txt"
    text.write_text(
        "First paragraph contains a little repeated learning text.\n\n"
        "Second paragraph contains a little repeated learning text.\n\n"
        "Third paragraph explains tokens and model updates.\n\n"
        "Fourth paragraph explains checkpoints and validation.\n",
        encoding="utf-8",
    )
    prepare_dataset(text, tmp_path / "dataset", "test fixture", "CC0-1.0")
    dataset = load_prepared_dataset(tmp_path / "dataset")
    tokenizer = ByteBPETokenizer.train(dataset.train_documents, vocab_size=280)
    model_config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=8,
        d_model=32,
        n_layers=1,
        n_heads=4,
    )
    run_dir = tmp_path / "run"
    tokenizer.save(run_dir / "tokenizer.json")
    first_config = TrainingConfig(
        steps=1,
        batch_size=2,
        warmup_steps=1,
        eval_interval=1,
        eval_batches=1,
        checkpoint_interval=1,
        seed=3,
        num_threads=1,
    )
    first = Trainer(VelveteenLM(model_config), dataset, tokenizer, run_dir, first_config)
    with pytest.raises(TimeoutError, match="time budget"):
        first.run(deadline=0)
    assert first.global_step == 0
    result = first.run()
    assert result["step"] == 1
    assert result["tokens_processed"] == 16
    assert result["cumulative_tokens_processed"] == 16
    assert 1 <= result["unique_documents_processed"] <= len(dataset.train_documents)
    assert result["document_coverage_complete"] is (result["unique_documents_processed"] == result["training_documents_available"])
    assert (run_dir / "dataset_manifest.json").is_file()
    assert (run_dir / "latest.json").is_file()
    assert json.loads((run_dir / "training-progress.json").read_text())[
        "unique_documents_processed"
    ] == result["unique_documents_processed"]
    checkpoint_dir, metadata = read_checkpoint_metadata(run_dir)
    assert metadata["tokenizer_id"] == tokenizer.tokenizer_id
    assert checkpoint_dir.is_dir()

    resumed_config = TrainingConfig(
        steps=2,
        batch_size=2,
        warmup_steps=1,
        eval_interval=1,
        eval_batches=1,
        checkpoint_interval=1,
        seed=3,
        num_threads=1,
    )
    resumed = Trainer(VelveteenLM(model_config), dataset, tokenizer, run_dir, resumed_config, resume=True)
    resumed_result = resumed.run()
    assert resumed_result["step"] == 2
    assert resumed_result["cumulative_tokens_processed"] == 32
    assert resumed_result["unique_documents_processed"] >= result["unique_documents_processed"]
    assert resumed_result["document_coverage_complete"] is (resumed_result["unique_documents_processed"] == resumed_result["training_documents_available"])

    recovered = VelveteenLM(model_config)
    torch.manual_seed(999)
    load_checkpoint(run_dir, recovered, expected_tokenizer_id=tokenizer.tokenizer_id)
    runtime_state = load_file(str(read_checkpoint_metadata(run_dir)[0] / "runtime.safetensors"))
    assert torch.equal(torch.get_rng_state(), runtime_state["torch_global_rng_state"])
    assert recovered.parameter_count() == model_config.vocab_size * model_config.d_model + sum(
        p.numel() for p in recovered.parameters() if p is not recovered.token_embedding.weight
    )
    latest_checkpoint_dir, _ = read_checkpoint_metadata(run_dir)
    model_file = latest_checkpoint_dir / "model.safetensors"
    model_file.write_bytes(model_file.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        load_checkpoint(run_dir, VelveteenLM(model_config), expected_tokenizer_id=tokenizer.tokenizer_id)


@pytest.mark.parametrize("short_partition", ["training", "validation"])
def test_training_rejects_short_partition_before_creating_run(tmp_path, short_partition):
    from velveteen.dataset import PreparedDataset

    tokenizer = ByteBPETokenizer.train(["Training text"], vocab_size=280)
    documents = {"training": ["A substantial paragraph " * 20], "validation": ["Other text " * 20]}
    documents[short_partition] = ["A"]
    counts = [len(tokenizer.encode_documents(documents[key])) for key in ("training", "validation")]
    dataset = PreparedDataset(documents["training"], documents["validation"], {})
    model = VelveteenLM(ModelConfig(
        vocab_size=tokenizer.vocab_size, context_length=64, d_model=32, n_layers=1, n_heads=4,
    ))
    run = tmp_path / "run"
    with pytest.raises(ValueError, match=f"at least 65 tokens.*training {counts[0]}, validation {counts[1]}"):
        Trainer(model, dataset, tokenizer, run, TrainingConfig())
    assert not run.exists()
