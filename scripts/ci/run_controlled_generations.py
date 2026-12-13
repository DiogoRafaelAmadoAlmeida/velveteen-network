"""Run three real training rounds locally with two independent signing identities."""
from pathlib import Path
import tempfile
import torch
from velveteen.dataset import prepare_dataset, load_prepared_dataset
from velveteen.identity import create_identity
from velveteen.config import TrainingConfig
from velveteen.federation import create_contribution, aggregate_contributions
from velveteen.generations import ActiveModelRegistry
from velveteen.server import ModelRuntime
torch.set_num_threads(2)
root = Path(tempfile.mkdtemp(prefix='velveteen-rounds-'))
print(root, flush=True)
keys = [root / f'key-{i}' for i in range(2)]
members = {create_identity(key)['agent_id'] for key in keys}
data = []
for i in range(3):
    text = root / f'text-{i}.txt'
    text.write_text('\n\n'.join((f'Lesson {i + 1}, example {j + 1}. A beacon signals a route through the harbour. The keeper lights the beacon when the ships come home. Ships follow the light towards shelter, and the keeper records the arrival in book {j + 1}.' for j in range(12))))
    path = root / f'dataset-{i}'
    prepare_dataset(text, path, f'Original synthetic harbour lesson {i + 1}', 'CC0-1.0')
    data.append(path)
registries = [ActiveModelRegistry(root / f'active-{i}.json') for i in range(2)]
seed = Path('artifacts/seed-run')
ids = [load_prepared_dataset(data[2]).manifest['dataset_id']]
for registry in registries:
    registry.initialize(seed, members, ids)
for generation in range(1, 4):
    base = Path(registries[0].read()['active']['run'])
    bundles = [root / f'update-{generation}-{i}' for i in range(2)]
    for i in range(2):
        create_contribution(base_run=base, dataset_dir=data[i], identity_path=keys[i], output_dir=bundles[i], training_config=TrainingConfig(steps=5, batch_size=2, num_threads=2, warmup_steps=1, eval_interval=5, eval_batches=1, checkpoint_interval=5, seed=17 + i), agent_name=f'Controlled validator {i + 1}')
    candidate = root / f'candidate-{generation}'
    aggregate_contributions(base_run=base, contribution_dirs=bundles, trusted_agent_ids=members, evaluation_dataset_dir=data[2], output_dir=candidate, max_regression=0)
    envelopes = [registry.evaluate_and_sign(candidate, key, [data[2]], bundles) for registry, key in zip(registries, keys)]
    assert envelopes[0]['manifest'] == envelopes[1]['manifest']
    for registry in registries:
        result = registry.activate(candidate, envelopes[0]['manifest'], [x['approval'] for x in envelopes])
        runtime = ModelRuntime.load(Path(registry.read()['active']['run']))
        assert runtime.metadata['checkpoint_id'] == result['checkpoint_id']
        runtime.generate('The beacon', max_new_tokens=1, temperature=1.0, top_k=1, top_p=1.0, seed=17)
    assert registries[0].read()['active'] == registries[1].read()['active']
    print('ROUND', generation, result['checkpoint_id'], result['parent_model_id'], result['model_id'], envelopes[0]['approval']['losses'], flush=True)
