# Research and technology review

Reviewed on 2026-12-10. This is an initial scoping review, not a systematic literature review. It separates existing techniques from open hypotheses for Velveteen.

## Dependency selection

- PyTorch 2.15.0 was the latest stable release found in the official release feed on 2026-12-10; its PyPI metadata includes a CPython 3.12 manylinux 2.28 x86-64 wheel. The project pins the matching CPU wheel (2.15.0+cpu) for the initial machine. Official install guidance supports Python 3.10–3.14 and Linux with glibc 2.28 or newer; this host's runtime compatibility was checked during setup.
- NumPy 2.5.5 was the latest stable release (the 2.6.0 release candidate was not selected) and provides CPython 3.12 Linux wheels. It is included because the Safetensors PyTorch binding uses NumPy when serializing tensors.
- Safetensors 0.8.0 is pinned and its Python ABI3 wheel supports Python 3.12. It avoids pickle-based tensor checkpoints.
- Holochain 0.7.2 is installed on this host. The official 0.7 compatibility table supports the 0.7 core/CLI, HDK 0.7, and HDI 0.8 series; the upgrade guide documents HDK 0.7.1 and HDI 0.8.1. An initial build with those direct pins exposed duplicate `WasmError` types because the dependency graph resolved some transitive Holochain crates to 0.7.2. Phase 2 therefore pins HDK 0.7.2 and HDI 0.8.2 to align with the host's 0.7.2 type family; native tests and WASM compilation pass with this set. This is a build result for this toolchain, not a general compatibility claim. The 0.8 core line is not selected.

## Foundations

- FedAvg (McMahan et al., AISTATS 2017) averages locally trained model updates to reduce communication rounds in decentralized-data settings. It is an important baseline, but the original setup uses a server/round coordinator and assumes compatible model parameters. It does not by itself address trust, poisoning, or privacy leakage.
- Decentralized SGD (Lian et al., NeurIPS 2017) and CHOCO-SGD (Koloskova et al., ICML 2019) study optimization over neighbor graphs using gossip/consensus exchange. Convergence depends on graph and data assumptions; an open volunteer network with churn and adversarial updates needs separate empirical and security work.
- Asynchronous decentralized SGD relaxes synchronization but introduces staleness and weighting issues. DiLoCo and OpenDiLoCo reduce cross-site communication through infrequent outer updates. INTELLECT-1 reports a large distributed run using PRIME/DiLoCo and a custom low-bandwidth reduction; that is evidence that internet-scale training is technically possible with substantial infrastructure, capable GPUs, coordination software, and operational work. It does not demonstrate a coordinator-free Holochain protocol.
- DisTrO is a family of communication-efficient optimizer research, including DeMo. It targets optimizer communication reduction, not agent identity or model provenance.
- Petals demonstrates collaborative inference and fine-tuning by serving parts of existing large models across peers. This differs from training a new foundation model from random initialization.
- Bittensor uses incentive mechanisms and validator scores for subnet work; its design is a market/competition mechanism, not a deterministic shared model lineage.
- Gensyn's stated system combines distributed execution, verification, peer-to-peer communication, and decentralized coordination. Verification of execution and quality evaluation are separate from proving a contribution improves a model.
- Holochain describes agents authoring source-chain data, with DNAs/zomes and peer validation. A hApp runs on participants' devices. This suits signed metadata and local agency; DHT records should not be treated as a global consensus log for mutable model state.

## Continued training, merging, and forgetting

- Catastrophic forgetting is a known challenge in sequential learning. Elastic Weight Consolidation (Kirkpatrick et al., PNAS 2017) uses parameter-importance penalties in a task sequence; it is one method to compare, not a blanket solution for language-model continual pretraining.
- SISA (Bourtoule et al., IEEE S&P 2021) changes training through sharding, isolation, slicing, and aggregation to make some deletion requests cheaper through selective retraining. The paper's setting does not imply that deleting a checkpoint or applying an update rollback removes learned information from every model branch or participant.
- TIES-Merging shows that independently fine-tuned model deltas can interfere and studies trimming, sign election, and merge steps. Model merging requires careful compatibility and evaluation. Independently trained random branches may not have aligned representations, so naive parameter averaging is an experimental risk.
- LoRA is a parameter-efficient fine-tuning mechanism. Velveteen may test adapters as optional branch contributions after a from-scratch foundation model exists; an adapter is not a substitute for foundation training.

## Protocol choices to compare

1. Local-only SGD baseline on a fixed, openly licensed corpus.
2. FedAvg-style synchronous rounds with explicit node weighting as a simple reference implementation.
3. Peer-to-peer gossip or decentralized SGD with a fixed graph and deterministic mixing matrices.
4. Local SGD / DiLoCo-style infrequent outer synchronization for heterogeneous bandwidth.
5. Asynchronous updates with declared staleness caps and branch ancestry.
6. Parameter deltas versus optimizer/gradient exchange; full update provenance; update compression.
7. Full-model updates versus adapters for later experiments.

Evaluation must track validation loss, token throughput, communication bytes, wall time, synchronization cost, contributor churn, per-node compute, and regression/retention performance. Compare network training against matched local-only token and compute budgets. A two-node demo is a protocol test, not evidence of scalable or statistically superior learning.

## Security and research gaps

- Cryptographic signatures bind an identity key to a manifest, and content hashes detect changed bytes. Neither proves how training was performed nor that submitted validation is truthful.
- Local data staying on-device reduces direct data movement but does not prevent memorization or inference from gradients/updates. Differential privacy, secure aggregation, or trusted execution each change utility, communication, and trust assumptions and require measurement.
- Sybil resistance and reputation are open governance questions. Reputation can be gamed, and identity uniqueness is not implied by public keys.
- Model evaluation should be independently reproducible and include backdoor/poisoning probes, non-finite tensor rejection, bounded update norms, resource limits, and regression suites.
- Branching and rollback improve auditability and reversibility of artifact selection. They do not establish complete unlearning.

## Originality boundary

Existing work already covers federated averaging, gossip optimization, low-communication distributed training, collaborative inference, contribution incentives, model merging, and continual learning. Velveteen's combination of from-scratch foundation training with agent-centric authored provenance and reversible local branches is a project design direction. Any originality claim requires a broader search and a peer-reviewed comparison. No first-of-its-kind claim is made.

## Primary and official references

- McMahan et al., FedAvg, AISTATS 2017: https://proceedings.mlr.press/v54/mcmahan17a.html
- Lian et al., D-PSGD, NeurIPS 2017: https://papers.nips.cc/paper/2017/hash/f75526659f31040afeb61cb7133e4e6d-Abstract.html
- Koloskova et al., CHOCO-SGD, ICML 2019: https://proceedings.mlr.press/v97/koloskova19a.html
- Lian et al., AD-PSGD, ICML 2018: https://proceedings.mlr.press/v80/lian18a.html
- Jaghouar et al., INTELLECT-1 Technical Report: https://arxiv.org/abs/2412.01152
- NousResearch DisTrO repository: https://github.com/NousResearch/DisTrO
- Borzunov et al., Petals: https://arxiv.org/abs/2209.01188
- Yadav et al., TIES-Merging, NeurIPS 2023: https://proceedings.neurips.cc/paper_files/paper/2023/hash/1644c9af28ab7916874f6fd6228a9bcf-Abstract-Conference.html
- Kirkpatrick et al., EWC, PNAS 2017: https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101/
- Bourtoule et al., SISA, IEEE S&P 2021: https://arxiv.org/abs/1912.03817
- Gensyn documentation: https://docs.gensyn.ai/
- Bittensor documentation: https://www.bittensor.com/docs/
- Holochain 0.7 compatibility table: https://developer.holochain.org/resources/compatibility/holochain-0.7/
- Holochain release history: https://github.com/holochain/holochain/releases
- Holochain 0.6→0.7 upgrade guide: https://developer.holochain.org/resources/upgrade/upgrade-holochain-0.7/
- Holochain validation guide: https://developer.holochain.org/build/validation/
- Holochain entry types and paths guides: https://developer.holochain.org/build/entries/ and https://developer.holochain.org/build/links-paths-and-anchors/
- Holochain Build Guide and application structure: https://developer.holochain.org/build/
- PyTorch install documentation: https://pytorch.org/get-started/locally/
- PyTorch 2.15 release notes: https://pytorch.org/blog/pytorch-2-15-release-blog/
- NumPy release history: https://numpy.org/news/index
- Safetensors documentation: https://docs.rs/safetensors/latest/safetensors/
