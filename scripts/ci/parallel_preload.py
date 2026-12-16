"""Preload read-only libraries for CPU-limited, same-host Linux test workers."""
import torch
from velveteen.parallel_network import Channel

torch.set_num_threads(1)
# Import the lazily loaded optimizer modules before creating independent workers.
torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))])
