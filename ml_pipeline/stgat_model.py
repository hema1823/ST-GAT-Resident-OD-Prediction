"""The ST-GAT architecture: graph attention in space, convolution in time.

The design follows the thesis directly. Urban OD demand has two kinds of
structure, and the model uses a different mechanism for each:

  Spatial  Which zones influence this zone, and how strongly, changes with the
           hour — a residential zone drives a business district at 09:00 and
           barely at all at 14:00. A graph *convolution* would fix those
           weights in the adjacency matrix. A graph *attention* layer learns
           them per input instead, which is the model's central claim.

  Temporal 1-D convolutions slide over the time axis. Stacking two layers with
           kernel size 3 gives a receptive field of 5 intervals (2.5 hours), so
           the network sees short bursts and longer build-ups at once.

Shape walkthrough for one sample (N zones, T input steps, H hidden units):

    input          [N, T, 2]       outflow and inflow per zone per step
    per step t     [N, 2] -> GAT1 -> [N, H*heads] -> GAT2 -> [N, H]
    stacked        [N, H, T]       spatial features re-assembled along time
    temporal conv  [N, H, T]       same length (padding=1 preserves it)
    last step      [N, H]          the most recent representation
    output         [N, pred_len]   forecast outflow for each horizon step

Taking only the last timestep is deliberate: after two convolutions it already
summarises the whole window, and it keeps the output head small.
"""

import torch
import torch.nn as nn
from torch_geometric.nn import GATConv


class STGAT(nn.Module):
    """Spatio-Temporal Graph Attention Network for OD flow forecasting.

    Args:
        in_channels: features per node per timestep (2: outflow, inflow).
        hidden_channels: width of the hidden representation.
        out_channels: forecast horizon — one output per predicted interval.
        num_heads: attention heads in the first GAT layer. Multiple heads let
            the layer attend to several neighbourhood patterns at once; their
            outputs are concatenated, so layer 2 receives hidden*heads inputs.
        dropout: applied inside the attention layers and between them.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()

        # ── Spatial branch: two graph attention layers ───────────────────────
        self.gat1 = GATConv(
            in_channels, hidden_channels, heads=num_heads, dropout=dropout, concat=True
        )
        # concat=False averages the heads so the output width stays hidden_channels.
        self.gat2 = GATConv(
            hidden_channels * num_heads, hidden_channels, heads=1, dropout=dropout, concat=False
        )

        # ── Temporal branch: two 1-D convolutions over the time axis ─────────
        # padding=1 with kernel_size=3 keeps the sequence length unchanged.
        self.temporal_conv1 = nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.temporal_conv2 = nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.batch_norm1 = nn.BatchNorm1d(hidden_channels)
        self.batch_norm2 = nn.BatchNorm1d(hidden_channels)

        # ── Output head ──────────────────────────────────────────────────────
        self.fc_out = nn.Linear(hidden_channels, out_channels)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight=None) -> torch.Tensor:
        """Forecast the next `out_channels` intervals for every node.

        Args:
            x: node features, shape [num_nodes, seq_len, in_channels].
            edge_index: graph connectivity in COO format, shape [2, num_edges].
            edge_weight: accepted for interface compatibility; the attention
                mechanism learns its own weights and ignores this.

        Returns:
            Tensor of shape [num_nodes, out_channels].
        """
        seq_len = x.shape[1]

        # Apply the shared spatial encoder independently at each timestep.
        spatial_steps = []
        for t in range(seq_len):
            h = x[:, t, :]                       # [N, in_channels]
            h = self.relu(self.gat1(h, edge_index))
            h = self.dropout(h)
            h = self.relu(self.gat2(h, edge_index))
            spatial_steps.append(h)              # [N, hidden]

        # [N, hidden, seq_len] — channels before length, as Conv1d expects.
        spatial = torch.stack(spatial_steps, dim=2)

        temporal = self.relu(self.batch_norm1(self.temporal_conv1(spatial)))
        temporal = self.relu(self.batch_norm2(self.temporal_conv2(temporal)))

        last_step = temporal[:, :, -1]           # [N, hidden]
        return self.fc_out(last_step)            # [N, out_channels]
