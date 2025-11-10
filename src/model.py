
from config import FLAGS
from saver import saver
from utils import MLP, OurTimer, get_save_path, _get_y_with_target

import torch
from torch_geometric.nn import TransformerConv, GraphConv
from torch_geometric.utils import scatter
from torch.nn import Parameter
from collections import OrderedDict, defaultdict
from torch import nn
import pandas as pd


class LorentzProjection(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.c = 1.0
        self.linear = torch.nn.Linear(in_dim, out_dim)
        self.norm_layer = torch.nn.LayerNorm(out_dim)
        self.temperature = nn.Parameter(torch.tensor(0.1))

    def expmap(self, x):

        x = x * self.temperature

        norm = torch.norm(x, dim=-1, keepdim=True)

        safe_norm = torch.clamp(norm, min=1e-6, max=5.0)
        x_dir = x / (safe_norm + 1e-6)


        exp_factor = torch.where(safe_norm < 1e-2, 1 + safe_norm ** 2 / 2 + safe_norm ** 4 / 24,  torch.cosh(safe_norm))
        return exp_factor * x_dir

    def forward(self, x):
        x = self.linear(x)
        x = self.norm_layer(x)
        return self.expmap(x)


class DynamicGate(nn.Module):
    def __init__(self, embed_dim, num_heads=2, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,

        )
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """输入x形状: [batch_size, embed_dim]"""

        x = x.unsqueeze(1)


        attn_out, _ = self.attn(
            query=x,
            key=x,
            value=x,
            need_weights=False
        )


        attn_out = attn_out.squeeze(1)
        x = self.norm(attn_out)
        x = self.proj(x)
        return self.sigmoid(x)

class Net(torch.nn.Module):
    def __init__(self, in_channels, edge_dim=7, num_types=5, D=64):
        super().__init__()
        self.target_list = FLAGS.target
        self.loss_fucntion = torch.nn.MSELoss()
        self.m = nn.Sequential(
            nn.Linear(in_channels, D),
            nn.GELU(),
            nn.Linear(D, D),
            nn.Softmax(dim=1)
        )
        self.m = torch.nn.Linear(in_channels, 20)

        self.hyper_proj = LorentzProjection(20, D)


        self.type_attention = nn.Sequential(
            nn.Linear(in_channels, 32),
            nn.Tanh(),
            nn.Linear(32, in_channels),
            nn.Softmax(dim=1)
        )
        self.type_mlp = torch.nn.Sequential(
            nn.LayerNorm(in_channels),
            nn.GELU(),
            nn.Linear(in_channels, D),
            nn.Linear(D, D * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(D * 2, D)
        )


        self.edge_encoder = torch.nn.Sequential(
            torch.nn.Linear(edge_dim, D * 2),
            torch.nn.GELU(),
            nn.Dropout(0.1),
            torch.nn.Linear(D * 2, D),
            torch.nn.LayerNorm(D)
        )

        self.convs = torch.nn.ModuleList()
        self.pre_norms = torch.nn.ModuleList()
        for _ in range(4):
            self.pre_norms.append(torch.nn.LayerNorm(D))
            conv = TransformerConv(
                D, D,
                edge_dim=D,
                heads=4,
                concat=False,
                dropout=0.1
            )
            self.convs.append(conv)






        self.gates = torch.nn.ModuleList([
            DynamicGate(embed_dim=D)
            for _ in range(4)
        ])


        if D > 64:
            hidden_channels = [D // 2, D // 4, D // 8, D // 16, D // 32]
        else:
            hidden_channels = [D // 2, D // 4, D // 8]

        self.MLPs = nn.ModuleDict()
        for target in self.target_list:
            self.MLPs[target] = MLP(D, 1, activation_type=FLAGS.activation,
                                    hidden_channels=hidden_channels,
                                    num_hidden_lyr=len(hidden_channels))

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        x = self.m(x)

        x = self.hyper_proj(x)

        attn_weights = self.type_attention(data.x)
        selected_features = (data.x * attn_weights)
        type_emb = self.type_mlp(selected_features)
        x = x + 0.5 * type_emb


        edge_emb = self.edge_encoder(edge_attr)

        for i, (pre_norm, conv, gate) in enumerate(zip(self.pre_norms, self.convs, self.gates)):
            x_normalized = pre_norm(x)
            x_trans = conv(x_normalized, edge_index, edge_attr=edge_emb)
            alpha = gate(x_trans)


            x = x + alpha * x_trans
            x = nn.functional.dropout(x, p=0.1, training=self.training)








        graph_emb = scatter(x, data.batch, dim=0, reduce='mean')

        out_dict = OrderedDict()
        total_loss = 0
        out_embed = graph_emb

        loss_dict = {}
        for target_name in self.target_list:

            out = self.MLPs[target_name](out_embed)
            y = _get_y_with_target(data, target_name)
            target = y.view((len(y), 1))
            if FLAGS.loss == 'RMSE':
                loss = torch.sqrt(self.loss_fucntion(out, target))
            elif FLAGS.loss == 'MSE':
                loss = self.loss_fucntion(out, target)
            else:
                raise NotImplementedError()
            out_dict[target_name] = out
            total_loss += loss
            loss_dict[target_name] = loss


        return out_dict, total_loss, loss_dict