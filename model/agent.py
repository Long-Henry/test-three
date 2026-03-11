import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from torch.nn import MultiheadAttention

# ---------------------------
# 局部图——GNN——自注意力
# 传输矩阵——MLP
# 动作——GRU
# 局部图、传输矩阵——拼接
# （局部图、传输矩阵）、动作——交叉注意力
# ---------------------------
# DEVICE = "cuda:0"  # 强制使用GPU（需确保CUDA可用）
# DEVICE = "cpu"     # 强制使用CPU
class Agent_one(nn.Module):
    def __init__(self, n_t_dim, batch_size, args):
        super().__init__()
        self.device = torch.device(args.device)
        # 1. 图节点GNN
        self.gcn = GCNConv(args.node_emb_dim, args.hidden_dim1_half).to(self.device)

        # 2. 传输矩阵投影
        self.t_proj = nn.Sequential(
            nn.Linear(n_t_dim, args.hidden_dim2),
            nn.ReLU(),
            nn.Linear(args.hidden_dim2, args.hidden_dim1_half)
        ).to(self.device)

        # 3. 动作嵌入与GRUCell（单步输入）
        self.gru_hidden_emb = torch.zeros(batch_size, 1, args.hidden_dim1).to(self.device)
        self.gru = nn.GRUCell(args.node_emb_dim, args.hidden_dim1).to(self.device)

        # 4.自注意力模型
        self.graph_attn = MultiheadAttention(args.hidden_dim1_half, num_heads=4, dropout=0.1).to(self.device)

        # 5. 交叉注意力模型
        self.cross_graph_t_action_attn = MultiheadAttention(args.hidden_dim1, num_heads=4, dropout=0.1).to(self.device)


    def forward(self, nodes_emb, adj, trans_matrix, action_emb):
        """确保所有输入数据已在指定设备上"""

        # 1. 局部子图GCN编码
        h_graph = self.gcn(nodes_emb, adj)
        h_graph_attn, _ = self.graph_attn(h_graph, h_graph, h_graph)

        # 2. 传输矩阵处理
        h_trans = self.t_proj(trans_matrix)

        # 3. 子图与传输矩阵混合
        h_graph_trans_attn, _ = torch.cat((h_graph_attn, h_trans), dim=2)

        # 4. 处理动作与GRU隐藏状态
        h_action = self.gru(action_emb, self.gru_hidden_emb)  # (1, m)
        self.gru_hidden_emb = h_action

        # 5. 融合特征并输出
        state, _ = self.cross_graph_t_action_attn(h_action, h_graph_trans_attn, h_graph_trans_attn)
        return state
