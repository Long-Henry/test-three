import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch.nn import MultiheadAttention
from torch.distributions import Categorical

# ---------------------------
# 局部图——GNN——自注意力
# 传输矩阵——MLP——自注意力
# 动作——GRU
# 局部图、传输矩阵——交叉注意力
# （局部图、传输矩阵）、动作——交叉注意力
# ---------------------------
# DEVICE = "cuda:0"  # 强制使用GPU（需确保CUDA可用）
# DEVICE = "cpu"     # 强制使用CPU
class Agent_one(nn.Module):
    def __init__(self, agent_id, node_emb, node_emb_dim, hidden_dim1, hidden_dim2, n_t_dim, device, m=64, max_ns=200):
        super().__init__()
        self.agent_id = agent_id
        self.device = torch.device(device)
        # 1. 图节点GNN
        self.gcn = GCNConv(node_emb_dim, hidden_dim1).to(self.device)  # 输入维度1（节点索引），输出维度d

        # 2. 传输矩阵投影
        self.t_proj = nn.Sequential(
            nn.Linear(n_t_dim, hidden_dim2),
            nn.ReLU(),
            nn.Linear(hidden_dim2, hidden_dim1)
        ).to(self.device)

        # 3. 动作嵌入与GRUCell（单步输入）
        self.action_embedding = node_emb.to(self.device)  # 动作空间为节点索引（0~max_ns-1）
        self.gru = nn.GRUCell(node_emb_dim, hidden_dim1).to(self.device)
        self.gru_hidden_emb = None

        # 4.自注意力模型
        self.graph_attn = MultiheadAttention(hidden_dim1, num_heads=4, dropout=0.1).to(self.device)
        self.t_attn = MultiheadAttention(hidden_dim1, num_heads=4, dropout=0.1).to(self.device)

        # 5. 交叉注意力模型
        self.cross_graph_t_attn = MultiheadAttention(hidden_dim1, num_heads=4, dropout=0.1).to(self.device)
        self.cross_graph_t_action_attn = MultiheadAttention(hidden_dim1, num_heads=4, dropout=0.1).to(self.device)

        # 6. 策略与价值网络头
        self.policy_head = nn.Linear(hidden_dim1, max_ns).to(self.device)  # 输出动作概率
        self.value_head = nn.Linear(hidden_dim1, 1).to(self.device)  # 输出状态价值

        # 7. 可学习的初始隐藏状态（元学习参数）
        self.init_hidden = nn.Parameter(torch.zeros(m, device=self.device))

    def forward(self, adj,trans_matrix, action_idx, h_prev=None):
        """确保所有输入数据已在指定设备上"""

        # 1. 局部子图GCN编码
        h_graph = self.gcn(self.action_embedding, adj)
        h_graph = h_graph.unsqueeze(1)
        h_graph_attn, _ = self.graph_attn(h_graph, h_graph, h_graph)

        # 2. 传输矩阵处理
        h_trans = self.t_proj(trans_matrix)
        h_trans = h_trans.unsqueeze(1)
        h_trans_attn, _ = self.t_attn(h_trans, h_trans, h_trans)

        # 3. 子图与传输矩阵混合
        h_graph_trans_attn, _ = self.cross_graph_t_attn(h_trans_attn, h_graph_attn, h_graph_attn)

        # 4. 处理动作与GRU隐藏状态
        action_emb = self.action_embedding(action_idx).unsqueeze(0)
        if self.gru_hidden_emb is None:
            self.gru_hidden_emb = action_emb  # 首次调用时直接赋值为action_emb，但action_emb的维度可能与 GRU 隐藏状态不匹配（如action_emb是嵌入维度，而 GRU 隐藏状态是hidden_dim1*2）
        h_action = self.gru(action_emb, self.gru_hidden_emb)  # (1, m)
        self.gru_hidden_emb = h_action

        # 5. 融合特征并输出
        state, _ = self.cross_graph_t_action_attn(h_action, h_graph_trans_attn, h_graph_trans_attn)
        return state


# ---------------------------
# 多智能体元学习器
# ---------------------------
class MultiAgentMetaLearner:
    def __init__(self, num_agents, node_emb, node_emb_dim, hidden_dim1, hidden_dim2, n_t_dim, max_ns=200):
        self.num_agents = num_agents
        self.node_emb = node_emb  # 共享嵌入层（可选）
        self.meta_agents = nn.ModuleList([
            Agent_one(
                agent_id=i,
                node_emb=node_emb,
                node_emb_dim=node_emb_dim,
                hidden_dim1=hidden_dim1,
                hidden_dim2=hidden_dim2,
                n_t_dim=n_t_dim,
                max_ns=max_ns
            )
            for i in range(num_agents)
        ])
        self.meta_optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        self.device = torch.device(DEVICE)
        self.to(self.device)

    def parameters(self):
        """返回所有智能体的可训练参数"""
        return [p for agent in self.meta_agents for p in agent.parameters()]

    def to(self, device):
        """将所有智能体移至指定设备"""
        for agent in self.meta_agents:
            agent.to(device)
        return self

    def meta_train_step(self, tasks):
        """元训练步骤：每个任务对应一个智能体"""
        meta_loss = 0.0
        for task_idx, task in enumerate(tasks):
            agent = self.meta_agents[task_idx]
            fast_agent = Agent_one(agent.agent_id, **agent.state_dict())  # 复制参数
            fast_optimizer = torch.optim.SGD(fast_agent.parameters(), lr=0.1)

            # 快速适应阶段（k步更新）
            for _ in range(5):
                adj, trans, target = task.sample_step()
                policy, value, _ = fast_agent(adj, trans, target)
                loss = self.compute_loss(policy, target)
                fast_optimizer.zero_grad()
                loss.backward()
                fast_optimizer.step()

            # 元损失计算（测试任务）
            final_adj, final_trans, final_target = task.final_test()
            with torch.no_grad():
                final_policy, _, _ = fast_agent(final_adj, final_trans, final_target)
                meta_loss += self.compute_loss(final_policy, final_target)

        meta_loss /= len(tasks)
        meta_loss.backward()
        self.meta_optimizer.step()
        return meta_loss.item()

    @staticmethod
    def compute_loss(policy_logits, target_action):
        """策略损失函数"""
        dist = Categorical(logits=policy_logits)
        action = dist.sample()
        reward = (action == target_action).float()
        return -dist.log_prob(action) * reward - 0.1 * dist.entropy()


# ---------------------------
# 模拟多智能体任务（每个智能体对应一个任务）
# ---------------------------
class MultiAgentTask:
    def __init__(self, agent_id, n_s):
        self.agent_id = agent_id
        self.n_s = n_s
        self.device = torch.device(DEVICE)

    def sample_step(self):
        """生成智能体专属任务数据"""
        adj = torch.randint(0, 2, (self.n_s, self.n_s), device=self.device, dtype=torch.float32)
        trans = torch.randn(self.n_s, 30, device=self.device)  # 假设n_t=30
        target = torch.randint(0, self.n_s, (1,), device=self.device)
        return adj, trans, target

    def final_test(self):
        """生成测试数据"""
        adj = torch.randint(0, 2, (self.n_s + 5, self.n_s + 5), device=self.device, dtype=torch.float32)
        trans = torch.randn(self.n_s + 5, 30, device=self.device)
        target = torch.randint(0, self.n_s + 5, (1,), device=self.device)
        return adj, trans, target


# ---------------------------
# 训练与测试流程
# ---------------------------
if __name__ == "__main__":
    # 共享嵌入层（可选，用于参数共享场景）
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    node_emb = nn.Embedding(200, 64)  # 节点索引范围0-199，嵌入维度64

    # 初始化多智能体元学习器（3个独立智能体）
    meta_learner = MultiAgentMetaLearner(
        num_agents=3,
        node_emb=node_emb,
        node_emb_dim=64,
        hidden_dim1=64,
        hidden_dim2=128,
        n_t_dim=30,
        max_ns=100
    )

    # 模拟3个智能体的任务（每个智能体处理不同节点数的图）
    tasks = [
        MultiAgentTask(agent_id=0, n_s=15),
        MultiAgentTask(agent_id=1, n_s=20),
        MultiAgentTask(agent_id=2, n_s=25)
    ]

    # 元训练循环
    for epoch in range(2000):
        loss = meta_learner.meta_train_step(tasks)
        if epoch % 200 == 0:
            print(f"Epoch {epoch}, Meta Loss: {loss:.4f}")

    # 测试新任务（智能体0处理n_s=18的图）
    test_agent = meta_learner.meta_agents[0]
    test_task = MultiAgentTask(agent_id=0, n_s=18)

    # 快速适应（2步更新）
    for _ in range(2):
        adj, trans, target = test_task.sample_step()
        policy, value, _ = test_agent(adj, trans, target)
        loss = meta_learner.compute_loss(policy, target)
        # 注：实际应用中需使用元学习器的优化器或独立优化器

    # 执行动作
    with torch.no_grad():
        final_adj, final_trans, _ = test_task.final_test()
        policy, _, _ = test_agent(final_adj, final_trans, torch.tensor([0], device=DEVICE))
        action = Categorical(logits=policy).sample()
        print(f"Agent 0 Action: {action.item()}")

