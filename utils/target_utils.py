import numpy as np
import copy
import torch
import dgl
import torch.nn.functional as F
import scipy.sparse as sp
import random
import json,os
import barycenter.GromovWassersteinFramework as Gwl
import barycenter.GromovWassersteinGraphToolkit as GwGt
from typing import List, Dict, Tuple
from gensim.models import Word2Vec


def setup_seed(seed):
    dgl.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

class GraphEnv(object):

    def __init__(self,dataset, train_rate, device):
        self.device = torch.device("cuda") if device == "gpu" else "cpu"
        self.dataset = dataset
        self.graph1, self.graph2 = dataset.split('_')
        self.train_rate = train_rate
        train_anchor_file = "/home/amax/longziqi/graph_data/GAlign_data/structure/" + self.dataset + "/dictionaries/node,split=" + str(
            self.train_rate) + ".train.dict"
        test_anchor_file = "/home/amax/longziqi/graph_data/GAlign_data/structure/" + self.dataset + "/dictionaries/node,split=" + str(
            self.train_rate) + ".test.dict"
        self.train_anchor = np.loadtxt(train_anchor_file, dtype=int)
        self.test_anchor = np.loadtxt(test_anchor_file, dtype=int)
        self.test_anchor = self.test_anchor[:2]
        self.g1, self.g2 = self.load_data()

        self.degree_average = (self.g2.in_degrees().float().mean().ceil().item() + self.g1.in_degrees().float().mean().ceil().item())//2
        self.total_test_nodes_g1 = self.g1.ndata['test_mask'].sum().item()
        self.total_test_nodes_g2 = self.g2.ndata['test_mask'].sum().item()

    def load_adj(self,graph):
        graph_file = "/home/amax/longziqi/graph_data/GAlign_data/structure/" + self.dataset + "/" + graph + "/G.json"
        with open(graph_file, 'r') as file:
            data = json.load(file)
        links = data['links']
        links_num = len(links)
        nodes = data['nodes']
        nodes_num = len(nodes)
        edges = np.zeros((links_num, 2), dtype=int)
        for i in range(links_num):
            edges[i][0] = links[i]["source"]
            edges[i][1] = links[i]["target"]
        edge_weights = np.ones(links_num, dtype=int)
        graph1_adj_matrix = sp.csr_matrix((edge_weights, (edges[:, 0], edges[:, 1])), shape=(nodes_num, nodes_num))
        return graph1_adj_matrix

    def load_data(self):
        graph1_adj_matrix = self.load_adj(self.graph1)
        graph2_adj_matrix = self.load_adj(self.graph2)
        g1 = dgl.DGLGraph(graph1_adj_matrix.nonzero())
        g2 = dgl.DGLGraph(graph2_adj_matrix.nonzero())

        train_mask = self.train_anchor
        test_mask = self.test_anchor
        temp = torch.zeros(g1.number_of_nodes(), dtype=torch.bool)
        temp[train_mask[:,0]] = True
        g1.ndata['train_mask'] = temp
        temp = torch.zeros(g1.number_of_nodes(), dtype=torch.bool)
        temp[test_mask[:,0]] = True
        g1.ndata['test_mask'] = temp

        temp = torch.zeros(g2.number_of_nodes(), dtype=torch.bool)
        temp[train_mask[:, 1]] = True
        g2.ndata['train_mask'] = temp
        temp = torch.zeros(g2.number_of_nodes(), dtype=torch.bool)
        temp[test_mask[:, 1]] = True
        g2.ndata['test_mask'] = temp
        return g1,g2

class DeepWalk:
    def __init__(self, graph: dgl.DGLGraph,target_node,target_node_origin_id,indicator,dataset,device,
                 num_walks: int = 10,
                 walk_length: int = 40,
                 embed_dim: int = 128,
                 window_size: int = 5,
                 workers: int = 4,
                 restart_prob: float = 0.0,
                 lambda_param: float = 1.0):
        """
        GPU 加速的 DeepWalk 图嵌入模型
        :param device: 'cuda' 或 'cpu' (默认 'cuda')
        """
        self.device = torch.device("cuda") if device == "gpu" else "cpu"
        self.graph = graph.to(self.device)  # 图数据移至 GPU
        self.num_walks = num_walks
        self.walk_length = walk_length
        self.embed_dim = embed_dim
        self.window_size = window_size
        self.workers = workers
        self.restart_prob = restart_prob
        self.lambda_param  = lambda_param
        self.indicator = indicator
        self.dataset = dataset
        self.total_nodes_num = self.graph.num_nodes()
        self.target_node = target_node
        self.target_node_origin_id = target_node_origin_id

        # 运行时生成的对象
        self.walks = None
        self.model = None
        self.embeddings = None  # 嵌入存储在 GPU
        self.node_dis = None
        self.cooccur = None  # 新增：纯频率列表（无节点ID）

    def generate_walks(self) -> list:
        """在 GPU 上生成随机游走序列"""
        nodes = self.graph.nodes().to(self.device)
        start_nodes = nodes.repeat(self.num_walks)

        # 使用 DGL GPU 加速的随机游走
        walks, _ = dgl.sampling.random_walk(
            self.graph,
            nodes=start_nodes,
            length=self.walk_length,
            restart_prob=self.restart_prob
        )

        # 移回 CPU 供 Gensim 处理 (Gensim 暂不支持 GPU)
        walks_cpu = walks.cpu()
        self.walks = [
            list(map(str, walk[walk != -1].tolist()))
            for walk in walks_cpu
        ]
        return self.walks

    def train(self, **kwargs) -> Word2Vec:
        save_path = './deepwalk/deepwalk_model/' + self.dataset + '_' + str(self.target_node_origin_id) + '_deepwalk.model'
        if os.path.exists(save_path):
            print(f"加载已有模型: {save_path}")
            self.model = Word2Vec.load(save_path)
            self._cache_embeddings()
            return self.model
        self.generate_walks()
        model_params = {
            "vector_size": self.embed_dim,
            "window": self.window_size,
            "min_count": 0,
            "sg": 1,
            "workers": self.workers,
            **kwargs
        }

        self.model = Word2Vec(
            sentences=self.walks,
            **model_params
        )
        self._cache_embeddings()
        self.save_model(save_path)

    def _cache_embeddings(self):
        """缓存嵌入到 GPU 张量"""
        node_ids = sorted([int(nid) for nid in self.model.wv.index_to_key], key=int)

        # 从 CPU 复制到 GPU
        self.embeddings = torch.stack([
            torch.FloatTensor(self.model.wv[str(nid)].copy()).to(self.device)
            for nid in node_ids
        ])

    def get_cooccurrence_frequency(self) -> list:
        """
        计算与目标节点共现的频率（同一序列出现即计数）
        :param target_node: 目标节点ID（整数）
        :return:
        """
        if self.walks==None:
            self.generate_walks()
        target_str = str(self.target_node.item())
        self.cooccur = np.ones(self.total_nodes_num, dtype=int)

        for walk in self.walks:
            if target_str in walk:
                for node in walk:
                    self.cooccur[int(node)] += 1  # 转换为整数ID
        self.walks = None
        return self.node_distribution()

    def node_distribution(self):
        nodedis = self.cooccur* np.exp(self.lambda_param * self.indicator)
        self.node_dis= nodedis/nodedis.sum()
        return self.node_dis.reshape(-1, 1)

    def get_embedding(self, node_id: int) -> torch.Tensor:
        """返回 GPU 上的嵌入张量"""
        if self.embeddings is None:
            self._cache_embeddings()
        return self.embeddings[node_id]

    def save_model(self, path: str):
        """保存模型（嵌入会自动移至 CPU 以便保存）"""
        if self.model is None:
            raise RuntimeError("没有训练好的模型可保存")
        self.model.save(path)

    @classmethod
    def load_model(cls, graph: dgl.DGLGraph, path: str, device: str = 'cuda'):
        """加载模型并迁移到指定设备"""
        instance = cls(graph, device=device)
        instance.model = Word2Vec.load(path)
        instance._cache_embeddings()  # 重新缓存到 GPU
        return instance


class MultiAgent_env():
    def __init__(self, test_anchors, g1, g2, dataset, device):
        #subgraph csr adj
        self.subgraph = {}
        subgraph_injected_one = {}
        subgraph_injected_two = {}

        # store the neighbor id of injected nodes
        self.injected_neighborid = {}
        injected_neighborid_one = {}
        injected_neighborid_two = {}

        #target nodes id in original graph
        self.target_nodeid = {}
        target_nodeid_one = {}
        target_nodeid_two = {}

        #the original graph
        self.g1 = g1
        self.g2 = g2

        #the anchors of target subgraph
        self.indicator = {}
        indicator_one = {}
        indicator_two = {}

        # the origin id
        self.origin_id = {}
        origin_id_one = {}
        origin_id_two = {}

        # the target nodes id in subgraph
        self.subgraph_target_id = {}
        subgraph_target_id_one = {}
        subgraph_target_id_two = {}

        # the embedding of subgraph node
        self.subgraph_deepwalk = {}
        subgraph_deepwalk_one = {}
        subgraph_deepwalk_two = {}

        # the id of the injected nodes in subgraph
        self.inject_node_subid = {}
        inject_node_subid_one = {}
        inject_node_subid_two = {}

        # the action mask ,also means how much node here
        # self.action_mask = {}
        # action_mask_one = {}
        # action_mask_two = {}
        self.max_node_num_of_subgraph = 0

        self.id_mapping = []

        for test_anchor in test_anchors:
            print('正在处理：',test_anchor)
            origin_g1 = copy.deepcopy(g1)
            origin_g2 = copy.deepcopy(g2)
            target_node_one = test_anchor[0]
            target_node_two = test_anchor[1]
            self.id_mapping.append(['g1',target_node_one])
            self.id_mapping.append(['g2', target_node_two])

            #initi the target nodes and the neighbor of the injected nodes
            target_nodeid_one[str(target_node_one)] = target_node_one
            target_nodeid_two[str(target_node_two)] = target_node_two

            # the neighbors of injected node
            injected_neighborid_one[str(target_node_one)] = [target_node_one]
            injected_neighborid_two[str(target_node_two)] = [target_node_two]

            # get target node subgraphs
            subgraph_one, target_node_subindex_one, sub_nodes_origin_id_one, subgraph_indicator_one = self.subgraph_2_hop(
                origin_g1, target_node_one)
            subgraph_two, target_node_subindex_two, sub_nodes_origin_id_two, subgraph_indicator_two = self.subgraph_2_hop(
                origin_g2, target_node_two)
            #inject one node
            subgraph_one, origin_inject_node_id_one = self.inject_node(subgraph_one, target_node_subindex_one)
            subgraph_two, origin_inject_node_id_two = self.inject_node(subgraph_two, target_node_subindex_two)
            # 简化逻辑，避免重复写 num_nodes()，同时修正笔误
            current_pair_max = max(subgraph_one.num_nodes(), subgraph_two.num_nodes())
            if current_pair_max > self.max_node_num_of_subgraph:
                self.max_node_num_of_subgraph = current_pair_max

            # action_mask_one[str(target_node_one)] = torch.ones(subgraph_one.num_nodes())
            # action_mask_two[str(target_node_two)] = torch.ones(subgraph_two.num_nodes())
            # action_mask_one[origin_inject_node_id_one] = 0
            # action_mask_two[origin_inject_node_id_two] = 0


            inject_node_subid_one[str(target_node_one)] = origin_inject_node_id_one
            inject_node_subid_two[str(target_node_two)] = origin_inject_node_id_two
            subgraph_injected_one[str(target_node_one)] = subgraph_one #.adjacency_matrix(scipy_fmt='csr')#scipy_fmt='csr'
            subgraph_injected_two[str(target_node_two)] = subgraph_two #.adjacency_matrix(scipy_fmt='csr')
            indicator_one[str(target_node_one)] = subgraph_indicator_one
            indicator_two[str(target_node_two)] = subgraph_indicator_two
            origin_id_one[str(target_node_one)] = sub_nodes_origin_id_one #tensor([2,7,9,6])子图id 0对应原图id 2，子图id 1对应原图id 7.
            origin_id_two[str(target_node_two)] = sub_nodes_origin_id_two
            subgraph_target_id_one[str(target_node_one)] = target_node_subindex_one
            subgraph_target_id_two[str(target_node_two)] = target_node_subindex_two

            # deepwalk
            subg1_walk = DeepWalk(subgraph_one, target_node_subindex_one, target_node_one, subgraph_indicator_one, dataset + "_one", device)
            subg1_walk.train()
            subg2_walk = DeepWalk(subgraph_two, target_node_subindex_two, target_node_two, subgraph_indicator_two, dataset + "_two", device)
            subg2_walk.train()
            subgraph_deepwalk_one[str(target_node_one)] = subg1_walk
            subgraph_deepwalk_two[str(target_node_two)] = subg2_walk

        self.subgraph['g1'] = subgraph_injected_one
        self.subgraph['g2'] = subgraph_injected_two
        self.injected_neighborid['g1'] = injected_neighborid_one
        self.injected_neighborid['g2'] = injected_neighborid_two
        self.target_nodeid['g1'] = target_nodeid_one
        self.target_nodeid['g2'] = target_nodeid_two
        self.subgraph_target_id['g1'] = subgraph_target_id_one
        self.subgraph_target_id['g2'] = subgraph_target_id_two
        self.indicator['g1'] = indicator_one
        self.indicator['g2'] = indicator_two
        self.origin_id['g1'] = origin_id_one
        self.origin_id['g2'] = origin_id_two
        self.subgraph_deepwalk['g1'] = subgraph_deepwalk_one
        self.subgraph_deepwalk['g2'] = subgraph_deepwalk_two
        self.inject_node_subid['g1'] = inject_node_subid_one
        self.inject_node_subid['g2'] = inject_node_subid_two



    def inject_node(self, g, target_node):
        inject_node_index = g.num_nodes()
        g = dgl.add_nodes(g, 1)
        g = self.wire_edge(g, inject_node_index, target_node)
        return g, inject_node_index

    def wire_edge(self, g, nid, dst):
        g = dgl.add_edges(g, torch.tensor([dst, nid]).to(g.device), \
                          torch.tensor([nid, dst]).to(g.device))
        return g

    def subgraph_2_hop(self, g, target_node):
        sub_g, target_node_index = dgl.khop_in_subgraph(g, target_node, 2)
        sub_nodes_index = sub_g.ndata[dgl.NID]  # sub_g.ndata[dgl.NID] 获取子图节点对应的原图节点 ID。
        indicator = np.zeros(sub_g.num_nodes()+1)
        for i in range(len(sub_nodes_index)):
            if g.ndata['train_mask'][sub_nodes_index[i]]:
                indicator[i] = 1
        return sub_g, target_node_index, sub_nodes_index, indicator

    def gini_coefficient(self, x: np.ndarray) -> float:
        """
        计算一维向量的基尼系数

        Parameters:
            x (np.ndarray): 输入的一维向量 (shape: [n, ] 或 [n, 1])

        Returns:
            float: 基尼系数 (范围 [0, 1])
        """
        # 转换为浮点型一维数组
        x = np.asarray(x, dtype=np.float64).flatten()

        # 处理特殊情况
        n = x.size
        if n == 0:
            raise ValueError("输入向量不能为空")
        if np.all(x == 0):
            return 0.0  # 全零视为完全均匀

        # 计算所有两两元素的绝对差之和
        diff_matrix = np.abs(x[:, None] - x[None, :])  # 广播生成 n x n 矩阵
        total_diff = np.sum(diff_matrix)

        # 计算均值
        mean = np.mean(x)

        # 计算基尼系数
        gini = total_diff / (2 * n ** 2 * mean)
        return 1 - gini

    def gaussian_similarity(self, x, y, sigma=1.0):
        squared_distance = np.sum((x - y) ** 2)
        return np.exp(-squared_distance / (2 * sigma ** 2))

    def get_reward(self, trans_matr, test_anchors, basic_rewards=0, alpha=1.0, sigma=1.0):
        i=0
        reward = []
        for test_anchor in test_anchors:
            target_node_one = test_anchor[0]
            target_node_two = test_anchor[1]
            neighbors_one = self.subgraph['g1'][str(target_node_one)].neighbors(self.subgraph_target_id['g1'][str(target_node_one)]).tolist()
            neighbors_two = self.subgraph['g2'][str(target_node_two)].neighbors(self.subgraph_target_id['g2'][str(target_node_two)]).tolist()
            tran_one = trans_matr[i]
            tran_two = trans_matr[i + 1]
            target_tran_one = tran_one[self.subgraph_target_id['g1'][str(target_node_one)]]
            target_tran_two = tran_two[self.subgraph_target_id['g2'][str(target_node_two)]]
            reward_one = alpha * self.gini_coefficient(target_tran_one)
            reward_two = alpha * self.gini_coefficient(target_tran_two)
            dis = 0
            for j in neighbors_one:
                dis = dis + self.gaussian_similarity(target_tran_one, tran_one[j], sigma)
            reward_one = reward_one + dis / len(neighbors_one)
            dis = 0
            for j in neighbors_two:
                dis = dis + self.gaussian_similarity(target_tran_two, tran_two[j], sigma)
            reward_two = reward_two + dis / len(neighbors_two)
            reward.append(reward_one)
            reward.append(reward_two)
            i = i + 2
        final_reward = torch.tensor(reward)-basic_rewards
        return final_reward

    def barycenter(self, costs: Dict, probs: Dict, p_t: np.ndarray, weights: Dict = None) -> Tuple[List, List, List]:
        ot_hyperpara = {'loss_type': 'L2',  # the key hyperparameters of GW distance
                        'ot_method': 'proximal',
                        'beta': 0.025,
                        'outer_iteration': 2000,  # 可以调节
                        # outer, inner iteration, error bound of optimal transport
                        'iter_bound': 1e-30,
                        'inner_iteration': 2,
                        'sk_bound': 1e-30,
                        'node_prior': 1e3,
                        'max_iter': 4,  # iteration and error bound for calcuating barycenter
                        'cost_bound': 1e-26,
                        'update_p': False,  # optional updates of source distribution
                        'lr': 0,
                        'alpha': 0}
        _, trans, _ = Gwl.gromov_wasserstein_barycenter(costs, probs, p_t, ot_hyperpara, weights)
        for n in costs.keys():
            trans[n] = np.nan_to_num(trans[n], nan=0.0)
            if np.isnan(trans[n]).any():
                print("trans 包含 NaN:")  # 输出 True 或 False
                print(n)
        return trans

    def GetTrans(self, g1, g2, g1_dis, g2_dis):
        costs = {}
        costs[0] = g1.adjacency_matrix(scipy_fmt='csr')
        costs[1] = g2.adjacency_matrix(scipy_fmt='csr')
        probs = {}
        probs[0] = g1_dis
        probs[1] = g2_dis
        num_node_min = np.inf
        for k in costs.keys():
            if num_node_min > costs[k].shape[0]:
                num_node_min = costs[k].shape[0]
        p_t = GwGt.estimate_target_distribution(probs, num_node_min)
        trans = self.barycenter(costs, probs, p_t)
        return trans

    def make_step(self, actions, test_anchors):
        i=0
        for test_anchor in test_anchors:
            target_node_one = test_anchor[0]
            target_node_two = test_anchor[1]
            self.subgraph['g1'][str(target_node_one)] = self.wire_edge(self.subgraph['g1'][str(target_node_one)], self.subgraph_target_id['g1'][str(target_node_one)], actions[i])
            self.injected_neighborid['g1'][str(target_node_one)].append(self.origin_id['g1'][str(target_node_one)][actions[i]])
            self.subgraph_deepwalk['g1'][str(target_node_one)].graph = self.subgraph['g1'][str(target_node_one)]
            i = i + 1
            self.subgraph['g2'][str(target_node_two)] = self.wire_edge(self.subgraph['g2'][str(target_node_two)],self.subgraph_target_id['g2'][str(target_node_two)], actions[i])
            self.injected_neighborid['g2'][str(target_node_two)].append(self.origin_id['g2'][str(target_node_two)][actions[i]])
            self.subgraph_deepwalk['g1'][str(target_node_one)].graph = self.subgraph['g1'][str(target_node_one)]
            i = i + 1















