import methods.GromovWassersteinGraphToolkit as GwGt
import pickle
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")

# 加载数据
with open('data/PPI_syn_database.pkl', 'rb') as f:
    database = pickle.load(f)

# 定义最优传输超参数
num_iters = 4000
ot_dict = {
    'loss_type': 'L2',  # the key hyperparameters of GW distance
    'ot_method': 'proximal',
    'beta': 0.025,
    'outer_iteration': num_iters,
    # outer, inner iteration, error bound of optimal transport
    'iter_bound': 1e-30,
    'inner_iteration': 2,
    'sk_bound': 1e-30,
    'node_prior': 1e3,
    'max_iter': 5,  # iteration and error bound for calcuating barycenter
    'cost_bound': 1e-26,
    'update_p': False,  # optional updates of source distribution
    'lr': 0,
    'alpha': 0
}
for N in [2]:
# for N in [2, 3, 4, 5]:
    print(f'match {N + 1} graphs')

    # 准备数据
    costs = {}
    probs = {}
    idx2nodes = {}
    for i in range(N + 1):
        costs[i] = database['costs'][i]
        probs[i] = database['probs'][i]
        idx2nodes[i] = database['idx2nodes'][i]

    # 估计目标分布
    num_node_min = np.inf
    for k in costs.keys():
        if num_node_min > costs[k].shape[0]:
            num_node_min = costs[k].shape[0]
    p_t = GwGt.estimate_target_distribution(probs, num_node_min)

    time_s = time.time()
    ot_dict['outer_iteration'] = num_iters
    # 调用 indrect_graph_matching 进行多图匹配
    set_idx, set_name, set_confidence = GwGt.indrect_graph_matching(
        costs, probs, p_t, idx2nodes, ot_dict, weights=None)
    runtime = time.time() - time_s
    print(f'-- Matching {N + 1} graphs, time = {runtime:.2f}sec')

    # 整理匹配结果
    pairs = []
    num_nodes = len(database['idx2nodes'][0])
    for i in range(num_nodes):
        tmp = []
        for j in range(N + 1):
            for pair in set_name:
                if pair[0] == database['idx2nodes'][0][i]:
                    tmp.append(pair[j])
        if len(tmp) == N + 1:
            pairs.append(tmp)

    # 计算评估指标
    nca = 0
    nc1 = 0
    for sets in pairs:
        tmp = 0
        for n in range(N):
            if sets[n] == sets[n + 1]:
                tmp += 1
        if tmp == N:
            nca += 1

        tmp = 0
        for n in range(N):
            for m in range(n + 1, N + 1):
                if sets[n] == sets[m]:
                    tmp = 1
                    break
        if tmp == 1:
            nc1 += 1

    print(f'NC@1={nc1 / num_nodes * 100:.4f}, NC@All={nca / num_nodes * 100:.4f}')