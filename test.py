# -*-coding:utf-8-*-
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 放在所有导入语句之前
import time
import torch
from model.PPO import PPO
import utils.target_utils as utl
from utils.config import get_args
from model.agent import Agent_one as statemodel
from scipy.sparse import csr_matrix, lil_matrix
import os
from concurrent.futures import ProcessPoolExecutor
import warnings

warnings.filterwarnings('ignore')

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def pad_adjacency_matrix(g, target_dim):
    matrix = g.adjacency_matrix(scipy_fmt='csr')
    rows, cols = matrix.shape
    padded = lil_matrix((target_dim, target_dim), dtype=matrix.dtype)
    padded[:rows, :cols] = matrix
    return padded.tocsr()


def action_mask_init(multi_agent_env, test_anchor, max_length):
    node_num_one = multi_agent_env.subgraph['g1'][str(test_anchor[0])].num_nodes()
    node_num_two = multi_agent_env.subgraph['g2'][str(test_anchor[1])].num_nodes()
    mask_one = torch.zeros(1, max_length)
    mask_two = torch.zeros(1, max_length)
    mask_one[0, node_num_one - 1:] = 1
    mask_two[0, node_num_two - 1:] = 1
    return mask_one, mask_two


def get_padEmb_actionMask_actonEmb(graph_env, multi_agent_env, max_length):
    nodes_emb = []
    action_emb_gru = []
    action_masks = []
    for test_anchor in graph_env.test_anchor:
        action_mask1, action_mask2 = action_mask_init(multi_agent_env, test_anchor, max_length)
        action_masks.append(action_mask1)
        action_masks.append(action_mask2)
        emb1 = multi_agent_env.subgraph_deepwalk['g1'][str(test_anchor[0])].embeddings
        emb2 = multi_agent_env.subgraph_deepwalk['g2'][str(test_anchor[1])].embeddings
        action_emb_gru.append(emb1[multi_agent_env.subgraph_target_id['g1'][str(test_anchor[0])]])
        action_emb_gru.append(emb2[multi_agent_env.subgraph_target_id['g2'][str(test_anchor[1])]])
        if emb1.shape[0] < max_length:
            padding = torch.zeros(max_length - emb1.shape[0], emb1.shape[1])
            emb1 = torch.cat([emb1, padding], dim=0)
        if emb2.shape[0] < max_length:
            padding = torch.zeros(max_length - emb2.shape[0], emb2.shape[1])
            emb2 = torch.cat([emb2, padding], dim=0)
        nodes_emb.append(emb1)
        nodes_emb.append(emb2)
    nodes_emb = torch.stack(nodes_emb, dim=0)
    action_emb_gru = torch.stack(action_emb_gru, dim=0)
    action_mask = torch.stack(action_masks, dim=0)
    return nodes_emb, action_emb_gru, action_mask


def get_padding_adj_transmatr(graph_env, multi_agent_env, max_length, max_workers=None):
    """
    并行化处理 test_anchor（基于 executor.map，严格保证顺序）
    功能与原串行代码完全一致，仅提升运行速度，不改变结果顺序
    Args:
        graph_env: 原图环境（含 test_anchor 列表）
        multi_agent_env: 多智能体环境（含子图、DeepWalk 数据等）
        max_length: Padding 目标长度
        max_workers: 最大进程数（默认 None，自动适配 CPU 核心数）
    Returns:
        trans_matr: Padding 后的传输矩阵 (2*N, max_length, D)，N 为 test_anchor 数量
        adj: Padding 后的邻接矩阵 (2*N, max_length, max_length)
    """
    # -------------------------- 并行 Worker 函数（处理单个锚点对）--------------------------
    task_count = len(graph_env.test_anchor)
    print(f"【主进程】待处理的 test_anchor 数量：{task_count}", flush=True)
    if task_count == 0:
        print("【主进程】警告：没有要处理的 test_anchor！", flush=True)
        return torch.tensor([]), torch.tensor([])

    # -------------------------- 并行 Worker 函数（关键修改：所有 print 加 flush=True）--------------------------
    def process_single_anchor(test_anchor):
        # 子进程第一个打印：确认任务开始（必输出）
        print(f"【子进程 {os.getpid()}】开始处理 test_anchor：{test_anchor}", flush=True)
        try:
            # 1. 获取 DeepWalk 共现频率（打印中间状态）
            print(f"【子进程 {os.getpid()}】正在获取 {test_anchor} 的共现频率", flush=True)
            g1_dis = multi_agent_env.subgraph_deepwalk['g1'][str(test_anchor[0])].get_cooccurrence_frequency()
            g2_dis = multi_agent_env.subgraph_deepwalk['g2'][str(test_anchor[1])].get_cooccurrence_frequency()

            # 2. 计算优化传输矩阵（打印中间状态）
            print(f"【子进程 {os.getpid()}】正在计算 {test_anchor} 的传输矩阵", flush=True)
            trans = multi_agent_env.GetTrans(
                multi_agent_env.subgraph['g1'][str(test_anchor[0])],
                multi_agent_env.subgraph['g2'][str(test_anchor[1])],
                g1_dis,
                g2_dis
            )
            print(f"【子进程 {os.getpid()}】完成 {test_anchor} 的传输矩阵计算", flush=True)

            # 3. 传输矩阵 Padding（与原逻辑一致）
            trans0 = torch.from_numpy(trans[0]).float()
            trans1 = torch.from_numpy(trans[1]).float()

            if trans0.shape[0] < max_length:
                padding = torch.zeros(max_length - trans0.shape[0], trans0.shape[1])
                trans0_padded = torch.cat([trans0, padding], dim=0)
            else:
                trans0_padded = trans0

            if trans1.shape[0] < max_length:
                padding = torch.zeros(max_length - trans1.shape[0], trans1.shape[1])
                trans1_padded = torch.cat([trans1, padding], dim=0)
            else:
                trans1_padded = trans1

            # 4. 邻接矩阵 Padding（复用原有函数）
            adj1 = pad_adjacency_matrix(multi_agent_env.subgraph['g1'][str(test_anchor[0])], max_length)
            adj2 = pad_adjacency_matrix(multi_agent_env.subgraph['g2'][str(test_anchor[1])], max_length)

            # 子进程最后一个打印：任务完成
            print(f"【子进程 {os.getpid()}】成功处理完 test_anchor：{test_anchor}", flush=True)
            return trans0_padded, trans1_padded, adj1, adj2
        except Exception as e:
            # 异常时也必须打印（flush=True）
            print(f"【子进程 {os.getpid()}】处理 test_anchor {test_anchor} 失败！错误：{str(e)}", flush=True)
            raise  # 抛出异常，主进程能捕获

    # -------------------------- 初始化进程池并并行执行 --------------------------
    if max_workers is None:
        max_workers = min(os.cpu_count() or 4, task_count)
    print(f"【主进程】启动 {max_workers} 个进程处理任务", flush=True)

    # 关键：用 list(results) 强制迭代，确保子进程真的执行（map 是惰性迭代，不迭代不执行）
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(process_single_anchor, graph_env.test_anchor))

    # -------------------------- 收集结果 --------------------------
    trans_matr = []
    adj = []
    for res in results:
        trans0_padded, trans1_padded, adj1, adj2 = res
        trans_matr.append(trans0_padded)
        trans_matr.append(trans1_padded)
        adj.append(adj1)
        adj.append(adj2)

    trans_matr = torch.stack(trans_matr, dim=0)
    adj = torch.stack(adj, dim=0)

    print(f"【主进程】所有任务处理完成！trans_matr 形状：{trans_matr.shape}，adj 形状：{adj.shape}", flush=True)
    return trans_matr, adj


def train(args, dataset, train_rate):
    """
    Given some stream of environments and a logger (tensorboard),
    (meta-)trains the policy.
    """
    start_time = time.time()
    best_iter_idx = 0
    device = args.device
    # logging file
    log_f = open(args.log_f_path + dataset + '_log.txt', "w+")
    graph_env = utl.GraphEnv(dataset, train_rate, device)
    # the length of the trajectories is
    edges_budget = graph_env.degree_average

    # initialize environments
    multi_agent_env = utl.MultiAgent_env(graph_env.test_anchor, graph_env.g1, graph_env.g2, dataset, device)
    # get the largest node num，所有子图中的最大节点数
    max_length = multi_agent_env.max_node_num_of_subgraph
    batch_size = graph_env.test_anchor.shape[0]
    state_model = statemodel(max_length, batch_size, args)
    agents = PPO(args, state_model, max_length, edges_budget)

    for iter_idx in range(args.num_updates):
        print("------------------------ iter_idx ------------------------", iter_idx)

        # -----------------initionlize-----------------
        # padding embedding and  action inition input  and action inition mask
        nodes_emb, action_emb_gru, action_mask = get_padEmb_actionMask_actonEmb(graph_env, multi_agent_env, max_length)
        # padding adj and optimized transport matrix
        trans_matr, adj = get_padding_adj_transmatr(graph_env, multi_agent_env, max_length)
        print('Get basic reward!!!!')
        basic_rewards = multi_agent_env.get_reward(trans_matr, graph_env.test_anchor, alpha=args.alpha,
                                                   sigma=args.sigma)
        print(basic_rewards)

        current_ep_reward = 0
        best_reward = 0

        # subgraphs_nodes_emb = multi_agent_env.agents_subgraph_embedding
        for step in range(edges_budget - 1):
            print(step)
            # get state_emb
            states_emb = state_model(nodes_emb, adj, trans_matr, action_emb_gru)
            # get action
            actions = agents.select_action(states_emb, action_mask)
            # take action
            multi_agent_env.make_step(actions, graph_env.test_anchor)
            # saving reward and is_terminals
            rewards = multi_agent_env.get_reward(trans_matr, graph_env.test_anchor, basic_rewards, args.alpha,
                                                 args.sigma)
            agents.buffer.rewards.append(rewards)
            current_ep_reward += torch.mean(rewards)
            log_f.write('{},{},{},{}\n'.format(iter_idx, step, torch.mean(rewards), current_ep_reward))
            log_f.flush()
        log_f.write('*' * 100 + '\n')
        log_f.flush()
        # ------------------Upadate parameters-----------------
        agents.update()

        # -----------------save model-------------------
        if current_ep_reward > best_reward:
            best_reward = current_ep_reward
            best_iter_idx = iter_idx
            agents.save("{}{}_{}.pth".format(args.model_save_path, dataset, 'ppo'),
                        "{}{}_{}.pth".format(args.model_save_path, dataset, 'stateModel'))
            log_f.write('*' * 200 + '\n')
            log_f.write('{},{}\n'.format(iter_idx, current_ep_reward))
            log_f.write('*' * 200 + '\n')
            log_f.flush()

        # clean up after update
        agents.buffer.clear()

        # initialize environments
        multi_agent_env = utl.MultiAgent_env(graph_env.test_anchor, graph_env.g1, graph_env.g2)


def main():
    args = get_args()
    datasets = ['douban_weibo']
    train_rate = 0.9
    for dataset in datasets:
        train(args, dataset, train_rate)


if __name__ == "__main__":
    main()
