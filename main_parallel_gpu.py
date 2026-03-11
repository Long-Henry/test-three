import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 放在所有导入语句之前
import time
import torch
from model.PPO import PPO
import utils.target_utils as utl
from utils.config import get_args
from model.agent import Agent_one as statemodel
from scipy.sparse import csr_matrix, lil_matrix
from concurrent.futures import ProcessPoolExecutor
import warnings

warnings.filterwarnings('ignore')

# 全局设备配置（确保所有张量统一设备）
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def pad_adjacency_matrix(g, target_dim):
    """邻接矩阵 Padding（返回 Scipy csr_matrix → 后续转换为 Tensor）"""
    matrix = g.adjacency_matrix(scipy_fmt='csr')
    rows, cols = matrix.shape
    padded = lil_matrix((target_dim, target_dim), dtype=matrix.dtype)
    padded[:rows, :cols] = matrix
    return padded.tocsr()


def action_mask_init(multi_agent_env, test_anchor, max_length):
    """动作掩码初始化（补充设备一致性）"""
    node_num_one = multi_agent_env.subgraph['g1'][str(test_anchor[0])].num_nodes()
    node_num_two = multi_agent_env.subgraph['g2'][str(test_anchor[1])].num_nodes()
    # 关键：指定设备，避免 CPU/GPU 不兼容
    mask_one = torch.zeros(1, max_length, device=device)
    mask_two = torch.zeros(1, max_length, device=device)
    mask_one[0, node_num_one:] = 1  # 修正：原 node_num_one-1 可能导致多遮罩一个节点
    mask_two[0, node_num_two:] = 1
    return mask_one, mask_two


def get_padEmb_actionMask_actonEmb(graph_env, multi_agent_env, max_length):
    nodes_emb = []
    action_emb_gru = []
    action_masks = []
    # 定义目标设备（优先 GPU，无则 CPU，确保全局统一）
    target_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    for test_anchor in graph_env.test_anchor:
        action_mask1, action_mask2 = action_mask_init(multi_agent_env, test_anchor, max_length)
        action_masks.append(action_mask1)
        action_masks.append(action_mask2)
        emb1 = multi_agent_env.subgraph_deepwalk['g1'][str(test_anchor[0])].embeddings
        if emb1.device.type == "cpu" and target_device.type == "cuda":
            emb1 = emb1.to(target_device)

        emb2 = multi_agent_env.subgraph_deepwalk['g2'][str(test_anchor[1])].embeddings
        if emb2.device.type == "cpu" and target_device.type == "cuda":
            emb2 = emb2.to(target_device)

        target_id1 = multi_agent_env.subgraph_target_id['g1'][str(test_anchor[0])]
        target_id2 = multi_agent_env.subgraph_target_id['g2'][str(test_anchor[1])]
        act_emb1 = emb1[target_id1]
        act_emb2 = emb2[target_id2]
        action_emb_gru.append(act_emb1)
        action_emb_gru.append(act_emb2)

        if emb1.shape[0] < max_length:
            padding = torch.zeros(max_length - emb1.shape[0], emb1.shape[1], device=emb1.device)
            emb1 = torch.cat([emb1, padding], dim=0)
        else:
            emb1 = emb1[:max_length, :]

        if emb2.shape[0] < max_length:
            padding = torch.zeros(max_length - emb2.shape[0], emb2.shape[1], device=emb2.device)
            emb2 = torch.cat([emb2, padding], dim=0)
        else:
            emb2 = emb2[:max_length, :]

        nodes_emb.append(emb1)
        nodes_emb.append(emb2)

    # 最终兜底：确保所有输出张量在目标设备
    nodes_emb = torch.stack(nodes_emb, dim=0).to(target_device)
    action_emb_gru = torch.stack(action_emb_gru, dim=0).to(target_device)
    action_mask = torch.stack(action_masks, dim=0).to(target_device)
    return nodes_emb, action_emb_gru, action_mask

def process_single_anchor(test_anchor, multi_agent_env, max_length):
    """全局 Worker 函数（关键修改：Scipy 矩阵转 Tensor + 设备一致性）"""
    print(f"【子进程 {os.getpid()}】开始处理 test_anchor：{test_anchor}", flush=True)
    try:
        # 1. 获取共现频率
        g1_dis = multi_agent_env.subgraph_deepwalk['g1'][str(test_anchor[0])].get_cooccurrence_frequency()
        g2_dis = multi_agent_env.subgraph_deepwalk['g2'][str(test_anchor[1])].get_cooccurrence_frequency()

        # 2. 计算传输矩阵
        print(f"【子进程 {os.getpid()}】正在计算 {test_anchor} 的传输矩阵", flush=True)
        trans = multi_agent_env.GetTrans(
            multi_agent_env.subgraph['g1'][str(test_anchor[0])],
            multi_agent_env.subgraph['g2'][str(test_anchor[1])],
            g1_dis,
            g2_dis
        )
        print(f"【子进程 {os.getpid()}】完成 {test_anchor} 的传输矩阵计算", flush=True)

        # 3. 传输矩阵 Padding + 截断 + 设备对齐
        trans0 = torch.from_numpy(trans[0]).float().to(device)
        trans1 = torch.from_numpy(trans[1]).float().to(device)

        # 处理 trans0
        if trans0.shape[0] < max_length:
            padding = torch.zeros(max_length - trans0.shape[0], trans0.shape[1], device=device)
            trans0_padded = torch.cat([trans0, padding], dim=0)
        else:
            trans0_padded = trans0[:max_length, :]  # 截断

        # 处理 trans1
        if trans1.shape[0] < max_length:
            padding = torch.zeros(max_length - trans1.shape[0], trans1.shape[1], device=device)
            trans1_padded = torch.cat([trans1, padding], dim=0)
        else:
            trans1_padded = trans1[:max_length, :]  # 截断

        # 4. 邻接矩阵：Scipy csr_matrix → Tensor + Padding + 设备对齐
        adj_csr1 = pad_adjacency_matrix(multi_agent_env.subgraph['g1'][str(test_anchor[0])], max_length)
        adj_csr2 = pad_adjacency_matrix(multi_agent_env.subgraph['g2'][str(test_anchor[1])], max_length)

        # 关键修改2：Scipy 矩阵转 Tensor（必须，否则 torch.stack 报错）
        adj1 = torch.from_numpy(adj_csr1.toarray()).float().to(device)
        adj2 = torch.from_numpy(adj_csr2.toarray()).float().to(device)

        print(f"【子进程 {os.getpid()}】成功处理完 test_anchor：{test_anchor}", flush=True)
        return trans0_padded, trans1_padded, adj1, adj2
    except Exception as e:
        print(f"【子进程 {os.getpid()}】处理 test_anchor {test_anchor} 失败！错误：{str(e)}", flush=True)
        raise


def get_padding_adj_transmatr(graph_env, multi_agent_env, max_length, max_workers=None):
    """并行处理邻接矩阵和传输矩阵（核心修改：移除 lambda，拆分参数）"""
    task_count = len(graph_env.test_anchor)
    print(f"【主进程】待处理的 test_anchor 数量：{task_count}", flush=True)
    if task_count == 0:
        print("【主进程】警告：没有要处理的 test_anchor！", flush=True)
        return torch.tensor([], device=device), torch.tensor([], device=device)

    # 关键修改3：拆分参数为 3 个独立可迭代对象（无 lambda 解包）
    anchors = graph_env.test_anchor  # 第一个参数：所有 test_anchor
    envs = [multi_agent_env] * task_count  # 第二个参数：重复 task_count 次的 env
    max_lengths = [max_length] * task_count  # 第三个参数：重复 task_count 次的 max_length

    # 初始化进程池
    if max_workers is None:
        max_workers = min(os.cpu_count() or 4, task_count)

    # 关键修改4：直接传递 3 个可迭代对象，executor.map 自动对应参数
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(process_single_anchor, anchors, envs, max_lengths))

    # 收集结果
    trans_matr = []
    adj = []
    for res in results:
        trans0_padded, trans1_padded, adj1, adj2 = res
        trans_matr.append(trans0_padded)
        trans_matr.append(trans1_padded)
        adj.append(adj1)
        adj.append(adj2)

    # 堆叠并移到目标设备
    trans_matr = torch.stack(trans_matr, dim=0).to(device)
    adj = torch.stack(adj, dim=0).to(device)

    print(f"【主进程】所有任务处理完成！trans_matr 形状：{trans_matr.shape}，adj 形状：{adj.shape}", flush=True)
    return trans_matr, adj


def train(args, dataset, train_rate):
    """训练主函数（补充设备配置和潜在 Bug 修复）"""
    start_time = time.time()
    best_iter_idx = 0
    args.device = device  # 确保 args 中的设备与全局一致
    log_f = open(args.log_f_path + dataset + '_log.txt', "w+")

    # 初始化图环境
    graph_env = utl.GraphEnv(dataset, train_rate, device)
    edges_budget = graph_env.degree_average  # 轨迹长度

    # 初始化多智能体环境（补充设备参数）
    multi_agent_env = utl.MultiAgent_env(graph_env.test_anchor, graph_env.g1, graph_env.g2, dataset, device)
    max_length = multi_agent_env.max_node_num_of_subgraph  # 最大节点数（用于 Padding）
    batch_size = graph_env.test_anchor.shape[0]

    # 初始化模型（移到目标设备）
    state_model = statemodel(max_length, batch_size, args).to(device)
    agents = PPO(args, state_model, max_length, edges_budget)

    for iter_idx in range(args.num_updates):
        print("------------------------ iter_idx ------------------------", iter_idx)

        # 1. 获取 Padding 后的嵌入、掩码、邻接矩阵、传输矩阵
        nodes_emb, action_emb_gru, action_mask = get_padEmb_actionMask_actonEmb(graph_env, multi_agent_env, max_length)
        trans_matr, adj = get_padding_adj_transmatr(graph_env, multi_agent_env, max_length)

        # 2. 计算基础奖励
        print('Get basic reward!!!!')
        basic_rewards = multi_agent_env.get_reward(trans_matr, graph_env.test_anchor, alpha=args.alpha,
                                                   sigma=args.sigma)
        print(f"基础奖励均值：{torch.mean(basic_rewards).item()}", flush=True)

        current_ep_reward = 0.0
        best_reward = -float('inf')  # 初始化最佳奖励为负无穷（避免初始值为0的误判）

        # 3. 轨迹采样（每步执行动作）
        for step in range(edges_budget - 1):
            print(f"Step: {step}", flush=True)
            # 获取状态嵌入
            states_emb = state_model(nodes_emb, adj, trans_matr, action_emb_gru)
            # 选择动作
            actions = agents.select_action(states_emb, action_mask)
            # 执行动作
            multi_agent_env.make_step(actions, graph_env.test_anchor)
            # 计算奖励
            rewards = multi_agent_env.get_reward(trans_matr, graph_env.test_anchor, basic_rewards, args.alpha,
                                                 args.sigma)
            agents.buffer.rewards.append(rewards)

            # 累计奖励（移到 CPU 计算，避免 GPU 显存占用）
            current_ep_reward += torch.mean(rewards).cpu().item()
            # 日志记录
            log_f.write('{},{},{},{}\n'.format(iter_idx, step, torch.mean(rewards).item(), current_ep_reward))
            log_f.flush()

        log_f.write('*' * 100 + '\n')
        log_f.flush()

        # 4. 更新模型参数
        agents.update()

        # 5. 保存最佳模型
        if current_ep_reward > best_reward:
            best_reward = current_ep_reward
            best_iter_idx = iter_idx
            agents.save(
                "{}{}_{}.pth".format(args.model_save_path, dataset, 'ppo'),
                "{}{}_{}.pth".format(args.model_save_path, dataset, 'stateModel')
            )
            log_f.write('*' * 200 + '\n')
            log_f.write('Best Iter: {}, Best Reward: {}\n'.format(iter_idx, current_ep_reward))
            log_f.write('*' * 200 + '\n')
            log_f.flush()

        # 6. 清空缓冲区
        agents.buffer.clear()

        # 7. 重新初始化环境（补充设备参数）
        multi_agent_env = utl.MultiAgent_env(graph_env.test_anchor, graph_env.g1, graph_env.g2, dataset, device)

    # 关闭日志文件
    log_f.close()
    print(f"训练结束！最佳迭代：{best_iter_idx}，最佳奖励：{best_reward}，总耗时：{time.time() - start_time:.2f}s")


def main():
    args = get_args()
    datasets = ['douban_weibo']
    train_rate = 0.9
    for dataset in datasets:
        train(args, dataset, train_rate)


if __name__ == "__main__":
    main()