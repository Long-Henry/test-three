import os
import glob
import time
from datetime import datetime
import copy
import torch
import numpy as np

from model.PPO import PPO
import utils.target_utils as utl
from typing import List, Dict, Tuple
import barycenter.GromovWassersteinFramework as Gwl
import barycenter.GromovWassersteinGraphToolkit as GwGt

def barycenter(costs: Dict, probs: Dict, p_t: np.ndarray, weights: Dict = None) -> Tuple[List, List, List]:
    ot_hyperpara = {'loss_type': 'L2',  # the key hyperparameters of GW distance
               'ot_method': 'proximal',
               'beta': 0.025,
               'outer_iteration': 2000,#可以调节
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

def GetTrans(g1, g2, g1_dis, g2_dis):
    adj_matrix_g1 = g1.adjacency_matrix(scipy_fmt='csr')
    adj_matrix_g2 = g2.adjacency_matrix(scipy_fmt='csr')
    costs = {}
    costs[0] = adj_matrix_g1
    costs[1] = adj_matrix_g2
    probs = {}
    probs[0] = g1_dis.T
    probs[1] = g2_dis.T
    num_node_min = np.inf
    for k in costs.keys():
        if num_node_min > costs[k].shape[0]:
            num_node_min = costs[k].shape[0]
    p_t = GwGt.estimate_target_distribution(probs, num_node_min)
    trans = barycenter(costs, probs, p_t)
    return trans


def train(dataset, train_rate, device):
    print("============================================================================================")
    ################ Graph and deepwalk and barycenter and training hyperparameters ################
    alpha = 0.3  #loss weight
    sigma = 1.0  #alpha：损失函数权重, sigma：求奖励用到的高斯距离参数
    random_seed = 0 # set random seed if required (0 = no random seed)
    utl.setup_seed(random_seed)
    epoch = 1000
    repeat = 5

    #####################################################

    graph_env = utl.GraphEnv(dataset, train_rate, device)
    edges_budget = graph_env.degree_average
    ################ PPO hyperparameters ################
    update_timestep = edges_budget * 4  # update policy every n timesteps.  max_ep_len: max timesteps in one episode
    K_epochs = 80  # update policy for K epochs in one PPO update

    eps_clip = 0.2  # clip parameter for PPO
    gamma = 0.99  # discount factor

    lr_actor = 0.0003  # learning rate for actor network
    lr_critic = 0.001  # learning rate for critic network

    random_seed = 0  # set random seed if required (0 = no random seed)
    #####################################################

    ###################### logging ######################

    #### log files for multiple runs are NOT overwritten
    log_dir = "PPO_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_dir = log_dir + '/' + dataset + '/'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    #### get number of log files in log directory
    run_num = 0
    current_num_files = next(os.walk(log_dir))[2]
    run_num = len(current_num_files)
    #### create new log file for each run
    log_f_name = log_dir + '/PPO_' + dataset + "_log_" + str(run_num) + ".csv"

    print("current logging run number for " + dataset + " : ", run_num)
    print("logging at : " + log_f_name)
    #####################################################

    ################### checkpointing ###################
    run_num_pretrained = 0  #### change this to prevent overwriting weights in same env_name folder

    directory = "PPO_preTrained"
    if not os.path.exists(directory):
        os.makedirs(directory)

    directory = directory + '/' + dataset + '/'
    if not os.path.exists(directory):
        os.makedirs(directory)

    checkpoint_path = directory + "PPO_{}_{}_{}.pth".format(dataset, random_seed, run_num_pretrained)
    print("save checkpoint path : " + checkpoint_path)
    #####################################################


    print("training environment name : " + dataset)
    modified_g1 = copy.deepcopy(graph_env.g1)
    modified_g2 = copy.deepcopy(graph_env.g2)

    #一组目标节点
    for test_anchor in graph_env.test_anchor:
        target_node_one = test_anchor[0]
        target_node_two = test_anchor[1]
        origin_g1 = copy.deepcopy(graph_env.g1)
        origin_g2 = copy.deepcopy(graph_env.g2)
        # 默认注入节点连接
        # 所有目标节点都在原始图上进行操作
        origin_g1, origin_inject_node_id_one = utl.inject_node(origin_g1, target_node_one)
        origin_g2, origin_inject_node_id_two = utl.inject_node(origin_g2, target_node_two)
        # 插入节点到原始图上后，获取目标节点2-hop图子图
        # indicator包含注入节点，在读入数据集的时候，我在训练集上逻辑上多加了一个虚拟节点temp = torch.zeros(g1.number_of_nodes() + 1, dtype=torch.bool)
        subgraph_one, target_node_subindex_one, sub_nodes_index_one, indicator_one = utl.subgraph_2_hop(
            origin_g1, target_node_one)
        subgraph_two, target_node_subindex_two, sub_nodes_index_two, indicator_two = utl.subgraph_2_hop(
            origin_g2, target_node_two)
        # 修改最终图
        modified_g1, modified_inject_node_id_one = utl.inject_node(modified_g1, target_node_one)
        modified_g2, modified_inject_node_id_two = utl.inject_node(modified_g2, target_node_two)
        # 随机游走开始
        subg1_walk = utl.DeepWalk(subgraph_one, target_node_subindex_one, indicator_one, dataset + "_one", device)
        subg2_walk = utl.DeepWalk(subgraph_two, target_node_subindex_two, indicator_two, dataset + "_two", device)
        subg1_dis = subg1_walk.get_cooccurrence_frequency()
        subg2_dis = subg2_walk.get_cooccurrence_frequency()
        #返回传输矩阵
        trans = GetTrans(subgraph_one, subgraph_two, subg1_dis, subg2_dis)
        previus_g1_reward = utl.get_reward(trans[0], target_node_subindex_one, subgraph_one, alpha, sigma)
        previus_g2_reward = utl.get_reward(trans[1], target_node_subindex_two, subgraph_two, alpha, sigma)
        # 生成后续的边
        # for i in range(edges_budget-1):



































