import argparse
import torch
def get_args():
    parser = argparse.ArgumentParser()
    print("============================================================================================")
    ################ Graph and deepwalk and barycenter and training hyperparameters ################
    parser.add_argument("--alpha", type=float, default=0.5) #loss weight
    parser.add_argument("--sigma", type=float, default=1.0) #alpha：损失函数权重, sigma：求奖励用到的高斯距离参数
    parser.add_argument('--seed', type=int, default=40, help='random seed (default: 0)')
    parser.add_argument("--train_epoch", type=int, default=1000) #训练轮数num_updates
    parser.add_argument("--num_updates", type=int, default=100)


    ################ log file hyperparameters ################
    parser.add_argument("--log_f_path", type=str, default='./logs/')

    ################ state model and PPO model hyperparameters ################
    parser.add_argument("--model_save_path", type=str, default='./model_path/')
    parser.add_argument("--node_emb_dim", type=int, default=100)
    parser.add_argument("--hidden_dim1", type=int, default=128)
    parser.add_argument("--hidden_dim2", type=int, default=128)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--eps_clip", type=float, default=0.2)
    parser.add_argument("--K_epochs", type=int, default=80)
    parser.add_argument("--state_dim", type=int, default=128)#????????????
    parser.add_argument("--lr_actor", type=float, default=0.0003)
    parser.add_argument("--lr_critic", type=float, default=0.001)
    parser.add_argument("--lr_state_model", type=float, default=0.002)

    default_device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    parser.add_argument("--device", type=str, default=default_device,
                        help="Device to use for training (e.g., 'cuda:0', 'cpu')")
    args = parser.parse_args()
    args.hidden_dim1_half = args.hidden_dim1 // 2

    return args

