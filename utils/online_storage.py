"""
Based on https://github.com/ikostrikov/pytorch-a2c-ppo-acktr

Used for on-policy rollout storages.
"""
import torch
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _flatten_helper(T, N, _tensor):
    return _tensor.reshape(T * N, *_tensor.size()[2:])


class OnlineStorage(object):
    def __init__(self, num_steps, num_processes, action_space,
                 states_emb_size, normalise_observations, normalise_rewards):


        # normalisation for PPO
        self.normalise_observations = normalise_observations
        self.normalise_rewards = normalise_rewards

        # rollouts
        self.num_steps = num_steps - 1
        self.num_processes = num_processes
        self.states_emb_size = states_emb_size
        self.action_space = action_space
        self.step = 0
        self.states = torch.zeros(self.num_steps + 1, self.num_processes, self.states_emb_size)
        self.states_normalised = torch.zeros(self.num_steps + 1, self.num_processes, self.states_emb_size)
        self.actions = torch.zeros(self.num_steps, self.num_processes, self.action_space)
        self.actions_mask = torch.zeros(self.num_steps, self.num_processes, self.action_space)
        self.state_values = torch.zeros(self.num_steps, self.num_processes, 1)
        self.rewards = torch.zeros(self.num_steps, self.num_processes, 1)
        self.rewards_normalised = torch.zeros(self.num_steps, self.num_processes, 1)
        self.action_log_probs = torch.zeros(self.num_steps, self.num_processes, 1)
        self.returns = torch.zeros(self.num_steps + 1, self.num_processes, 1)


    def to(self, device):
        self.states = self.states.to(device)
        self.states_normalised = self.states_normalised.to(device)
        self.action_log_probs = self.action_log_probs.to(device)
        self.actions = self.actions.to(device)
        self.rewards = self.rewards.to(device)
        self.rewards_normalised = self.rewards_normalised.to(device)
        self.state_values = self.state_values.to(device)
        self.returns = self.returns.to(device)


    def insert(self,
               states,
               states_normalised,
               actions,
               actions_mask,
               action_log_probs,
               rewards,
               rewards_normalised,
               state_values
               ):

        self.states[self.step].copy_(states)
        self.states_normalised[self.step].copy_(states_normalised)
        self.actions[self.step] = actions.clone()
        self.actions_mask[self.step] = actions_mask.clone()
        self.action_log_probs[self.step].copy_(action_log_probs)
        self.rewards[self.step].copy_(rewards)
        self.rewards_normalised[self.step].copy_(rewards_normalised)
        self.state_values[self.step].copy_(state_values)
        self.step = (self.step + 1) % self.num_steps

    def clear(self):
        self.states = torch.zeros(self.num_steps + 1, self.num_processes, self.states_emb_size)
        self.states_normalised = torch.zeros(self.num_steps + 1, self.num_processes, self.states_emb_size)
        self.actions = torch.zeros(self.num_steps, self.num_processes, self.action_space)
        self.state_values = torch.zeros(self.num_steps, self.num_processes, 1)
        self.rewards = torch.zeros(self.num_steps, self.num_processes, 1)
        self.rewards_normalised = torch.zeros(self.num_steps, self.num_processes, 1)
        self.action_log_probs = torch.zeros(self.num_steps, self.num_processes, 1)
        self.returns = torch.zeros(self.num_steps + 1, self.num_processes, 1)
