import numpy as np
import torch

from data_generation import collect_expert_data
from eval import evaluate_policy
from policy import Net_IL
from train import train_bc
from visualize import record_policy_episode


def main():
    states, actions = collect_expert_data(episodes=5)
    np.savez_compressed('expert_data.npz', states=states, actions=actions)
    print('Saved', states.shape[0], 'state-action pairs')

    # random init, no training
    model = Net_IL(input_dim=4, out_dim=1)
    print('Random policy:')
    evaluate_policy(model)

    model = Net_IL(input_dim=4, out_dim=1)
    s, a = np.load('expert_data.npz').values()
    bc = train_bc(model, states=s, actions=a, epochs=30)
    torch.save(bc.state_dict(), 'bc_model.pth')

    print('BC policy:')
    evaluate_policy(bc)
    record_policy_episode(bc)


if __name__ == '__main__':
    main()
