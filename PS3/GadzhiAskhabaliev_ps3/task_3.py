import torch

from data_generation import collect_expert_data
from eval import evaluate_policy
from policy import Net_IL
from train import train_dagger


def main():
    states, actions = collect_expert_data(episodes=5)
    model = Net_IL(input_dim=4, out_dim=1)
    model = train_dagger(
        model,
        states,
        actions,
        iterations=5,
        episodes_per_iter=2,
        epochs=20,
    )
    print('DAgger policy:')
    evaluate_policy(model)
    torch.save(model.state_dict(), 'dagger_model.pth')


if __name__ == '__main__':
    main()
