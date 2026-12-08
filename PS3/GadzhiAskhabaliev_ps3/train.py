import torch, torch.nn as nn
import numpy as np
import gymnasium as gym
from policy import expert_policy


def train_bc(policy, states, actions, epochs=30, batch_size=64, lr=1e-3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    policy = policy.to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    states = np.asarray(states, dtype=np.float32)
    # BCEWithLogitsLoss needs float targets, same rank as logits after squeeze
    actions = np.asarray(actions, dtype=np.float32).reshape(-1)

    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(states), torch.from_numpy(actions))
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                         shuffle=True)

    loss_history = []
    for epoch in range(1, epochs+1):
        policy.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = policy(xb)                       # (B, 1)
            loss = criterion(logits.squeeze(-1), yb)  # (B,) vs (B,)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * xb.size(0)
        mean_loss = epoch_loss / len(dataset)
        loss_history.append(mean_loss)
        print(f'Epoch {epoch:02d} - loss: {mean_loss:.4f}')
    policy.loss_history = loss_history
    return policy


def train_dagger(model, states, actions, env_name='CartPole-v1', iterations=2,
                 episodes_per_iter=2, max_steps=500, batch_size=64, epochs=30,
                 lr=1e-3):
    env = gym.make(env_name)
    data_s = [np.asarray(s, dtype=np.float32) for s in np.asarray(states)]
    data_a = [int(a) for a in np.asarray(actions).reshape(-1)]

    print(f'DAgger: fit on {len(data_a)} initial pairs')
    model = train_bc(model, np.asarray(data_s, dtype=np.float32),
                     np.asarray(data_a, dtype=np.int64),
                     epochs=epochs, batch_size=batch_size, lr=lr)

    for it in range(1, iterations+1):
        n_new = 0
        for _ in range(episodes_per_iter):
            obs, _ = env.reset()
            for _t in range(max_steps):
                # beta=0: learner acts, expert only labels
                model.eval()
                device = next(model.parameters()).device
                x = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0).to(device)
                with torch.no_grad():
                    logit = model(x).squeeze().item()
                act = 1 if logit > 0 else 0

                data_s.append(np.asarray(obs, dtype=np.float32))
                data_a.append(int(expert_policy(obs)))
                n_new += 1
                obs, _, terminated, truncated, _ = env.step(act)
                if terminated or truncated:
                    break
        print(f'DAgger iter {it}: added {n_new} pairs, dataset {len(data_a)}')
        model = train_bc(model, np.asarray(data_s, dtype=np.float32),
                         np.asarray(data_a, dtype=np.int64),
                         epochs=epochs, batch_size=batch_size, lr=lr)

    env.close()
    return model
