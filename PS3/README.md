# PS3: Imitation Learning (CartPole)

Submission package for Planning Algorithms in AI and Robotics, PS3.

## Contents

- `GadzhiAskhabaliev_ps3/` — code (BC + DAgger on CartPole-v1)
- `GadzhiAskhabaliev_ps3.pdf` — write-up
- `GadzhiAskhabaliev_ps3.zip` — Canvas code archive

## Quick start

```bash
cd GadzhiAskhabaliev_ps3
python -m venv .venv && source .venv/bin/activate
pip install gymnasium numpy torch tqdm
pip install "gymnasium[other]"   # for video recording

python task_1.py   # expert spaces + rollout
python task_2.py   # behavior cloning
python task_3.py   # DAgger
```
