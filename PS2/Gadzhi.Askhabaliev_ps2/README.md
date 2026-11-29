# PS2: Sampling-based Planning

This directory contains the RRT solution for the four-link manipulator.

## Run

Tested with Python 3.12.3, NumPy 2.2.6, Matplotlib 3.10.7, and
OpenCV 5.0.0.

Install the Python dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Generate the submitted trajectory and video:

```bash
python3 main.py
```

Run the checks:

```bash
python3 -m unittest -v test_rrt.py
```

Regenerate the figures and experiment tables:

```bash
python3 experiments.py
```

Compile the report with Tectonic:

```bash
tectonic report.tex
```

The deterministic submitted run uses random seed 0. It visits 1534 tree
states and returns 76 trajectory states.
