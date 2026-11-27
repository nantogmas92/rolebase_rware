# rolebase_rware

Warehouse environment code for the paper

> **Role-based multi-robot warehouse coordination with reinforcement learning assisted task selection**
> Sulemana Nantogma, Yakubu Imrana, Xiaorong Xu, Isaac Amankona Obiri, Anhui Liang
> *Scientific Reports* **16**, 33218 (2026). https://doi.org/10.1038/s41598-026-63868-3

## Installation

The code was developed with Python 3.11.

```bash
git clone https://github.com/nantogmas92/rolebase_rware.git
cd rolebase_rware

conda create -n rbware python=3.11
conda activate rbware

pip install numpy scipy networkx gymnasium pyastar2d pyglet six
```

`pyglet` is needed only for rendering.

> **Windows:** set `PYTHONIOENCODING=utf-8` before running. The simulator prints non-ASCII characters (`→`, `×`),
> and the default console encoding cannot print them.

## Setting up the environment

Run from the repository root. The scenario configurations are defined in `experiment_config.py`.

```python
from dataclasses import replace
from experiment_config import SCENARIOS
from scripts.run_heuristic import make_env, reset_env

cfg = replace(SCENARIOS["A"], n_agvs=30)   # scenario configuration and fleet size
env = make_env(cfg)                         # build the warehouse environment
order_mgr = reset_env(env, cfg, seed=0)     # reset it and attach the order-arrival process

# each step: order_mgr.step(t); order_mgr.release_due_orders(t); then env.step(actions)
```

To check that the installation works, run a short episode with the included example controller:

```bash
python -m scripts.run_heuristic --scenarios A --robot_counts 30 --num_episodes 1 --max_steps 50
```

## Citation

If you use this code, please cite the paper (see also [CITATION.cff](CITATION.cff)):

```bibtex
@article{nantogma2026rolebased,
  title   = {Role-based multi-robot warehouse coordination with reinforcement learning assisted task selection},
  author  = {Nantogma, Sulemana and Imrana, Yakubu and Xu, Xiaorong and Obiri, Isaac Amankona and Liang, Anhui},
  journal = {Scientific Reports},
  volume  = {16},
  number  = {1},
  pages   = {33218},
  year    = {2026},
  doi     = {10.1038/s41598-026-63868-3},
  publisher = {Nature Publishing Group}
}
```

## Acknowledgements

The environment builds on **TA-RWARE** (Krnjaic et al., arXiv:2212.11498), which extends RWARE.

## License

Apache License 2.0 (see [LICENSE](LICENSE)).
