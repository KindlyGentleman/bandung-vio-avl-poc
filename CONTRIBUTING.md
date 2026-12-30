# Contributing

Contributions, bug reports, and benchmark improvements are welcome!

## Local Setup

```bash
git clone https://github.com/KindlyGentleman/bandung-vio-avl-poc.git
cd bandung-vio-avl-poc
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Checks Before Opening a Pull Request

1. Keep changes modular and portable (use `config.find_binary(...)` and `config.resolve_project_path(...)` instead of hardcoded machine paths).
2. Run the quick smoke check (no large dataset required):
   ```bash
   python run.py test --quick
   ```
3. Compile-check modified Python files:
   ```bash
   python -B -m py_compile run.py config.py
   ```
4. Never commit `.venv/`, `.cache/`, raw GeoTIFFs (`data/*.tif`), or large MP4 videos (`*.mp4`).
5. Report real executed metrics only — never fabricate trajectories, IMU logs, or benchmark values.
