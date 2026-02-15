# Model-Serving Tests

Current scope:
- contract registry signature refresh behavior
- workflow module reload behavior
- registry auto-refresh detection for newly added models

Run:

```bash
pip install --no-cache-dir -r requirements-ci.txt
PYTHONPATH=src pytest -q tests
```
