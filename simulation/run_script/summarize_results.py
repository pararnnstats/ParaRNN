"""Summarize completed simulation fits by experiment and block size."""
import csv
import json
import math
from pathlib import Path
import re
import statistics

ROOT_DIR = Path(__file__).resolve().parents[1]
groups = {}

for path in sorted((ROOT_DIR / 'result/replicate').rglob('*_log.txt')):
    text = path.read_text()
    final = re.findall(r'End of training\s*\|\s*test loss\s+(\S+)', text)
    if not final or not math.isfinite(float(final[-1])):
        continue
    values = {name: re.search(r'(?m)^' + name + r':\s*(\S+)', text)
              for name in ['noise_var', 'dgp_rho', 'ntrain', 'seed']}
    block = re.search(r'_ds(\d+)_', path.name)
    if not block or not all(values.values()):
        raise ValueError('Missing simulation metadata: ' + str(path))
    key = ('replicate', float(values['noise_var'][1]), float(values['dgp_rho'][1]),
           int(values['ntrain'][1]), int(block[1]))
    seed = int(values['seed'][1])
    if seed in groups.setdefault(key, {}):
        raise ValueError('Duplicate completed seed: ' + str(path))
    groups[key][seed] = float(final[-1])

for path in sorted((ROOT_DIR / 'result/single').glob('single_*.json')):
    row = json.loads(path.read_text())
    if not row.get('completed') or not math.isfinite(row['test_mse']):
        continue
    key = ('single', 1.0, row['dgp_rho'], row['ntrain'], row['d_s'])
    if row['seed'] in groups.setdefault(key, {}):
        raise ValueError('Duplicate completed seed: ' + str(path))
    groups[key][row['seed']] = row['test_mse']

if not groups:
    raise SystemExit('No completed simulation results found.')
output = ROOT_DIR / 'result/summary.csv'
with output.open('w', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(['experiment', 'noise_var', 'rho', 'ntrain', 'd_s', 'n_rep',
                     'mean_test_mse', 'sd_test_mse'])
    for key, by_seed in sorted(groups.items()):
        values = list(by_seed.values())
        writer.writerow([*key, len(values), statistics.mean(values),
                         statistics.stdev(values) if len(values) > 1 else ''])
print(output)
