# Version 2: partizan octal games and Kotzig's nim

This directory is self-contained for the updated `run_octal.py` and
`run_kotzig.py` scans.  Run commands from this directory.  Both scripts
also change the working directory to their own location, so invoking them
as `python code/run_octal.py` from the package root is safe as well.

## Requirements

```
pip install -r requirements.txt
```

The bundled local libraries (`FA`, `FT`, `WFA`, `WFT`, `OCA`, `VPA`,
`WCA`, `SPA`, `ADIC`, `ACG`, `auto_games`) are imported before any
system-installed package of the same name.

## Result files

### Partizan octal (normal play only)

- `results/octal/dfa/octal_oc_testlen30_maxstate1000.txt`
  — full per-game log and summary.
- `results/octal/oc.jsonl` — cached normal-play status records.
- `results/octal/oc_figure.png` — updated normal-play colour table.
- `results/octal/support_*_codes.txt`,
  `results/octal/local_budget_prop1*.txt`,
  `results/octal/complex_impartial.txt`
  — support sets used by the skip rules.

Normal-play summary: 2628 pairs, 2222 proved, 11 verification failures,
36 not found; 72 trivial, 90 budgetary, 167 partial and 30 excluded.
State bound 1000, test suffix length 30.

The two new solutions obtained by raising the bound from 500 to 1000 are
`0.44:0.06` and `0.46:0.06`; both DFAs have 537 states.

No misere-octal result is included in this version.

### Kotzig's nim

All eight `results/kotzig/dfa/*.txt` files are included.  They cover
normal/misere, outcome/SG, legal/quasi-reachable universes.  Every file
has header `LONG_ONLY: True`.

The `long_only` option works as follows:

- `True`: only words with `len(word) > s_max` are long, are reduced and
  are marked final; long prefixes may reduce only to already-final (long)
  states.  Short prefixes are isolated from these reductions and are not
  final states.
- `False`: all prefixes are eligible; short prefixes can be final, and a
  long prefix may be reduced into a shorter prefix's equivalence class.

Therefore the shipped Kotzig results did **not** enable the option that
allows long-prefix-to-short-prefix reduction.  The option is available
in `run_kotzig.py` (`LONG_ONLY`) and in the game class
(`auto_games/kotzig.py`, `long_only=`).
