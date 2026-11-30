# Wild quaternary games — programs and results

This folder contains the programs and results accompanying the paper

> **Quaternary games with infinite misère quotients** (and its Chinese version
> 「具有无限 misère 商的 quaternary 游戏」), by Kai Liang.

The paper studies the four wild quaternary (octal) games `0.3102`, `0.3122`,
`0.3123`, `0.3312` left open by Plambeck–Siegel, proves that three of them have
an infinite misère quotient (two by a computer-assisted slice-wise algebraic
periodicity argument), and classifies the wild games of code length ≤ 8.

## Requirements

- Python 3 (tested with 3.x).
- `numpy` and `pillow` (see `requirements.txt`):

  ```bash
  pip install -r requirements.txt
  ```

All remaining dependencies are the local packages included in this folder
(`auto_games/`, `FA/`, `FT/`, `WFA/`, `WFT/`, `ACG/`).

## Contents

```
code/
├── gen_paper_images.py         # generate the 5 outcome figures of the paper
├── gen_quaternary_images.py    # helper + outcome images for all confirmed games
├── recompute_provable.py       # classification v1 (diagonal-P criterion)
├── recompute_provable2.py      # classification v2 (diagonal != super-diagonal)
├── search_8digit.py            # enumerate wild quaternary games of length ≤ 8
├── search_all_quaternary.py    # helpers for search_8digit.py
├── wild_quaternary_8digit_new.txt   # 14805 wild + 723 candidates (7–8 digits)
├── wild_quaternary_classified.txt   # v1 classification (A=2, B=409, C=5580, wild=8814)
├── wild_quaternary_classified2.txt  # v2 classification (A=2, B=409, C=5582, wild=8812)
├── wild_quaternary_6digit_list.txt  # wild games of length 6
├── wild_quaternary_all_list.txt     # wild games of length ≤ 6
├── auto_games/  FA/  FT/  WFA/  WFT/  ACG/   # local packages
├── requirements.txt
└── README.md
```

## Reproducing the results

Run all scripts **from this `code/` directory** (the scripts use paths relative
to the current working directory).

### 1. The five outcome figures of the paper

```bash
python gen_paper_images.py
```

writes `figures/0_3102.png`, `figures/0_3122.png`, `figures/0_3123.png`,
`figures/0_3312.png`, `figures/0_331012.png` (four-heap outcome, range
`20×15×10×10`, cell width 4, black = 𝒫, white = 𝒩).

### 2. Classification of the 7–8 digit wild games

```bash
python recompute_provable2.py
```

reads `wild_quaternary_8digit_new.txt` and writes
`wild_quaternary_classified2.txt`:

| class | criterion | count |
|---|---|---|
| A | two-heap outcome `f(|y−x| mod p)` (0.3102-type) | 2 |
| B | `o(h,h)=P`, `o(h+p,h)=N` (0.331012-type, maximally wild) | 409 |
| C | some slice `(c,d)` with `o(c,d,h,h) ≠ o(c,d,h+1,h)` (0.3122-type) | 5582 |
| wild | numerical only | 8812 |

so 5993 of the 14805 wild games are *provably* wild. The v1 classification
(`recompute_provable.py` → `wild_quaternary_classified.txt`) uses the stricter
"diagonal P + super-diagonal N" criterion and gives C = 5580.

### 3. Enumerating the wild games (slow)

```bash
python search_8digit.py
```

enumerates all 65535 normalized quaternary codes of length ≤ 8 and writes
`wild_quaternary_8digit_new.txt`. This is the slowest step; the precomputed
result is already shipped in this folder.

## Notes

- The game engine is `auto_games/quaternary.py` (`quaternary_game`), which
  extends `auto_games/heap_game.py` (`heap_game`). `gen_quaternary_images.py`
  contains the standalone outcome/classification helpers
  (`digits_to_rules`, `make_outcome`, `is_diagonal_periodic`,
  `find_family_structured`).
- The notation follows the paper: `o(G) ∈ {𝒫, 𝒩}` is the misère outcome
  (`terminal_sg = 1`, i.e. the empty game is 𝒩), and
  `o(a,b,x,y) := o((a,b,x,y))` is a four-heap slice.
