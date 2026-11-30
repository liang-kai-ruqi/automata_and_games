====================================================================
Wild Quaternary Games with Infinite Misère Quotients
（具有无限 misère 商的 quaternary 游戏）
====================================================================

This folder accompanies the paper by Kai Liang:

  * misere_quaternary_en.pdf  — English version:
        "Quaternary games with infinite misère quotients"
  * misere_quaternary_zh.pdf  — Chinese version:
        「具有无限 misère 商的 quaternary 游戏」

All programs and results are in the code/ subfolder.

--------------------------------------------------------------------
ABSTRACT (English)
--------------------------------------------------------------------
We study the four wild quaternary (octal) games 0.3102, 0.3122, 0.3123,
0.3312 left open by Plambeck and Siegel. We prove that three of them have
an infinite misère quotient: 0.3102 by a complete solution of the two-heap
outcome, and 0.3122 / 0.3123 by a computer-assisted slice-wise algebraic
periodicity argument (hierarchical induction). The fourth game, 0.3312,
remains open.

--------------------------------------------------------------------
THE CODE  (in code/)
--------------------------------------------------------------------
  * gen_paper_images.py       — generates the five outcome figures
  * recompute_provable2.py    — classifies the 7–8 digit wild games:
                                type A = 2,  type B = 409,  type C = 5582,
                                numerical-only = 8812  (so 5993 of the
                                14805 wild games are provably wild)
  * search_8digit.py          — enumerates wild quaternary games of code
                                length ≤ 8 (slow; the precomputed result is
                                wild_quaternary_8digit_new.txt)
  * gen_quaternary_images.py  — outcome-engine helpers + images
  * auto_games/, FA/, FT/, WFA/, WFT/, ACG/  — local libraries

Requirements: Python 3, numpy, pillow.

    pip install -r code/requirements.txt

Run the scripts from inside the code/ directory. See code/README.md
for full details.

--------------------------------------------------------------------
RESULTS  (in code/)
--------------------------------------------------------------------
  * wild_quaternary_8digit_new.txt   — 14805 wild games + 723 candidates
                                       (code length 7–8)
  * wild_quaternary_classified2.txt  — the classification above
  * wild_quaternary_classified.txt   — classification with the earlier
                                       (stricter) criterion
  * wild_quaternary_6digit_list.txt  — wild games of length 6
  * wild_quaternary_all_list.txt     — wild games of length ≤ 6
====================================================================
