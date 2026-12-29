====================================================================
An FA/automaton approach to games -- version 2 package
====================================================================

This package accompanies the updated version of the "game_dfa" project.
The paper itself is not included yet.  The package contains the updated
scanner/prover code, the Python automata libraries it uses, and the
recorded normal-play partizan-octal and Kotzig's-nim results.

--------------------------------------------------------------------
LAYOUT
--------------------------------------------------------------------
  READ_ME.txt                  this file
  code/README.md               technical notes
  code/requirements.txt        Python dependencies
  code/run_octal.py            partizan octal outcome-DFA scanner
  code/run_kotzig.py           Kotzig's nim outcome/SG DFA scanner
  code/auto_games/             game classes and base FA solver
  code/FA/ code/FT/ code/WFA/ code/WFT/ code/OCA/ code/VPA/
  code/WCA/ code/SPA/ code/ADIC/ code/ACG/   local automata libraries
  code/results/octal/          normal-play partizan-octal results
  code/results/kotzig/dfa/     Kotzig's-nim results (8 combinations)

All paths in the copied scripts are anchored at the directory containing
run_octal.py / run_kotzig.py, and the local libraries are imported first.
To rerun:

    cd code
    pip install -r requirements.txt
    python run_octal.py
    python run_kotzig.py

The full scans are long; the recorded result files are already in
code/results/.

--------------------------------------------------------------------
UPDATES IN THIS VERSION
--------------------------------------------------------------------
1. The Python automata packages were reorganized and optimized.  The
   package bundles current local versions of FA, FT, WFA, WFT, OCA, VPA,
   WCA, SPA, ADIC, ACG and auto_games, together with the two runners and
   the figure-layout helper.

2. The normal-play partizan-octal scan now skips games already known to
   admit no outcome DFA:
     - complete and almost-budget games,
     - partial-budget games,
     - the explicitly excluded complex impartial games.
   The skip sets are read from:
     results/octal/support_complete_codes.txt
     results/octal/support_almost_codes.txt
     results/octal/support_partial_codes.txt
     results/octal/local_budget_prop1.txt
     results/octal/complex_impartial.txt

   The current normal-play scan summary (results/octal/dfa/
   octal_oc_testlen30_maxstate1000.txt) is:
       trivial      72
       budgetary    90
       partial     167
       excluded     30
       proved     2222
       not_proved   11
       not_found    36
       total      2628

3. For normal play the maximum DFA state count was raised from 500 to
   1000 (test suffix length 30).  This gives two newly solved partizan
   octal games, both with 537-state outcome DFAs:
       0.44:0.06    and    0.46:0.06
   The normal-play all-games diagram is code/results/octal/oc_figure.png.
   No new misere-octal result is included in this update.

4. Kotzig's nim has a long/short-prefix option, controlled by the
   `long_only` flag in auto_games.kotzig and in run_kotzig.py:

     * long_only=True (the setting recorded in all eight shipped
       Kotzig result files, each headed `LONG_ONLY: True`):
       only words with len(word) > s_max are treated as long; only they
       are reduced and labelled final, and a long prefix may be reduced
       only to an already-final (hence long) state.  Short prefixes are
       not final states and cannot be reduction targets.

     * long_only=False: every prefix is treated as reducible/eligible;
       short prefixes can be final states, and a long prefix may be
       reduced into a shorter prefix's equivalence class.  Thus flipping
       the option to False is what enables long-prefix -> short-prefix
       reduction.

   The current eight Kotzig result files all show `LONG_ONLY: True`, so
   that long-to-short reduction option is NOT enabled in the shipped
   results.

   The eight files cover normal/misere, outcome/SG, legal/quasi-reachable
   universes, with max(S)=3 (legal) or 4 (quasi-reachable).  Across the
   eight files, 30 game entries were successfully solved.

5. The result text format and figures were cleaned up: the octal result
   text has uniform headers, per-game blocks with state/class/time data,
   and a final summary; Kotzig result text has the same block structure
   and a final solved-games list.  The normal-play octal colour table was
   regenerated as results/octal/oc_figure.png.

--------------------------------------------------------------------
NOTES
--------------------------------------------------------------------
* Only the normal-play partizan-octal result is part of this update.
* The latest paper text is intentionally not included.
* The hexadecimal modules are not imported by these two scans.  The
  pass-octal module is bundled only because the current
  `auto_games/__init__.py` imports it; no pass-octal results are included.
