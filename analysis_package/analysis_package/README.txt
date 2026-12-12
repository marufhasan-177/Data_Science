Run order (Python 3 with numpy, pandas, scipy, matplotlib, openpyxl):
1. clean2.py   -> builds Dataset A (reads final.csv; edit the path at the top of the script) and flow.csv
2. anaA.py     -> Dataset A statistics
3. anaB.py     -> Dataset B statistics (reads the Excel workbook; edit the path)
4. figs.py     -> figures
stats_lib.py holds the logistic, ordinal-logistic, trend and heterogeneity routines (validated against scikit-learn).
Scripts currently use paths /mnt/user-data/uploads and /home/claude/an. Change them to your own folders.
