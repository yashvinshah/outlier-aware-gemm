| lane | group | file | role | rows | expected | match | duplicate_rows |
|---|---|---|---|---|---|---|---|
| cpu | A | results/cpu/A_baselines.csv | original | 25 | 25 | yes | 0 |
| cpu | B | results/cpu/B_sweep.csv | original | 210 | 210 | yes | 0 |
| cpu | C | results/cpu/C_ladder.csv | original | 12 | 12 | yes | 0 |
| cpu | D | results/cpu/D_scaling.csv | original | 30 | 30 | yes | 0 |
| cpu | E | results/cpu/E_base.csv | control (not in COVERAGE) | 6 |  |  | 0 |
| cpu | E | results/cpu/E_opt.csv | original | 6 | 6 | yes | 0 |
| cpu | A | results/cpu/rep/A_baselines_rep1.csv | replicate 1 | 25 | 25 | yes | 0 |
| cpu | A | results/cpu/rep/A_baselines_rep2.csv | replicate 2 | 25 | 25 | yes | 0 |
| cpu | B | results/cpu/rep/B_sweep_rep1.csv | replicate 1 | 210 | 210 | yes | 0 |
| cpu | B | results/cpu/rep/B_sweep_rep2.csv | replicate 2 | 210 | 210 | yes | 0 |
| cpu | C | results/cpu/rep/C_ladder_rep1.csv | replicate 1 | 12 | 12 | yes | 0 |
| cpu | C | results/cpu/rep/C_ladder_rep2.csv | replicate 2 | 12 | 12 | yes | 0 |
| cpu | E | results/cpu/rep/E_base_rep1.csv | control (not in COVERAGE) | 6 |  |  | 0 |
| cpu | E | results/cpu/rep/E_base_rep2.csv | control (not in COVERAGE) | 6 |  |  | 0 |
| cpu | E | results/cpu/rep/E_base_rep3.csv | control (not in COVERAGE) | 6 |  |  | 0 |
| cpu | E | results/cpu/rep/E_opt_rep1.csv | replicate 1 | 6 | 6 | yes | 0 |
| cpu | E | results/cpu/rep/E_opt_rep2.csv | replicate 2 | 6 | 6 | yes | 0 |
| cpu | E | results/cpu/rep/E_opt_rep3.csv | replicate 3 | 6 | 6 | yes | 0 |
| gpu | A | results/gpu/A_baselines.csv | original | 20 | 20 | yes | 0 |
| gpu | B | results/gpu/B_sweep.csv | original | 210 | 210 | yes | 0 |
| gpu | C | results/gpu/C_tiles.csv | original | 12 | 12 | yes | 0 |
| gpu | E | results/gpu/E_base.csv | control (not in COVERAGE) | 6 |  |  | 0 |
| gpu | E | results/gpu/E_opt.csv | original | 6 | 6 | yes | 0 |
| gpu | E | results/gpu/E_pair_opt.csv | control (not in COVERAGE) | 6 |  |  | 0 |
