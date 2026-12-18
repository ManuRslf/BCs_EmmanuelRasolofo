# Results

Every number and plot of the thesis is built from these files.

| File | Content | SLURM job | Thesis |
|---|---|---|---|
| `tokens.csv` | accuracy per generator and number of additional tokens | 293453 | Table 2, Figure 11 |
| `tokens_repeated.csv` | same on Midjourney, 15 trainings per token count | 294936 | Figure 12 |
| `num_layers.csv` | accuracy per number of LLaMA layers, 16 trainings each | 309904 | Figure 13 |
| `cross_generator.csv` | train on one generator, test on all seven | 295818 | Figures 14 to 17 |
| `degradation.csv` | accuracy under Gaussian noise and JPEG compression | 315789, 317141 | Figure 19, Section 6.2.3 |
| `lr_schedule.csv` | training loss, constant or cosine-annealed learning rate | 303736 | Figure 10 |
| `genimage_resnet50.csv` | published ResNet-50 accuracies, in percent | none | Figure 18 |

The first six files are produced by `python analysis/parse_logs.py <log folder>`. The raw
logs are not tracked any more; they are in the `oldlogs/` folder of commit `3810703`.
Accuracies are fractions with the precision printed in the logs; precision, recall and F1
refer to the generated images (`ai` class) and were printed with two decimals.

`tokens_repeated.csv` also holds five trainings with 60 tokens. The job reached its time
limit at that point, so they are left out of Figure 12.

`genimage_resnet50.csv` is copied from Table 2 of Zhu et al., *GenImage: A Million-Scale
Benchmark for Detecting AI-Generated Image*, NeurIPS 2023. Rows are training sets, columns
are test sets.
