# RADBLS

## Quick start

Open MATLAB in the folder containing scripts and data. For Indian Pines, place Indian_pines_corrected.mat and Indian_pines_gt.mat here and run

```matlab
splits
main_IP
main_robustness
main_feature_ablation
```

Only run `splits` when generating or regenerating the indices. It overwrites the 30 index files for the selected dataset in the current directory. Each experiment can then run independently. Set `ids = 1;` near the top of any experiment for a single run. The default is `ids = 1:30;`.

For Pavia University or Houston, change `dataset` in splits.m to 'PU' or 'HOU' and run it once, or supply compatible index files. Run main_PU or main_HOU.

## Environment

Tested with MATLAB R2022a.

| Product | Functions used |
| --- | --- |
| MATLAB | sylvester, svd, eig, pinv |
| Statistics and Machine Learning Toolbox | fitcknn, predict, pcacov, pdist2, randsample, zscore |
| Deep Learning Toolbox | mapminmax, tansig |

## Obtaining and preparing the datasets

Download or request the data directly from the providers and follow their terms of use and citation requirements.

| Dataset | Provider and files | Expected cube and labels |
| --- | --- | --- |
| Indian Pines (IP) | [UPV/EHU GIC catalogue, Indian Pines](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes#Indian_Pines). Choose the corrected image and ground truth. | 145 x 145 x 200, 16 original classes, 10 retained |
| Pavia University (PU) | [UPV/EHU GIC catalogue](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes). Select Pavia University and obtain PaviaU.mat and PaviaU_gt.mat. | 610 x 340 x 103, 9 classes |
| Houston 2013 (HOU) | [IEEE GRSS 2013 Data Fusion Contest](https://www.grss-ieee.org/community/technical-committees/2013-ieee-grss-data-fusion-contest/). Follow “How to Obtain the Data and Enter the Contest” to request the hyperspectral cube and reference labels. | 349 x 1905 x 144, 15 classes |

Place the following files beside splits.m. Match variable names exactly.

| Dataset | Files and MATLAB variables |
| --- | --- |
| IP | Indian_pines_corrected.mat (`indian_pines_corrected`) and Indian_pines_gt.mat (`indian_pines_gt`) |
| PU | PaviaU.mat (`paviaU`) and PaviaU_gt.mat (`paviaU_gt`) |
| HOU | Houston.mat containing `houston` and `houston_gt` |

## Index files

IP_01.mat through IP_30.mat each contain only train_idx and test_idx. PU and HOU use the corresponding prefix. These are 1-based MATLAB linear pixel indices into the full label map. Training pixels are grouped by class. IP keeps original classes 2, 3, 5, 6, 8, 10, 11, 12, 14 and 15 in this order. The test set contains all remaining eligible pixels.

## Experiments

All experiments use the entire saved train/test partition. No experiment resamples or truncates a split. Feature extraction uses the full scene.

- main_IP, main_PU and main_HOU perform classification experiments on the corresponding datasets.
- main_robustness evaluates robustness to spectral and label noise
- main_feature_ablation compares classification performance using different input features.
- run_OA_paired_test performs statistical significance tests based on paired OA values.

The scripts display means and sample standard deviations and write per-split CSVs to results/. OA and AA are percentages. Kappa is unscaled.

## License

The original RADBLS code is available for academic research only. See [LICENSE](LICENSE).
