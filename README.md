# Lung Odometry Dataset (JMRR 2024)

> ### ➜ This dataset and code are now maintained together with our IROS 2023 bronchoscopy VO dataset in
> ## [SIRGLab/bronchoscopy-dataset-and-benchmark](https://github.com/SIRGLab/bronchoscopy-dataset-and-benchmark)
>
> The combined repository holds both datasets, the original code of both papers
> ([`jmrr2024_pose_estimation/`](https://github.com/SIRGLab/bronchoscopy-dataset-and-benchmark/tree/main/jmrr2024_pose_estimation),
> [`iros2023_vo_benchmark/`](https://github.com/SIRGLab/bronchoscopy-dataset-and-benchmark/tree/main/iros2023_vo_benchmark)),
> and a unified Python/C++ benchmark that runs both evaluation protocols on both datasets.

The code in this repository is kept unchanged so that existing links keep working.

| Paper | Dataset | Code |
|---|---|---|
| **On Challenges of Monocular Pose Estimation for Endoluminal Navigation** — JMRR 2024 · [DOI](https://doi.org/10.1142/S2424905X24400099) · [PDF](https://www.pure.ed.ac.uk/ws/files/418123267/On_Challenges_MAKUTE_DOA20012024_AFV_CC_BY.pdf) | [3 ex-vivo lung videos, 5482 frames (145 MB)](https://drive.google.com/file/d/1nO_iRYvd9C7bTg2nVNVcc7umLQi7nHYE/view?usp=sharing) | this repository / [`jmrr2024_pose_estimation/`](https://github.com/SIRGLab/bronchoscopy-dataset-and-benchmark/tree/main/jmrr2024_pose_estimation) |
| **Feature-based Visual Odometry for Bronchoscopy: A Dataset and Benchmark** — IROS 2023 · [DOI](https://doi.org/10.1109/IROS55552.2023.10342034) · [PDF](https://www.pure.ed.ac.uk/ws/files/368239029/Feature_based_Visual_Odometry_DENG_DOA21062023_AFV_CC_BY.pdf) | [34 phantom / ex-vivo videos, ~20k frames (80 MB)](https://drive.google.com/file/d/14soSsB31I5waH1K0e7JrVidZ5pnFoUIs/view?usp=sharing) | [`iros2023_vo_benchmark/`](https://github.com/SIRGLab/bronchoscopy-dataset-and-benchmark/tree/main/iros2023_vo_benchmark) |

`demo.ipynb` shows basic use with the example frames in `data/lung_example`.

## Citation

If you use this dataset or code, please cite:

```bibtex
@article{mackute2024challenges,
  title   = {On Challenges of Monocular Pose Estimation for Endoluminal Navigation},
  author  = {Mackut{\.e}, Emil{\.e} and Abdalla, Ahad and Dickson, Stuart and Dhaliwal, Kevin and Khadem, Mohsen},
  journal = {Journal of Medical Robotics Research},
  volume  = {9},
  number  = {03n04},
  pages   = {2440009},
  year    = {2024},
  doi     = {10.1142/S2424905X24400099}
}

@inproceedings{deng2023feature,
  title     = {Feature-based Visual Odometry for Bronchoscopy: A Dataset and Benchmark},
  author    = {Deng, Jianning and Li, Peize and Dhaliwal, Kevin and Lu, Chris Xiaoxuan and Khadem, Mohsen},
  booktitle = {2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages     = {6557--6564},
  year      = {2023},
  doi       = {10.1109/IROS55552.2023.10342034}
}
```
