# OLDA-Bench


**An Interpretable AI System for Oral Leukoplakia Progression: From Early Screening to Lesion Delineation**

## 🚀 News

- [07/07/2026] Our OLDA-Bench paper was published online in *npj Digital Medicine*. [Read the paper](https://doi.org/10.1038/s41746-026-02859-0).
- [05/28/2026] Our OLDA-Bench paper was accepted by *npj Digital Medicine*!

---

## Overview

Oral leukoplakia is one of the most common oral potentially malignant disorders (OPMDs) and represents a critical precursor to oral cancer. However, current diagnostic workflows largely rely on invasive biopsy procedures and subjective clinical assessment, limiting their suitability for large-scale screening and longitudinal monitoring.

To address these challenges, we introduce **OLDA-Bench (Oral Leukoplakia Diagnosis and Analysis Benchmark)**, the first benchmark specifically designed for oral leukoplakia progression recognition and interpretable lesion assessment


## 📦 Dataset Structure

Images identified as Leukoplakia or Leukoplakia with Cancer in the first stage are passed to the segmentation network. This stage uses a dataset in the standard COCO format, structured as follows:
```
./root_data/
│
├── train/
│ ├── xxx.jpg
│ ├── ...
├── val/
│ ├── xxx.jpeg
│ ├── ...
├── annotations
│ ├── train.json
│ ├── val.json
```
The instance segmentation task includes two categories:

  - **Leukoplakia**
  - **Leukoplakia Cancer**

The .json annotation files provide pixel-level segmentation masks and category labels for each lesion instance.


---

## 📊 Dataset Split

- **Training set**: 389 images  
- **Validation set**: 44 images  
---


## 🧪 Benchmark with MMdetection3.x & Detection2

### 🔹 Training

```bash
# Single-GPU training
python tools/train.py\
  work_dirs_mask2former_swin_b/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco.py

# Multi-GPU training
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 ./tools/train.py\
  work_dirs_mask2former_swin_b/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco.py\
  --launcher pytorch

```
You can replace config with any supported architecture name from mmdetection3.x.

### 🔹 Evaluation
After training, evaluate a model checkpoint on the test set:

```bash
# Single-GPU evaluation
python tools/test.py\
  work_dirs_sparseinsts/sparseinst_r50_iam_8xb8-ms-270k_coco.py\
  work_dirs_sparseinsts/best_coco_segm_mAP_iter_8500.pth

# Multi-GPU evaluation
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 tools/test.py \
    work_dirs_sparseinsts/sparseinst_r50_iam_8xb8-ms-270k_coco.py \
    work_dirs_sparseinsts/best_coco_segm_mAP_iter_8500.pth \
    --launcher pytorch 

```


### 🔹Additional Info
The OLDA-Bench is based on our previous work (environment code base) published in [*IEEE JBHI CDTM*](https://github.com/qklee-lz/CDTM) and [*OLPR*](https://github.com/qklee-lz/OLPR/).

## 📚 Citation

If you use OLDA-Bench or the code in this repository for your research, please cite the following paper.

Feng, L., Chen, G., Chen, H. *et al.* An Interpretable AI System for Oral Leukoplakia Progression: From Early Screening to Lesion Delineation. *npj Digit. Med.* **9**, 833 (2026). https://doi.org/10.1038/s41746-026-02859-0

```bibtex
@Article{Feng2026,
  author  = "Feng, Linfei and Chen, Guanyu and Chen, Huabao and Luo, Susu and
            Li, Xuanyu and Liu, Aokun and Li, Jinyue and Liu, Huarui and
            Wang, Yimou and He, Feng and Jiao, Lin and Liu, Yang and
            Zhang, Yani and Li, Qiankun",
  title   = "An Interpretable AI System for Oral Leukoplakia Progression: From Early Screening to Lesion Delineation",
  journal = "npj Digital Medicine",
  year    = "2026",
  month   = "Jul",
  day     = "07",
  volume  = "9",
  number  = "1",
  pages   = "833",
  issn    = "2398-6352",
  doi     = "10.1038/s41746-026-02859-0",
  url     = "https://doi.org/10.1038/s41746-026-02859-0"
}
```

[Publisher’s recommended citation](https://www.nature.com/articles/s41746-026-02859-0#citeas) · [Download the full BibTeX from Springer Nature](https://citation-needed.springer.com/v2/references/10.1038/s41746-026-02859-0?format=bibtex&flavour=citation)
