# OxML 2023 Health and Medicine: carcinoma classification

Competition notebook from the Health and Medicine track of Oxford Machine Learning Summer School, 2023. The task was classification of HES-stained histopathology images, with limited labelled data and imbalanced classes.

[Open the competition notebook](ensemble-learning-k-fold.ipynb)

## Approach

The notebook uses pretrained convolutional backbones in PyTorch, including ResNet-50, EfficientNet-V2-S, Inception-V3 and GoogLeNet. It contains image preprocessing, class weighting, stratified cross-validation, training and ensemble prediction, and a submission-generation section. The seed used by the recorded fold splitter is 42.

The dataset reader loads a labels CSV and corresponding images. The original experiment was prepared in Kaggle; its data path is configured directly in the notebook. The dataset itself and a standalone trained-model release are not provided here.

## Reusing the notebook

```sh
git clone https://github.com/Armanasq/The-Health-and-Medicine-OxML-competition-track.git
cd The-Health-and-Medicine-OxML-competition-track
python -m venv .venv
source .venv/bin/activate
python -m pip install jupyter numpy pandas pillow scikit-learn torch torchvision matplotlib seaborn
jupyter notebook ensemble-learning-k-fold.ipynb
```

Install a PyTorch build suitable for your CPU or GPU. The notebook uses the older torchvision pretrained-model API; the historical package versions were not recorded. Set image_dir and labels_file to the authorized competition data. Review the class mapping and evaluation code before rerunning training.

## Evaluation scope

The notebook contains fold-based validation and reports multiple F1 variants, including weighted, macro and micro scores. These are not interchangeable. Use the competition's official evaluation definition for a comparison, and record the held-out split, class support and aggregation procedure. Image-level stratification is not evidence of patient-level independence; patient or specimen identifiers would be required to establish that property.

The historical notebook is preserved as competition material. A new complete training run, an external test cohort, clinical validation and independent benchmark verification have not been performed as part of this documentation update. The implementation is not a clinical diagnostic system.

No standalone software licence is specified. The competition data and pretrained weights are governed by their own terms.

## Author and maintainer

**Arman Asgharpoor Golroudbari**

[ORCID](https://orcid.org/0000-0001-6271-4533) · [Google Scholar](https://scholar.google.com/citations?user=IlAgF9UAAAAJ) · [Academic website](https://armanasq.github.io/) · [GitHub](https://github.com/Armanasq) · [Academic email](mailto:A.Asgharpoor@ut.ac.ir)

## Citation

Cite the repository for the competition implementation recorded here. Credit the competition organizers, data providers, pretrained models and any team contributions separately; this is not a peer-reviewed clinical study. Machine-readable citation metadata: [CITATION.cff](CITATION.cff).

```bibtex
@misc{asgharpoor2023oxml,
  author = {Asgharpoor Golroudbari, Arman},
  title = {{OxML 2023 Health and Medicine: Carcinoma Classification Competition Notebook}},
  year = {2023},
  url = {https://github.com/Armanasq/The-Health-and-Medicine-OxML-competition-track},
  note = {Competition notebook; specify the revision used}
}
```
