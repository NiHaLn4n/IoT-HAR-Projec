# Human Activity Recognition – IoT Project

## About
This project uses smartphone motion sensor data to recognise human activities. It also explores whether models trained on public data work with our own recordings and what motion data may reveal about privacy.

## Datasets
- **Public dataset:** UCI Human Activity Recognition (HAR), downloaded from Kaggle.
- **Private dataset:** Smartphone recordings collected by our group from three members.
- Four activities were used for the comparison: walking, walking upstairs, sitting and laying.

## Data preparation
The raw data was cleaned and prepared internally using our Python code. We did not download a separate cleaned dataset. The code processes the recordings, resamples the data, applies filters and creates windows for the machine-learning models.

## Models
- **Machine learning:** Logistic Regression, Extra Trees and Gradient Boosting.
- **Deep learning:** 1D CNN and GRU.

## Main results
- The GRU achieved 93.9% accuracy in the public-to-public experiment.
- Extra Trees with motion-only features achieved 59.3% accuracy when tested on our group's recordings.
- Personal calibration improved the reported mean accuracy from 58.5% to 74.1%.

## Team work
- **Member 1:** Data preparation and cleaning.
- **Member 2:** Classical machine-learning models.
- **Member 3:** Deep-learning models and security analysis.
