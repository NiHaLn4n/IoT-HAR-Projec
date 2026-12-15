# Human Activity Recognition, Privacy and IoT Security

## Project overview

This project investigates whether a Human Activity Recognition (HAR)
model trained using public smartphone sensor data can recognise
activities recorded on different phones and in a different phone
position. It also explores how a small amount of personal data can
improve recognition and whether motion data can reveal a person's
identity.

The project was completed for the **Securing the Internet of Things
(IoT)** module.

## Research questions

1.  **Does the model generalise?** Can a model trained on the public UCI
    HAR dataset recognise activities recorded by our group?
2.  **How much personal data is needed?** Does adding a small number of
    a participant's own windows improve recognition?
3.  **Is motion data anonymous?** Can a model distinguish people using
    motion data when they perform the same activity?

## Datasets

### Public dataset: UCI Human Activity Recognition Using Smartphones

The project uses the UCI HAR dataset, which contains smartphone sensor
recordings from 30 volunteers. The phone was worn at the waist. The
original dataset contains six activities:

-   Walking
-   Walking upstairs
-   Walking downstairs
-   Sitting
-   Standing
-   Laying

The presentation reports 10,299 windows in total: 7,352 training windows
and 2,947 test windows. The original recordings were sampled at 50 Hz
and divided into 128-sample windows with 50% overlap.

Dataset source: [UCI Machine Learning Repository -- Human Activity
Recognition Using
Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

### Private dataset: group recordings

Our group recorded smartphone motion data from three participants,
identified using anonymous codes (`m1`, `m2` and `m3`). The phone was
placed in a trouser pocket. The presentation reports 12 unique
recordings across four shared activities:

-   Walking
-   Walking upstairs
-   Sitting
-   Laying

The private recordings were resampled to 50 Hz to match the public
dataset. After preprocessing, the presentation reports 1,125 windows.

Only the four activities available in both datasets were retained for
the comparison.

## Data cleaning and preprocessing

The raw public and private data are processed through the project's
data-preparation code. **We did not download a separate pre-cleaned
version of our group dataset. The cleaning and preparation steps were
carried out internally in our code.**

The preprocessing pipeline described in the presentation includes:

1.  Loading the raw public and private recordings.
2.  Removing blank rows and checking duplicate timestamps.
3.  Converting acceleration measurements to `g` by dividing by 9.81.
4.  Trimming three seconds from the beginning and end of each private
    recording.
5.  Resampling the private recordings to 50 Hz.
6.  Applying a median filter to reduce spikes and outliers.
7.  Applying a 20 Hz Butterworth low-pass filter.
8.  Keeping the recorded axes without rotating them to match the UCI
    coordinate frame.
9.  Dividing the recordings into 128-sample windows with 50% overlap.
10. Keeping participant and recording identifiers with each private
    window.

The presentation reports that 24 raw files represented 12 unique
recordings and that no duplicate timestamps were found.

## Models

### Classical machine learning

The project evaluates three classical machine-learning models:

-   Logistic Regression
-   Extra Trees Classifier
-   Gradient Boosting Classifier

For these models, three feature representations are compared:

-   **Raw axes:** retains the recorded axes and gravity information.
-   **Magnitude only:** uses acceleration magnitude.
-   **Motion only:** removes the gravity component to focus on movement.

### Deep learning

The project also evaluates two deep-learning models using raw sensor
windows:

-   1D Convolutional Neural Network (CNN)
-   Gated Recurrent Unit (GRU)

The presentation describes two convolution blocks for the CNN and two
recurrent layers for the GRU. The deep-learning inputs are normalised
using the training mean and standard deviation, with early stopping
based on a validation split.

## Experiments

The project is organised around four studies:

  -----------------------------------------------------------------------
  Study                   Experiment              Purpose
  ----------------------- ----------------------- -----------------------
  Study 0                 Public to public        Check model performance
                                                  using the UCI HAR
                                                  training and test
                                                  participants.

  Study 1                 Public to private       Test whether models
                                                  trained on UCI HAR
                                                  generalise to our
                                                  group's pocket
                                                  recordings.

  Study 2                 Personal calibration    Measure whether adding
                                                  a small number of a
                                                  participant's own
                                                  windows improves
                                                  performance.

  Study 3                 Person                  Test whether motion
                          re-identification       data can distinguish
                                                  participants performing
                                                  the same activity.
  -----------------------------------------------------------------------

## Evaluation

The presentation uses:

-   Accuracy
-   Macro-F1 score
-   Confusion matrices
-   Chance-level comparisons

For the four-activity classification task, chance level is 0.25. For the
three-person classification task, chance level is 0.33.

## Main findings reported in the presentation

-   In Study 0, the GRU achieved the highest reported public-to-public
    accuracy of **0.939**.
-   In Study 1, performance dropped when models trained on waist-worn
    public data were tested on pocket recordings. Extra Trees using
    motion-only features achieved **0.593** accuracy.
-   In Study 2, mean accuracy increased from **0.585** with no personal
    calibration data to **0.741** using 20 windows per activity.
-   In Study 3, some activity recordings allowed participants to be
    distinguished with high accuracy. The presentation notes that the
    result may reflect the participant, phone or recording session
    because there was only one phone and one recording per person.

These findings suggest that phone placement can affect
activity-recognition performance and that motion data may carry
information that could be relevant to privacy.

## Ethics, privacy and IoT security

The project considers the privacy risks of collecting and processing
smartphone motion data. The presentation states that participants
consented, recordings used anonymous participant codes, and the group
did not collect location, audio or camera data.

It also discusses: - Data minimisation and purpose limitation. -
On-device processing and transparency. - Risks from apps that collect
motion-sensor data. - Unencrypted data transfers and cloud storage
risks. - Access control, limited data retention and secure
communication. - Relevant data-protection and IoT security legislation,
including the GDPR, UAE Federal Decree-Law No. 45 of 2021 and the UK
Product Security and Telecommunications Infrastructure Act 2022.

## Limitations

The presentation identifies the following limitations:

-   Only three participants were included.
-   Each participant used one phone.
-   There was one recording per activity for each participant.
-   Only four shared activities were used in the comparison.
-   The experiments used a single random seed.
-   In the re-identification study, participant identity may be
    confounded with phone and recording session.

## Repository contents

The repository is intended to contain the group's notebooks or scripts,
generated figures, presentation and this README. Update the filenames
below to match the final files committed to GitHub.

``` text
IoT-HAR-Group-Project/
├── Member_1_Data_Preparation.ipynb
├── Member_2_Classical_Machine_Learning.ipynb
├── Member_3_Deep_Learning.ipynb
├── figures/
├── presentation/
└── README.md
```

## Running the project

1.  Clone or download this repository.
2.  Obtain the public UCI HAR dataset from the link above.
3.  Make the group's private raw recordings available in the location
    expected by the data-preparation notebook.
4.  Run the data-preparation notebook to clean and prepare the data.
5.  Make the prepared output available to the notebooks for classical
    machine learning and deep learning.
6.  Run the remaining notebooks in the required order.

**Important:** Exact input folder names, prepared-data filenames,
notebook filenames and package versions must be checked against the
final code before reproducing the project. They are not specified
completely in the presentation alone.

## Team contributions

The work is divided into three main areas:

-   **Member 1 -- Data preparation:** loading the public and private
    data, cleaning, preprocessing, activity matching and window
    preparation.
-   **Member 2 -- Classical machine learning:** feature extraction,
    classical model training and evaluation, and calibration
    experiments.
-   **Member 3 -- Deep learning and security analysis:** CNN and GRU
    experiments, evaluation, privacy, ethics, IoT security and
    conclusions.

Replace these role descriptions or add member names and links to match
the final group submission.

## References

-   Anguita, D. et al. (2013). *A public domain dataset for human
    activity recognition using smartphones*. ESANN 2013.
-   Atzori, L., Iera, A. and Morabito, G. (2010). The Internet of
    Things: a survey. *Computer Networks*, 54(15), 2787--2805.
-   Bao, L. and Intille, S.S. (2004). Activity recognition from
    user-annotated acceleration data. *Pervasive Computing*, LNCS 3001.
-   Butterworth, S. (1930). On the theory of filter amplifiers.
    *Experimental Wireless and the Wireless Engineer*, 7, 536--541.
-   Cho, K. et al. (2014). Learning phrase representations using RNN
    encoder-decoder for statistical machine translation. *EMNLP*.
-   Cox, D.R. (1958). The regression analysis of binary sequences.
    *Journal of the Royal Statistical Society: Series B*, 20(2),
    215--242.
-   European Union (2016). Regulation (EU) 2016/679 (General Data
    Protection Regulation).
-   Friedman, J.H. (2001). Greedy function approximation: a gradient
    boosting machine. *Annals of Statistics*, 29(5), 1189--1232.
-   Geurts, P., Ernst, D. and Wehenkel, L. (2006). Extremely randomized
    trees. *Machine Learning*, 63(1), 3--42.
-   LeCun, Y. et al. (1998). Gradient-based learning applied to document
    recognition. *Proceedings of the IEEE*, 86(11), 2278--2324.
-   Michalevsky, Y., Boneh, D. and Nakibly, G. (2014). Gyrophone:
    recognizing speech from gyroscope signals. *23rd USENIX Security
    Symposium*.
-   Pedregosa, F. et al. (2011). Scikit-learn: machine learning in
    Python. *Journal of Machine Learning Research*, 12, 2825--2830.
-   Reyes-Ortiz, J.L. et al. (2016). Transition-aware human activity
    recognition using smartphones. *Neurocomputing*, 171, 754--767.
-   Staacks, S. et al. (2018). Advanced tools for smartphone-based
    experiments: phyphox. *Physics Education*, 53(4), 045009.
-   UAE (2021). Federal Decree-Law No. 45 of 2021 on the Protection of
    Personal Data.
-   UK Government (2022). Product Security and Telecommunications
    Infrastructure Act 2022.
-   Zuboff, S. (2019). *The Age of Surveillance Capitalism*. Profile
    Books.
