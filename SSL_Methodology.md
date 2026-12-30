# Methodology

## 1. Problem Formulation

This research aims to investigate whether incorporating physical knowledge into machine learning can reduce the amount of labeled training data required for sound source localization (SSL). The primary task involves predicting the spatial coordinates \((x,y)\) of a sound source using acoustic signals collected from a microphone array and the corresponding Time Difference of Arrival (TDOA) measurements. The primary objective is to determine whether physics-informed learning can achieve comparable localization accuracy with fewer labeled recordings. A secondary objective is to investigate whether incorporating physical knowledge improves generalization across unfamiliar acoustic environments.

## 2. Physical Principles and Justification

The propagation of sound waves follows established physical relationships governing sound pressure, energy distribution and spatial correlations between microphone signals. These relationships provide information regarding the position of a sound source relative to a microphone array.

Physical priors associated with acoustic wave propagation and microphone geometry will be investigated for their suitability in guiding neural network training. Incorporating these relationships into machine learning may restrict physically inconsistent predictions and reduce the amount of information that the model must independently learn from labeled examples. Physical constraints that require no additional labeled data will be prioritized.

## 3. Proposed Method

A Convolutional Neural Network (CNN) will be developed to extract acoustic features and establish relationships between microphone recordings and sound source positions. The Generalized Cross-Correlation with Phase Transform (GCC-PHAT) algorithm will be used to calculate TDOA measurements between microphone pairs.

Convolutional layers will extract relevant patterns from acoustic signals, while fully connected layers will integrate these features with TDOA measurements to predict source coordinates.

Physical constraints will be incorporated into the training process through an additional loss function that measures the consistency between predicted positions and established acoustic relationships.

\[
L_{\text{total}}=L_{\text{position}}+\lambda L_{\text{physics}}
\]

The coefficient \(\lambda\) determines the contribution of physical knowledge to the overall training objective.

## 4. Dataset and Data Generation

Sound recordings will be collected from open-source datasets and processed using Pyroomacoustics to simulate various acoustic environments. Microphones will maintain a fixed geometric arrangement, while sound sources will be randomly positioned within each simulated room.

Room dimensions, reverberation conditions and background noise levels will be varied to introduce acoustic diversity. The actual source coordinates will serve as ground-truth labels. The generated recordings will be separated into training, validation and testing datasets, with certain rooms reserved exclusively for evaluating generalization.

## 5. Baselines

A conventional CNN will serve as the control group, providing a baseline for evaluating the contribution of physics-informed training. It will share the same architecture and input features as the experimental model while utilizing only the conventional localization loss.

Traditional localization methods, including GCC-PHAT-based multilateration and Steered Response Power with Phase Transform (SRP-PHAT), will provide additional references for evaluating the effectiveness of machine learning.

## 6. Experimental Design

The experiment will test the hypothesis that incorporating physical constraints reduces the amount of labeled training data required to achieve a predetermined localization accuracy.

Both CNN models will be independently trained from scratch using progressively increasing amounts of labeled data. At each dataset size, the training examples, network architecture, initialization, optimization parameters and acoustic conditions will remain identical between both groups.

Experiments will be repeated to account for random variations in training. Ablation studies will also be conducted by individually removing physical constraints or varying their contributions to determine how each constraint influences localization accuracy and data efficiency.

## 7. Evaluation Metrics

Localization accuracy will be evaluated using the mean Euclidean distance between predicted and actual sound source coordinates.

\[
E=\frac{1}{N}\sum_{i=1}^{N}
\sqrt{(\hat{x}_i-x_i)^2+(\hat{y}_i-y_i)^2}
\]

Data efficiency will be evaluated by comparing the minimum tested number of labeled recordings required by each model to achieve a predefined accuracy threshold. Results will be confirmed using independent testing data before calculating the percentage reduction in labeled data requirements.

Generalization will be evaluated by comparing localization errors in familiar and previously unseen acoustic environments at equivalent training dataset sizes. Learning curves will illustrate how localization performance changes with the availability of labeled training data.
