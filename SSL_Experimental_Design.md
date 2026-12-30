# Can Physics-Informed Learning Reduce Label Requirements for Sound Source Localization?

## Research Question and Hypothesis

This experiment aims to investigate whether incorporating physical principles into machine learning can reduce the amount of labeled training data required for accurate sound source localization. It is hypothesized that physics-informed learning will improve data efficiency by providing established physical relationships during training, reducing the amount of information the neural network must independently learn from labeled examples.

## Experimental Groups and Variables

A conventional Convolutional Neural Network (CNN) will serve as the control group, while a physics-informed CNN will serve as the experimental group. The independent variables will be the incorporation of physical constraints and the amount of labeled training data. The dependent variables will include localization accuracy, the number of labeled recordings required to achieve a predetermined accuracy and the model's generalization performance.

To ensure a fair comparison, controlled variables will include network architecture, microphone arrangement, input features, training parameters and evaluation conditions. At each training dataset size, both models will receive identical training recordings and initial model weights. The primary difference between the groups will be the incorporation of physical constraints into the experimental model's loss function.

## Experimental Procedure

Sound recordings obtained from open-source datasets will be processed using Pyroomacoustics to simulate various acoustic environments. Microphone recordings and their corresponding Time Difference of Arrival (TDOA) measurements will serve as model inputs, with the actual sound source coordinates serving as ground-truth labels.

Both models will be independently trained from scratch using progressively increasing amounts of labeled data. Each experiment will be repeated using matched random seeds to account for variations in training. Ablation studies will also be conducted to investigate the individual contributions of selected physical constraints to localization accuracy and data efficiency.

## Evaluation Metrics and Success Criteria

Localization accuracy will be evaluated using the mean Euclidean distance between predicted and actual sound source coordinates. Learning curves will be generated to illustrate the relationship between training dataset size and localization accuracy. The minimum tested amount of labeled data required by each model to achieve a predetermined accuracy threshold will be identified through validation and confirmed through independent testing.

The hypothesis will be supported if the physics-informed CNN achieves the required accuracy using fewer labeled recordings than the conventional CNN. If both models require the same amount of data, no improvement in data efficiency will have been demonstrated. Finally, both models will be evaluated in previously unseen acoustic environments to investigate whether physics-informed learning also improves cross-room generalization.
