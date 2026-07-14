# NEU Surface Defect Assignment Results

These results were regenerated from the fixed code in **neu_defect_assignment.py** using the project Conda environment with CUDA enabled on an **NVIDIA GeForce RTX 3050 Laptop GPU**.

## Dataset

* **Loader API:** torchvision.datasets.ImageFolder
* **Normalization API:** torchvision.transforms.Normalize
* **Classes:** crazing (Cr), inclusion (In), patches (Pa), pitted_surface (PS), rolled-in_scale (RS), scratches (Sc)
* **Training set:** 1,440 images total, 240 per class
* **Validation split used by the script:** 180 images total, 30 per class
* **Test split:** 180 images total, 30 per class
* **Original image size:** 200 × 200
* **Model input size after transforms:** 1 × 200 × 200

---

# Part 0

### 1. Two-layer Network

Implemented explicitly in **TwoLayerNet** with handwritten `__init__` and `forward` methods, without using `nn.Sequential`.

### 2. ReLU vs. Sigmoid over 20 Epochs

* **Final ReLU training loss:** 0.5299
* **Final Sigmoid training loss:** 1.1963

**Observation:** ReLU converged faster and achieved a much lower loss. Sigmoid learned more slowly, which is consistent with its saturation behavior and smaller gradients in hidden layers.

### 3. Why CrossEntropyLoss instead of MSELoss?

CrossEntropyLoss is preferred because this is a mutually exclusive 6-class classification problem. It operates directly on logits, provides stronger corrective gradients for incorrect confident predictions, and is better suited for classification than treating labels as regression targets with MSELoss.

### 4. Optimizer Comparison

**Fastest practical convergence:** Adam

SGD with momentum = 0.9 was unstable during this run and diverged significantly.

Estimated optimizer-related model memory for the two-layer network:

* **SGD:** 39.07 MB
* **SGD + momentum:** 58.60 MB
* **Adam:** 78.14 MB

### 5. Training Stability

**Best validation loss over 20 epochs:**

* Baseline: 2.2489
* BatchNorm1d: 1.0395
* Dropout (0.3): 1.4586

**Observation:** BatchNorm1d produced the lowest validation loss. It stabilizes hidden activation statistics and generally makes optimization smoother. Dropout (0.3) reduced co-adaptation between neurons, but in this run it did not perform as well as Batch Normalization.

---

# Part A

### 1. Loading and Dataset Checks

* Images per class in training: 240
* Images per class in validation split: 30
* Images per class in test set: 30
* Image dimensions: 200 × 200

### 2. Why Normalization Matters

Normalization keeps pixel values on a consistent scale, improving gradient behavior, reducing sensitivity to brightness variations, and generally making CNN training faster and more stable.

### 3. CNN Architecture

Implemented in **DefectCNN**:

* Conv2d → ReLU → MaxPool2d
* Conv2d → ReLU → MaxPool2d
* Flatten → Linear (6 classes)

### 4. Training Loop

Implemented explicitly using:

`zero_grad() → forward() → CrossEntropyLoss → backward() → optimizer.step()`

inside `run_epoch`.

### 5. Training vs. Validation Curves

* **Final training accuracy:** 0.9708
* **Final validation accuracy:** 0.8500
* **Final training loss:** 0.1130
* **Final validation loss:** 0.3601

**Overfitting begins around epoch:** 4

The baseline CNN clearly overfits. Training accuracy continues to increase while validation performance peaks earlier and becomes less stable afterward.

### 6. Per-Class Evaluation

**Lowest test F1-score:**

* Inclusion: **0.7778**

**Per-class F1-scores:**

* Crazing: 0.8966
* Inclusion: 0.7778
* Patches: 0.9180
* Pitted Surface: 0.9032
* Rolled-in Scale: 0.9677
* Scratches: 0.8571

Misclassified examples were exported to **part_a_crazing_patches_misclassified.png**.

The confusion between crazing and patches is reasonable because both classes contain irregular grayscale textures with similar local contrast and streak-like surface patterns.

---

# Part B

### 7. Why Augment Only the Training Set?

Validation and test datasets should remain unchanged so they measure true generalization on unseen data rather than performance on artificially transformed images.

### 8. Batch Normalization After Each Conv2d

**Peak validation accuracy by configuration:**

* Baseline: 0.8667
* * Augmentation: 0.6944
* * Augmentation + BN: 0.5167
* * Augmentation + BN + Dropout: 0.5000

Batch Normalization generally reduces internal covariate shift and stabilizes feature statistics. However, in this experiment, the chosen augmentation strategy appears to have made the task considerably harder, and Batch Normalization could not recover the resulting performance loss.

### 9. Dropout Before the Final Linear Layer

Dropout randomly disables activations during training, preventing the network from relying too heavily on a small set of features. During inference, dropout is disabled and the full network is used.

In this experiment, adding dropout on top of augmentation and Batch Normalization did not reduce overfitting enough to outperform either the baseline or the augmentation-only model.

### 10. Best Configuration on a Single Validation Accuracy Graph

Among the three plotted configurations:

* Baseline
* * Augmentation
* * Augmentation + BN + Dropout

the **baseline** achieved the best validation performance.

### 11. Reflection

If I could choose only one technique for a new manufacturing dataset, I would still select **data augmentation** because it directly addresses deployment variations such as changes in angle, position, and lighting. These results suggest that the augmentation policy requires gentler tuning rather than indicating that augmentation itself is ineffective.

---

# Part C

### 12. Grid Search

| Learning Rate | Batch Size | Best Validation Accuracy | Final Validation Accuracy | Test Accuracy |
| ------------- | ---------: | -----------------------: | ------------------------: | ------------: |
| 0.001         |         16 |                   0.8833 |                    0.8111 |        0.8556 |
| 0.001         |         32 |                   0.9000 |                    0.8944 |        0.8722 |
| 0.01          |         16 |                   0.1667 |                    0.1667 |        0.1667 |
| 0.01          |         32 |                   0.1667 |                    0.1667 |        0.1667 |

### 13. Best Combination and Hyperparameter Impact

**Best overall combination:**

* Learning rate = **0.001**
* Batch size = **32**

**Hyperparameter with the greatest impact:** Learning rate

A batch size of 32 performed best in this rerun, achieving the highest best validation accuracy, the highest final validation accuracy, and the strongest performance among the viable configurations. Increasing the learning rate from 0.001 to 0.01 caused performance to collapse, whereas changing the batch size had a much smaller effect.

### 14. StepLR

* **Best unscheduled test accuracy:** 0.8444
* **Scheduled test accuracy:** 0.8889

**Result:** StepLR improved the final test accuracy in this rerun.

**Lowest scheduled-run F1-score:**

* Inclusion: 0.8148

### 15. Optuna

Optuna completed successfully with **10 trials**.

* **Best Optuna parameters:** Learning rate = 0.015702970884055395, Batch size = 42
* **Best Optuna validation accuracy:** 0.6889

Optuna did not outperform the best grid-search configuration in this experiment. The grid search achieved a best validation accuracy of **0.8944**, which was substantially higher than the best result obtained from the 10 Optuna trials.

---

# Output Files

Freshly regenerated artifacts are available in **outputs_cuda**:

* part0_activation_loss.png
* part0_optimizer_loss.png
* part0_stability_val_loss.png
* part0_results.json
* part_a_accuracy.png
* part_a_loss.png
* part_a_crazing_patches_misclassified.png
* part_a_results.json
* part_b_val_accuracy.png
* part_b_val_loss.png
* part_b_results.json
* part_c_results.json
* part_c_optuna_results.json
* defect_cnn_best_steplr.pkl
