# Class-Wise Performance & Confusion Matrix Analysis (Task C)

For this analysis, we will compare **Model 1 from Task A** (Original Data Split, `max_depth=2`) and **Swapped Model 1 from Task B** (Swapped Data Split, `max_depth=2`). These models were chosen because they represent the highest-performing generalized models from both dataset configurations, allowing us to see how the dataset swap specifically influenced individual class predictions. 

*(Note: Based on the dataset, the confusion matrix rows/columns correspond to the classes `['d', 'h', 'o', 's']` in that order).*

## 1. Class-Wise Classification Accuracy

By analyzing the diagonal and row totals of the confusion matrices, we can calculate the classification accuracy for each individual class. 

**Task A - Model 1 (Depth 2):**
* **Class 'd':** 74 correct out of 105 total instances = **70.48% accuracy**
* **Class 'h':** 26 correct out of 38 total instances = **68.42% accuracy**
* **Class 'o':** 34 correct out of 46 total instances = **73.91% accuracy**
* **Class 's':** 126 correct out of 136 total instances = **92.65% accuracy**
```
[[ 74   0  11  20]
 [  0  26   0  12]
 [ 10   0  34   2]
 [  5   5   0 126]]
 ```

**Task B - Swapped Model 1 (Depth 2):**
* **Class 'd':** 52 correct out of 54 total instances = **96.30% accuracy**
* **Class 'h':** 35 correct out of 48 total instances = **72.92% accuracy**
* **Class 'o':** 34 correct out of 37 total instances = **91.89% accuracy**
* **Class 's':** 56 correct out of 59 total instances = **94.92% accuracy**
```
[[52  0  1  1]
 [ 1 35  0 12]
 [ 3  0 34  0]
 [ 1  2  0 56]]
 ```

**Observation:** Class 's' is consistently the easiest for the tree to identify across both splits (>92% accuracy). However, classes 'd' and 'o' saw a massive jump in accuracy in Task B. This further proves the asymmetry between the two data subsets discussed in Task B.

## 2. Frequently Confused Class Pairs

Looking at the off-diagonal entries in the matrices, we can identify specific pairs of classes that the decision tree struggles to distinguish. 

### Pair 1: Class 'h' and Class 's'
This is the most persistently confused pair across both models.
* **Task A (Model 1):** * Proportion of 'h' misclassified as 's': 12 out of 38 (**31.58%**)
    * Proportion of 's' misclassified as 'h': 5 out of 136 (**3.68%**)
* **Task B (Swapped Model 1):** * Proportion of 'h' misclassified as 's': 12 out of 48 (**25.00%**)
    * Proportion of 's' misclassified as 'h': 2 out of 59 (**3.39%**)

**Comment:** The misclassified instance proportions for this pair remain highly similar across both models. The confusion is heavily unidirectional: the model frequently mistakes class 'h' for class 's' (~25-31% of the time), but rarely mistakes class 's' for class 'h' (~3% of the time). This suggests an inherent overlap in the feature space between these two classes that persists regardless of how the training/test data is split.

### Pair 2: Class 'd' and Class 's'
This pair exhibits a high level of confusion in Task A, but almost none in Task B.
* **Task A (Model 1):** * Proportion of 'd' misclassified as 's': 20 out of 105 (**19.05%**)
    * Proportion of 's' misclassified as 'd': 5 out of 136 (**3.68%**)
* **Task B (Swapped Model 1):** * Proportion of 'd' misclassified as 's': 1 out of 54 (**1.85%**)
    * Proportion of 's' misclassified as 'd': 1 out of 59 (**1.69%**)

**Comment:** The misclassified proportions for this pair change drastically across the models. In Task A, nearly 1 in 5 samples of class 'd' were incorrectly labeled as 's'. However, in Task B, this confusion practically disappears (dropping to under 2%). This indicates that the confusion between 'd' and 's' is *not* a universal characteristic of the classes. Instead, the original test set in Task A contained a specific, noisy subset of 'd' instances that were very hard to distinguish. Once those instances were moved into the training set for Task B, the tree easily learned to separate them.