# Introduction and Dataset Overview

The objective of this assignment is to design, implement, evaluate, and interpret decision tree classifiers for a multi-class classification problem. Through systematic analysis, this project provides practical experience in understanding how decision tree parameters affect model structure and performance. It evaluates classification results at both overall and class-specific levels, and interprets classification errors through a careful examination of model behavior and attribute patterns.

This analysis uses the Forest Type Mapping dataset from the UCI Machine Learning Repository. The task is a multi-class classification problem consisting of 4 distinct classes:
* Sugi (s)
* Hinoki (h)
* Mixed deciduous (d)
* Non-forest land (o)

The dataset contains 27 input attributes:
* Attributes 1–9 represent remote sensing measurements from multiple spectral bands.
* Attributes 10–27 represent interpolated spectral information.

---

# Task A: Decision tree construction and comparison  

## Selecting Models

For each depth value in [2,3,4,5,6,7,8,9,10,15,20,25,30,35,40,45,50] we calculate the accuracy and plot the results. 
Note: Depth value of 1 not chosen as that will only result in 2 classifications, whereas we have 4 classes. 

```
clf = tree.DecisionTreeClassifier(max_depth=depth, random_state=67)
clf = clf.fit(X_train, Y_train)
Y_predTrain = clf.predict(X_train)
Y_predTest = clf.predict(X_test)
trainAcc[index] = accuracy_score(Y_train, Y_predTrain)
testAcc[index] = accuracy_score(Y_test, Y_predTest)
```

Notice that I set random_state so that there is no randomness in tie-breaking. When sklearn builds a decision tree, if two features are equally good at splitting the data, it picks one randomly. If we don't set a "random seed", every time a new DecisionTreeClassifier is created for a depth value, it rolls the dice slightly differently. Therefore what we end up seeing is the difference between lucky and unlucky random splits, not the difference between depths, which is something we don't want. 

We get the following charts: 

![alt text](images/dt_accuracy-vs-max-depth.png)

![alt text](images/dt_leaves-vs-max-depth.png)

![alt text](images/dt_levels-vs-max-depth.png)

As we can see, from max-depth 4 and onwards, the number of levels and leaves are constant at 4 and 8 respectively, meaning that the tree generation maxes out at depth 4 and no distinct models are produced. Therefore it seems prudent to choose max-depth values of 2, 3, and 4 as our points of comparision. 

## Testing Models


### MODEL 1: MAX-DEPTH=2

![alt text](images/model1.png)

#### **Overall Classification Accuracy**: 0.8000
#### **Complexity**: 4 nodes 2 levels

#### Confusion Matrix:

```
[[ 74   0  11  20]
 [  0  26   0  12]
 [ 10   0  34   2]
 [  5   5   0 126]]
```
---

### MODEL 2: MAX-DEPTH=3

![alt text](images/model2.png)

#### **Overall Classification Accuracy**: 0.7815
#### **Complexity**: 7 nodes 3 levels

#### Confusion Matrix:
```
[[ 74   0  11  20]
 [  0  29   0   9]
 [ 12   1  32   1]
 [  5  12   0 119]]
 ```
---

### MODEL 3: MAX-DEPTH=4

![alt text](images/model3.png)

#### **Overall Classification Accuracy**: 0.7938
#### **Complexity**: 8 nodes 4 levels

#### Confusion Matrix:

```
[[ 76   0  15  14]
 [  1  29   0   8]
 [ 10   1  35   0]
 [  6  12   0 118]]
 ```
---
## Comparing Models

Based on the generation of the three distinct decision tree models, we can draw the following comparisons regarding their structural complexity, predictive performance, and the underlying trade-offs.

### 1. Model Complexity
Model complexity strictly increases with the `max_depth` parameter up until depth 4, where the tree naturally stops growing for this dataset.
* **Model 1 (Depth 2):** The simplest model, restricted to only 2 levels and 4 leaf nodes. It makes a maximum of two sequential decisions before classifying a sample.
* **Model 2 (Depth 3):** Complexity nearly doubles, expanding to 3 levels and 7 leaf nodes.
* **Model 3 (Depth 4):** Represents the maximum possible complexity for this dataset's feature space, capping out at 4 levels and 8 leaf nodes. 

### 2. Classification Performance
Counter-intuitively, the predictive performance on the test set does not improve as the model learns more complex rules.
* **Model 1** achieved the highest overall classification accuracy at **~80.00%**. Despite being the most structurally constrained, it generalized the best to the unseen test data.
* **Model 2** saw a drop in overall classification accuracy to **~78.15%**. The addition of 3 more leaf nodes caused the model to begin misclassifying instances it had previously predicted correctly in the simpler model.
* **Model 3** recovered slightly to an accuracy of **~79.38%** but still failed to outperform the simplest model. Its additional depth provided no overall advantage over Model 1.

### 3. Observed Trade-offs Between Simplicity and Accuracy
Typically, we expect a trade-off where a simpler model (high bias) has lower accuracy, and a more complex model (higher variance) achieves higher accuracy by capturing finer details. However, in this dataset, the simplest model (Model 1) yielded the best generalization to unseen test data. 

The added complexity in Models 2 and 3 did not translate to better predictive power. The deeper trees began to model the *noise* or specific quirks of the training data rather than the underlying general patterns. Therefore, the ultimate trade-off heavily favors **Model 1**: it is computationally cheaper, infinitely easier for a human to interpret (only 4 leaf nodes), and empirically more accurate on the test set.

---

# Task B: Effect of training/test set exchange  

## Selecting Models

For each depth value in [2,3,4,5,6,7,8,9,10,15,20,25,30,35,40,45,50] we calculate the accuracy and plot the results. 
Note: Depth value of 1 not chosen as that will only result in 2 classifications, whereas we have 4 classes. 

```
clf = tree.DecisionTreeClassifier(max_depth=depth, random_state=67)
clf = clf.fit(X_train, Y_train)
Y_predTrain = clf.predict(X_train)
Y_predTest = clf.predict(X_test)
trainAcc[index] = accuracy_score(Y_train, Y_predTrain)
testAcc[index] = accuracy_score(Y_test, Y_predTest)
```

Notice that I set random_state so that there is no randomness in tie-breaking. When sklearn builds a decision tree, if two features are equally good at splitting the data, it picks one randomly. If we don't set a "random seed", every time a new DecisionTreeClassifier is created for a depth value, it rolls the dice slightly differently. Therefore what we end up seeing is the difference between lucky and unlucky random splits, not the difference between depths, which is something we don't want. 

We get the following charts: 

![alt text](swapped_images/dt_accuracy-vs-max-depth.png)

![alt text](swapped_images/dt_leaves-vs-max-depth.png)

![alt text](swapped_images/dt_levels-vs-max-depth.png)

As we can see, from max-depth 10 and onwards, the number of levels and leaves are constant at 14 and 48 respectively, meaning that the tree generation maxes out at depth 14 and no distinct models are produced. We can see the highest accuracy is obtained at a value depth value of 2 so we choose this for one model. We see that the worst accuracy is observed at depth value of 5, hence this is chosen for the second model. The third model is given the depth value 15, as this is stage at which our tree generation maxes out and our accuracy stablizes. 

## Testing Models


### SWAPPED MODEL 1: MAX-DEPTH=2

![alt text](swapped_images/model1.png)

#### **Overall Classification Accuracy**: 0.8939
#### **Complexity**: 4 nodes 2 levels

#### Confusion Matrix:

```
[[52  0  1  1]
 [ 1 35  0 12]
 [ 3  0 34  0]
 [ 1  2  0 56]]
 ```
---

### SWAPPED MODEL 2: MAX-DEPTH=5

![alt text](swapped_images/model2.png)

#### **Overall Classification Accuracy**: 0.8434
#### **Complexity**: 21 nodes 5 levels

#### Confusion Matrix:

```
[[52  0  1  1]
 [ 4 32  0 12]
 [ 8  0 29  0]
 [ 2  2  1 54]]
 ```
---

### SWAPPED MODEL 3: MAX-DEPTH=15

![alt text](swapped_images/model3.png)

#### **Overall Classification Accuracy**: 0.8535
#### **Complexity**: 48 nodes 14 levels

#### Confusion Matrix:

```
[[50  0  3  1]
 [ 2 34  0 12]
 [ 7  0 30  0]
 [ 1  2  1 55]]
 ```
---

## Comparing Models (Task B: Swapped Dataset)

By exchanging the roles of the training and testing datasets, we observe significant shifts in both model structure and predictive behavior.

### 1. Changes in Model Complexity
The most immediate observation after swapping the datasets is the drastic increase in the structural ceiling of the decision tree. 
* In Task A, the tree reached maximum complexity at **4 levels and 8 leaf nodes**. 
* In Task B, the new training data allowed the tree to grow significantly deeper, maxing out at **14 levels and 48 leaf nodes** (as seen in Model 3). 

This indicates that the data previously held out as the "test set" in Task A contains much more complex, overlapping, or noisy patterns that require deeper splits to separate.

### 2. Changes in Model Performance
Despite the massive increase in potential tree depth, the overall performance narrative mirrors Task A perfectly: **simplicity still wins.**

* **Model 1 (Depth 2)** proved to be the strongest classifier again, achieving an outstanding overall classification accuracy of **~89.39%**. The highly restricted ruleset yielded the most robust predictions on the unseen data.
* **Model 2 (Depth 5)** saw a sharp decline in performance, dropping to **~84.34%** accuracy. The added complexity caused the model to "forget" generalized rules, resulting in higher error rates.
* **Model 3 (Depth 15)** represents the fully overfitted state. While it recovered slightly to **~85.35%**, the addition of 44 extra leaf nodes compared to Model 1 failed to yield any actual predictive benefit on the unseen data. 

### 3. Discussion: Dataset Similarity and Generalization Ability
Comparing the results before and after the swap provides deep insight into both the dataset and the nature of decision trees:

1.  **Dataset Similarity:** The datasets are clearly asymmetric. The original training set (Task A) was relatively simple and "clean," allowing the tree to find optimal splits quickly. The original test set (now the Task B training set) is much more convoluted, forcing the algorithm to build a massive 48-node tree to perfectly classify the training data. This suggests that the original split was not perfectly stratified or that one subset contains significantly more outlier noise.
2.  **Generalization Ability:** The most crucial finding across *both* tasks is the model's generalization ceiling. Whether trained on the "easy" dataset or the "hard" dataset, the tree generalized best when its growth was heavily restricted (`max_depth=2`). 

This proves that the underlying, true signal in this dataset is very simple. The deeper the tree goes, the more it abandons the "true signal" to memorize the "noise" of its specific training subset. Therefore, a highly constrained decision tree provides the most robust and accurate generalization for this specific classification problem.

---

# Task C: Class-wise performance and confusion matrix analysis  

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

---

# Task D: Error case analysis

To understand the limitations of our model, we isolated specific misclassified instances from the original test set using **Task A, Model 1 (Depth 2)**. We focused on the two most frequently confused pairs identified in Task C: True class 'h' predicted as 's', and True class 'd' predicted as 's'.

Based on the decision tree structure, Model 1 relies on two primary thresholds to separate these classes:
1. `b2 <= 35.5` (The root node split, separating 'h'/'s' from 'd'/'o')
2. `pred_minus_obs_H_b1 <= 41.39` (The left-branch split, separating 'h' from 's')

## Error Case 1: True Class 'h' predicted as 's' (12 instances)

**Attribute Comparison (`pred_minus_obs_H_b1`):**
* **Correct 'h' instances** typically have a low average `pred_minus_obs_H_b1` of **33.88**.
* **Correct 's' instances** typically have a high average `pred_minus_obs_H_b1` of **59.22**.
* **The Misclassified 'h' instances**, however, had an average `pred_minus_obs_H_b1` of **49.56**.

**Rule Analysis:** For the model to predict 's' on the left side of the tree, the instance must pass the root node (`b2 <= 35.5`) but fail the second node (`pred_minus_obs_H_b1 <= 41.39`). All of these instances share similar `b2` values (~27-28), routing them correctly to the left branch. However, the correctly classified 'h' instances stay safely below the 41.39 threshold (averaging 33.88), while the 12 misclassified 'h' instances have unusually high `pred_minus_obs_H_b1` values (averaging 49.56). Because the decision tree uses a rigid, hard cut-off, this single attribute crossing the threshold caused the model to route them into the 's' leaf node, despite them fundamentally belonging to class 'h'.

## Error Case 2: True Class 'd' predicted as 's' (20 instances)

**Attribute Comparison (`b2` and `pred_minus_obs_H_b1`):**
* **Correct 'd' instances** typically have a high average `b2` of **45.41**.
* **Correct 's' instances** typically have a low average `b2` of **28.43**.
* **The Misclassified 'd' instances**, however, had an abnormally low average `b2` of **31.45** and a very high `pred_minus_obs_H_b1` of **71.22**.

**Rule Analysis:**
This error is more severe because it occurs at the very first split (the root node). To correctly classify a 'd' instance, the model expects `b2 > 35.5` (sending it down the right branch). As seen above, true 'd' instances easily clear this threshold with an average of 45.41. However, these 20 misclassified 'd' instances had abnormally low `b2` values (31.45), which routed them down the wrong branch from the very beginning. Once on the left branch, the model lacks any leaf nodes capable of predicting class 'd'. Since their `pred_minus_obs_H_b1` values were also very high (71.22), they were dumped into the 's' leaf node by default.

## Error Cases Discussion 

### Limitations of the Decision Tree Model
These error cases highlight a fundamental limitation of shallow decision trees: **axis-aligned orthogonal decision boundaries**. A decision tree cannot evaluate multiple features simultaneously in a weighted manner; it draws rigid, step-like cutoffs based on one feature at a time. If an instance is an outlier on just *one* feature (like the 'd' instances having a low `b2` value), it is sent down the wrong branch entirely. Once a branch is taken, the model completely loses the ability to recover or consider other attributes that might strongly indicate its true class. 

### Challenges of Distinguishing Confused Classes
The dataset poses a significant challenge due to **overlapping feature distributions**. As seen in Error Case 1, the boundaries between classes 'h' and 's' are not perfectly clean. There is a "gray area" where instances of class 'h' naturally exhibit high `pred_minus_obs_H_b1` values (around 49.5), blending directly into the territory of class 's' (around 59.2). Because `max_depth=2` limits the tree to only 4 leaf nodes, the model is forced to draw a hard line in the sand at 41.39, inevitably misclassifying the instances that live in this overlapping boundary zone.

---

# Final Discussion and Conclusion

Through systematic analysis across Tasks A through D, several crucial insights about decision tree classifiers and the Forest Type Mapping dataset emerged. First, model complexity does not inherently correlate with better predictive performance. In both the original and swapped dataset configurations, the simplest decision tree (`max_depth=2`) achieved the highest overall test accuracy (80.00% and 89.39%, respectively). Allowing the tree to grow deeper only introduced overfitting, as the model began to memorize noisy instances rather than learning generalizable thresholds.

Second, exchanging the training and testing sets revealed substantial asymmetries in the data distribution. The original test set proved to be significantly more complex than the original training set, causing the decision tree's structural ceiling to jump from 4 levels to 14 levels. This swap also radically altered the class-wise confusion rates—most notably eliminating the high confusion between class 'd' and 's' that was prevalent in the original split. 

Finally, the error case analysis underscored the limitations of univariate, axis-aligned splits. Misclassifications largely occurred because outlier instances failed a single rigid threshold early in the tree (such as an anomalous `b2` value), permanently routing them away from their true class leaf nodes. Ultimately, this assignment highlighted the importance of balancing simplicity and accuracy, demonstrating that a well-constrained model can effectively navigate overlapping feature spaces while resisting the pitfalls of overfitting.