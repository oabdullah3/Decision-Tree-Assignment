# Selecting Models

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

# Testing Models

## SWAPPED MODEL 1: MAX-DEPTH=2

![alt text](swapped_images/model1.png)

### **Overall Classification Accuracy**: 0.8939
### **Complexity**: 4 nodes 2 levels

### Confusion Matrix:

![alt text](swapped_images/confusion_matrix_model1.png)

---

## SWAPPED MODEL 2: MAX-DEPTH=5

![alt text](swapped_images/model2.png)

### **Overall Classification Accuracy**: 0.8434
### **Complexity**: 21 nodes 5 levels

### Confusion Matrix:

![alt text](swapped_images/confusion_matrix_model2.png)

---

## SWAPPED MODEL 3: MAX-DEPTH=15

![alt text](swapped_images/model3.png)

### **Overall Classification Accuracy**: 0.8535
### **Complexity**: 48 nodes 14 levels

### Confusion Matrix:

![alt text](swapped_images/confusion_matrix_model3.png)

---
# Comparing Models (Task B: Swapped Dataset)

By exchanging the roles of the training and testing datasets, we observe significant shifts in both model structure and predictive behavior.

### 1. Changes in Model Complexity
The most immediate observation after swapping the datasets is the drastic increase in the structural ceiling of the decision tree. 
* In Task A, the tree reached maximum complexity at **4 levels and 8 leaf nodes**. 
* In Task B, the new training data allowed the tree to grow significantly deeper, maxing out at **14 levels and 48 leaf nodes** (as seen in Model 3). 

This indicates that the data previously held out as the "test set" in Task A contains much more complex, overlapping, or noisy patterns that require deeper splits to separate.

### 2. Changes in Model Performance
Despite the massive increase in potential tree depth, the overall performance narrative mirrors Task A perfectly: **simplicity still wins.**

* **Model 1 (Depth 2)** proved to be the strongest classifier again, achieving an outstanding overall classification accuracy of **~89.39%**. Its confusion matrix shows highly robust predictions across all classes, specifically perfectly isolating the majority of class 's' (56 correct) and 'd' (52 correct) with minimal misclassification.
* **Model 2 (Depth 5)** saw a sharp decline in performance, dropping to **~84.34%** accuracy. Looking at its matrix, the added complexity caused it to "forget" generalized rules, resulting in higher misclassifications (e.g., misclassifying true 'd' samples as 'h' and 'o' more frequently than Model 1).
* **Model 3 (Depth 15)** represents the fully overfitted state. While it recovered slightly to **~85.35%**, the addition of 44 extra leaf nodes compared to Model 1 failed to yield any actual predictive benefit on the unseen data. 

### 3. Discussion: Dataset Similarity and Generalization Ability
Comparing the results before and after the swap provides deep insight into both the dataset and the nature of decision trees:

1.  **Dataset Similarity:** The datasets are clearly asymmetric. The original training set (Task A) was relatively simple and "clean," allowing the tree to find optimal splits quickly. The original test set (now the Task B training set) is much more convoluted, forcing the algorithm to build a massive 48-node tree to perfectly classify the training data. This suggests that the original split was not perfectly stratified or that one subset contains significantly more outlier noise.
2.  **Generalization Ability:** The most crucial finding across *both* tasks is the model's generalization ceiling. Whether trained on the "easy" dataset or the "hard" dataset, the tree generalized best when its growth was heavily restricted (`max_depth=2`). 

This proves that the underlying, true signal in this dataset is very simple. The deeper the tree goes (Depth 5 or Depth 15), the more it abandons the "true signal" to memorize the "noise" of its specific training subset. Therefore, a highly constrained decision tree provides the most robust and accurate generalization for this specific classification problem.