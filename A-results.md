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

![alt text](images/dt_accuracy-vs-max-depth.png)

![alt text](images/dt_leaves-vs-max-depth.png)

![alt text](images/dt_levels-vs-max-depth.png)

As we can see, from max-depth 4 and onwards, the number of levels and leaves are constant at 4 and 8 respectively, meaning that the tree generation maxes out at depth 4 and no distinct models are produced. Therefore it seems prudent to choose max-depth values of 2, 3, and 4 as our points of comparision. 

# Testing Models

## MODEL 1: MAX-DEPTH=2

![alt text](images/model1.png)

### **Overall Classification Accuracy**: 0.8000
### **Complexity**: 4 nodes 2 levels

### **Confusion Matrix**:

![alt text](images/confusion_matrix_model1.png)

---

## MODEL 2: MAX-DEPTH=3

![alt text](images/model2.png)

### **Overall Classification Accuracy**: 0.7815
### **Complexity**: 7 nodes 3 levels

### **Confusion Matrix**:

![alt text](images/confusion_matrix_model2.png)

---

## MODEL 3: MAX-DEPTH=4

![alt text](images/model3.png)

### **Overall Classification Accuracy**: 0.7938
### **Complexity**: 8 nodes 4 levels

### **Confusion Matrix**:

![alt text](images/confusion_matrix_model3.png)

---

# Comparing Models

Based on the generation of the three distinct decision tree models, we can draw the following comparisons regarding their structural complexity, predictive performance, and the underlying trade-offs.

### 1. Model Complexity
Model complexity strictly increases with the `max_depth` parameter up until depth 4, where the tree naturally stops growing for this dataset.
* **Model 1 (Depth 2):** The simplest model, restricted to only 2 levels and 4 leaf nodes. It makes a maximum of two sequential decisions before classifying a sample.
* **Model 2 (Depth 3):** Complexity nearly doubles, expanding to 3 levels and 7 leaf nodes.
* **Model 3 (Depth 4):** Represents the maximum possible complexity for this dataset's feature space, capping out at 4 levels and 8 leaf nodes. 

### 2. Classification Performance
Counter-intuitively, the predictive performance on the test set does not improve as the model learns more complex rules.
* **Model 1** achieved the highest overall classification accuracy at **~80.00%**. Looking at its confusion matrix, it performs particularly well at identifying class 's' (126 correct predictions), though its limited leaves force it to occasionally misclassify other classes as 's' (such as misclassifying 'd' as 's' 20 times, and 'h' as 's' 12 times).
* **Model 2** saw a drop in overall classification accuracy to **~78.15%**. The addition of 3 more leaf nodes caused the model to start misclassifying samples it previously got right. Specifically, it became overly sensitive to class 'h', misclassifying true 's' samples as 'h' 12 times (up from only 5 times in Model 1). This caused its correct 's' predictions to drop from 126 down to 119.
* **Model 3** recovered slightly to an accuracy of **~79.38%** but still failed to outperform the simplest model. While its extra complexity allowed it to slightly improve its predictions for classes 'd' and 'o', it retained the same flawed logic for class 's' as Model 2, failing to reach the baseline performance of Model 1.

### 3. Observed Trade-offs Between Simplicity and Accuracy
Typically, we expect a trade-off where a simpler model (high bias) has lower accuracy, and a more complex model (higher variance) achieves higher accuracy by capturing finer details. However, in this dataset, the simplest model (Model 1) yielded the best generalization to unseen test data. 

The added complexity in Models 2 and 3 did not translate to better predictive power. As seen in the confusion matrices, the deeper trees began to model the *noise* or specific quirks of the training data rather than the underlying general patterns (e.g., creating a highly specific rule that accidentally classified 12 's' samples as 'h'). Therefore, the ultimate trade-off heavily favors **Model 1**: it is computationally cheaper, infinitely easier for a human to interpret (only 4 leaf nodes), and empirically more accurate on the test set.