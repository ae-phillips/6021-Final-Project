# Machine Learning I Final Project💤📱
## By: Jacob Ellis, Maddie Smith, Jack Brennan, Anna Phillips, and Hannah Dykens
### Is phone usage/doom scrolling a significant predictor in the hours of sleep or quality of sleep someone will get?
  While doom scrolling was only noticeably present in the hierarchical clustering model, bedtime screen time minutes was a recurring predictor across many models.



### 📁[`01_Kaggle_Cleaning_EDA`](./01_Kaggle_Cleaning_EDA)
Expansive EDA on the Kaggle data titled ["Sleep & Doomscrolling Habits Dataset"](https://www.kaggle.com/datasets/harpartapsingh13/sleep-and-doomscrolling-habits-dataset/data) from Kaggle. This is a fully synthetic dataset since health data is very protected.

### 📁[`02_Models_No_Regularization`](./02_Models_No_Regularization)
[`Sleep_LR_V1.ipynb`](02_Models_No_Regularization/Sleep_LR_V1.ipynb) provides initial data cleaning and implementation of a **linear regression** using almost all coefficients as predictors for sleep hours per night. Overall, the model seemed to predict most sleep hours to be between 6.5 to 8 when actual sleep hours were mostly between 6 and 9.5. This was strange and indicated to us that lasso regularization may be helpful to eliminate noisy coefficients.

[`Sleep_MNR_V1.ipynb`](02_Models_No_Regularization/Sleep_MNR_V1.ipynb) provides initial data cleaning and implementation of both **one vs. rest and multinomial regression** using almost all coefficients as predictors for sleep quality score. The issue here was that the data was heavily skewed towards higher sleep qualities. Grouping the lower quality sleep scores that were not as frequent did not seem to help by much. The best model selected was one vs. rest with a higher test macro F1 by ~ 0.05 and a lower test log loss by ~ 0.07 from predicting that all participants have a the most common sleep quality score (the baseline). This indicates that this model may need lasso regularization to be better than the baseline.

### 📁[`03_Lasso_Regularization`](./03_Lasso_Regularization)
[`Lasso_MVR_Binned_Sleep_Hours_v1.ipynb`](03_Lasso_Regularization/Lasso_MVR_Binned_Sleep_Hours_v1.ipynb) performs lasso regularization on binned sleep hours with a both **one vs. rest and multinomial regression**. The chosen model based on test set performance is one vs. rest with lasso which uses a fitted C-value of 0.15 based on 5-fold cross-validation with a higher macro F1 by ~ 0.1 and a lower test log loss by ~ 0.08 from predicting that all participants have the most common sleep hour bin of (7.0, 7.5] hours (the new baseline). This indicates that the model is still not performing extremely well, but at least it is beating the baseline.

[`Lasso_Sleep_MNR_V2.ipynb`](03_Lasso_Regularization/Lasso_Sleep_MNR_V2.ipynb) builds on [`Sleep_MNR_V1.ipynb`](02_Models_No_Regularization/Sleep_MNR_V1.ipynb) from folder 2 by performing lasso on the one vs. rest and multinomial models to predict sleep quality score. The best model is the multinomial regression with lasso with a C-value of 0.117. This keeps 9 predictors across 3 bins of sleep quality score. The bins of sleep quality score are: poor (2-3), good(4), and best(5). Each bin has different predictors. All predictors went to zero for the 'poor' bin. The most influential predictor in the 'best' bin is bedtime screen time minutes. This model continues to not correctly identify a large share of the more rare bins of 'poor' and 'good.'

[`Sleep_LR_V1_lasso.ipynb`](03_Lasso_Regularization/Sleep_LR_V1_lasso.ipynb) builds on [`Sleep_LR_V1.ipynb`](02_Models_No_Regularization/Sleep_LR_V1.ipynb) from folder 2 by performing lasso on the linear regression. The lasso is done with an alpha of 0.02 and causes the linear regression to go from having 43 predictors to 8. The test adjusted R-squared rises from 0.141 to 0.187 with lasso and the test RMSE drops from 0.763 to 0.756 with lasso. Bedtime screen time minutes is the most dominant predictor in the regularized linear regression. We are still not satisfied with this linear regression, but notice this trend of bed time screen time minutes being prevalent throughout the models.

### 📁[`04_Clustering`](./04_Clustering)

[`hierarchical_clustering.ipynb`](04_Clustering/hierarchical_clustering.ipynb) contains our initial attempt at hierarchical clustering. Ultimately this contains incorrect logic as we create the clusters using outcome variables that we then use to compare the clusters. In order to compare the clusters to see if they naturally form with the predictors to make two groups that have different sleep 

[`hierarchical_clustering_no_sleep_vars.ipynb`](04_Clustering/hierarchical_clustering_no_sleep_vars.ipynb) 

[`knn.ipynb`](04_Clustering/knn.ipynb) contains our initial attempt at a K-Nearest Neighbors Model. Ultimately this contains incorrect logic as we 

[`knn_no_sleep_vars.ipynb`](04_Clustering/knn_no_sleep_vars.ipynb)


### 📁[`05_Deliverables_and_Rubric`](./05_Deliverables_and_Rubric)

[`DS_6021_Final_Project_Rubric.pdf`](05_Deliverables_and_Rubric/DS_6021_Final_Project_Rubric.pdf) contains the rubric for our final presentation and dashboard.

### 📁[`Dashboard`](./Dashboard) 
This folder contains all the information pertinent to running the dashboard. To run the dashboard from your terminal, have the top-level project folder open and type the below commands. Please note that you only need to run the pip install once and then all you should need to do in the future is run the python statement. 

    pip install -r Dashboard/requirements.txt
    
    python -m streamlit run Dashboard\app.py

The dashboard is also reachable this link: https://ae-phillips.github.io/6021-Final-Project/. This is the same link that is in the about section of this repository.


### [`.gitignore`](.gitignore)
This is a standard .gitignore file that we have not edited.




