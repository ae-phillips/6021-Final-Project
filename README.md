# Machine Learning I Final Project💤📱
## By: Jacob Ellis, Maddie Smith, Jack Brennan, Anna Phillips, and Hannah Dykens
### Is phone usage/doom scrolling a significant predictor in the hours of sleep or quality of sleep someone will get?
  While doom scrolling was only noticeably present in the hierarchical clustering model and one of the bins of the multinomial lasso model, bedtime screen time minutes was a recurring predictor across many models.



### 📁[`01_Kaggle_Cleaning_EDA`](./01_Kaggle_Cleaning_EDA)
Expansive EDA on the Kaggle data titled ["Sleep & Doomscrolling Habits Dataset"](https://www.kaggle.com/datasets/harpartapsingh13/sleep-and-doomscrolling-habits-dataset/data) from Kaggle. This is a fully synthetic dataset since health data is very protected.

### 📁[`02_Models_No_Regularization`](./02_Models_No_Regularization)
[`Sleep_LR_V1.ipynb`](02_Models_No_Regularization/Sleep_LR_V1.ipynb) provides initial data cleaning and implementation of a **linear regression** using almost all coefficients that do not have to do with sleep as predictors for sleep hours per night. This is reflected throughout all the models in this repository in order to attribute effects to habits and personal descriptors. Overall, the model seemed to predict most sleep hours to be between 6.5 to 8 when actual sleep hours were mostly between 6 and 9.5. This was strange and indicated to us that lasso regularization may be helpful to eliminate noisy coefficients.

[`Sleep_MNR_V1.ipynb`](02_Models_No_Regularization/Sleep_MNR_V1.ipynb) provides initial data cleaning and implementation of both **one vs. rest and multinomial regression** to predict sleep quality score using the same predictors from the linear regression. The issue here was that the data was heavily skewed towards higher sleep qualities. Grouping the lower quality sleep scores that were not as frequent seems to help a little, but not by as much as we thought. The category numbers are split into bins as follows: poor (2-3), good(4), and best(5). The final model selected was multinomial over one vs. rest due to a 0.0011 difference in validation log loss between these models. Both models perform better than the baseline of choosing everyone to have the most common sleep quality score of "Best" in terms of validation log loss and macro F1. Ultimately, the multinomial regression test macro F1 is 0.33 and the test log loss is 0.44. This means the model had a difficult time predicting the more rare sleep quality scores.

### 📁[`03_Lasso_Regularization`](./03_Lasso_Regularization)
[`Lasso_MVR_Binned_Sleep_Hours_v1.ipynb`](03_Lasso_Regularization/Lasso_MVR_Binned_Sleep_Hours_v1.ipynb) performs lasso regularization on binned sleep hours with a both **one vs. rest and multinomial regression**. The chosen model based on validation set performance is multinomial regression with lasso which uses a fitted C-value of 0.15 based on 5-fold cross-validation. The baseline for this model is that participants have the most common sleep hour bin of (7.0, 7.5] hours. Both one vs. rest with lasso and multinomial regression with lasso perform better than the baseline in all validation set metrics of log loss, accuracy, and macro F1. The selected regression, multinomial regression with lasso, performs in the following ways on the test set: 0.29 accuracy, 0.17 macro F1, and 1.63 log loss. We are not satisfied by these results and look to explore more ways to model possible relationships.

[`Lasso_Sleep_MNR_V2.ipynb`](03_Lasso_Regularization/Lasso_Sleep_MNR_V2.ipynb) builds on [`Sleep_MNR_V1.ipynb`](02_Models_No_Regularization/Sleep_MNR_V1.ipynb) from folder two by performing lasso on the one vs. rest and multinomial models to predict sleep quality score. The best model is the multinomial regression with lasso using a C-value of 0.08. This keeps seven predictors across the same three sleep quality bins used in the unregularized version of this model. Each bin has different predictors. All predictors went to zero for the 'poor' bin. The most influential predictor in the 'best' bin is bedtime screen time minutes. This model continues to not correctly identify a large share of the more rare bins of 'poor' and 'good.'

[`Sleep_LR_V1_lasso.ipynb`](03_Lasso_Regularization/Sleep_LR_V1_lasso.ipynb) builds on [`Sleep_LR_V1.ipynb`](02_Models_No_Regularization/Sleep_LR_V1.ipynb) from folder 2 by performing lasso on the linear regression. The lasso is done with an alpha of 0.02 and causes the linear regression to go from having 41 predictors to 8. The test adjusted R-squared rises from 0.144 to 0.188 with lasso and the test RMSE drops from 0.762 to 0.756 with lasso. Bedtime screen time minutes is the most dominant predictor in the regularized linear regression. We are still not satisfied with this linear regression, but notice this trend of bed time screen time minutes being prevalent throughout the models.

### 📁[`04_Clustering`](./04_Clustering)
[`hierarchical_clustering_no_sleep_vars.ipynb`](04_Clustering/hierarchical_clustering_no_sleep_vars.ipynb)

[`knn_no_sleep_vars.ipynb`](04_Clustering/knn_no_sleep_vars.ipynb)


### 📁[`05_Deliverables_and_Rubric`](./05_Deliverables_and_Rubric)
[`DS_6021_Final_Project_Rubric.pdf`](05_Deliverables_and_Rubric/DS_6021_Final_Project_Rubric.pdf) contains the rubric for our final presentation and dashboard.

This folder will also contain the PowerPoint presentation we deliver to the class and the Claude statement required by the rubric. 

### 📁[`Dashboard`](./Dashboard) 
This folder contains all the information pertinent to running the dashboard. To run the dashboard from your terminal, have the top-level project folder open and type the below commands. Please note that you only need to run the pip install once and then all you should need to do in the future is run the python statement. 

    pip install -r Dashboard/requirements.txt
    
    python -m streamlit run Dashboard\app.py

The dashboard is also reachable this link: https://ae-phillips.github.io/6021-Final-Project/. This is the same link that is in the about section of this repository.

### 📁[`docs`](./docs)
This folder contains information that creates the github.io page for our dashboard. The way the dashboard is set up makes it so that it must live in its own file outside of the other dashboard contents.


### [`.gitignore`](.gitignore)
This is a standard .gitignore file that we have not edited.




