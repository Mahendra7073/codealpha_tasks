
        # Car Price Prediction Report

        ## Executive Summary

        The pipeline was adapted to the real Kaggle file **car data.csv** and selected **XGBoost** as the best regression model.

        ## Methodology

        - Rows after cleaning: **296**
        - Selected features: **car_name, brand, year, vehicle_age, present_price, driven_kms, fuel_type, selling_type, transmission, owner**
        - Target variable: **selling_price**

        ## Results

        | model             |      mae |     mse |    rmse |   r2_score |
|:------------------|---------:|--------:|--------:|-----------:|
| XGBoost           | 0.834967 | 4.49957 | 2.12122 |   0.853218 |
| Random Forest     | 0.793155 | 5.68791 | 2.38493 |   0.814452 |
| Gradient Boosting | 0.882474 | 7.81967 | 2.79637 |   0.744911 |
| Linear Regression | 1.52293  | 9.27642 | 3.04572 |   0.69739  |

        ## Conclusions

        Present price and vehicle age are the strongest pricing signals, while driven kilometers and transmission add market context.
