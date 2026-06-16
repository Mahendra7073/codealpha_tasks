
        # Sales Prediction Report

        ## Executive Summary

        The pipeline identified **Gradient Boosting** as the strongest model for estimating sales from advertising spend.

        ## Methodology

        - Input features: **TV, Radio, Newspaper**
        - Evaluation metrics: **MAE, RMSE, R2**
        - Highest contribution channel: **Tv**

        ## Results

        | model             |      mae |     rmse |   r2_score |
|:------------------|---------:|---------:|-----------:|
| Gradient Boosting | 0.618119 | 0.729496 |   0.98314  |
| Random Forest     | 0.614825 | 0.740948 |   0.982606 |
| Linear Regression | 1.46076  | 1.7816   |   0.899438 |

        ## Conclusions

        - Prioritize the highest-contributing channel in incremental budget tests.
        - Use radio and TV as strong primary levers when correlation and model importance align.
        - Treat newspaper spend as a secondary optimization area unless campaign context suggests otherwise.
