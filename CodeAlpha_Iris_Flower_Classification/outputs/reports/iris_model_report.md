
        # Iris Model Report

        ## Executive Summary

        The pipeline trained five classification models on the Iris dataset and selected **SVM** as the best performer.

        ## Methodology

        - Rows after cleaning: **150**
        - Features used: **SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm**
        - Test size: **20%**

        ## Results

        | model               |   accuracy |   precision |   recall |   f1_score |
|:--------------------|-----------:|------------:|---------:|-----------:|
| SVM                 |   0.966667 |    0.969697 | 0.966667 |   0.966583 |
| Logistic Regression |   0.933333 |    0.933333 | 0.933333 |   0.933333 |
| Decision Tree       |   0.933333 |    0.933333 | 0.933333 |   0.933333 |
| KNN                 |   0.933333 |    0.944444 | 0.933333 |   0.93266  |
| Random Forest       |   0.9      |    0.902357 | 0.9      |   0.899749 |

        ## Conclusion

        Petal measurements remain the strongest predictive signals, and the saved model is ready for repeatable CLI inference.
