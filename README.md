# Bank Term Deposit Prediction

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-demo_app-FF4B4B?logo=streamlit&logoColor=white)

Exploratory analysis of a bank's telephone marketing campaign and a baseline neural network that estimates whether a client will subscribe to a term deposit. A small Streamlit app (`app.py`) loads the saved model for interactive predictions.

## Highlights

- Data check: 4,521 rows, 17 columns (7 numeric, 9 categorical, plus the target), no missing values and no duplicate rows.
- Pipeline: standard scaling for numeric columns, one-hot encoding for categorical columns, stratified 80/20 train/test split, dense network (128-64-32-1) with early stopping.
- The notebook flags that `duration` (call length) is only known after the call and should be dropped for a real predictive use.

## Dataset

[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), the `bank.csv` file (semicolon-separated). About 4,000 clients said no and 521 said yes (about 11.5% positive). The data is not included in this repo.

## Results

On the 20% test split, from the saved notebook output:

| Metric | Value |
|---|---|
| MAE | 0.147 |
| RMSE | 0.283 |
| R² | 0.211 |

These are **regression-style metrics**: the network has a linear output and MSE loss, trained directly on the 0/1 label. Classification metrics (accuracy, precision, recall, ROC-AUC) were not computed, so the results do not show how well subscribers are identified. R² of 0.21 indicates weak predictive power.

## Limitations

- Regression loss on a binary, imbalanced target; a sigmoid output with binary cross-entropy and class weighting would be more appropriate.
- `unknown` values are replaced with `No`, which merges missing information with genuine answers.
- `duration` is included as a feature, although it is not available before a call.
- `app.py` applies a 0.5 cut-off to the raw network output, which is not a calibrated probability.
- Single split, no tuning, no comparison with simpler baselines.

## Project structure

```
bank-term-deposit-prediction/
├── bank_term_deposit_prediction.ipynb
├── app.py
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/Mark-be4o/bank-term-deposit-prediction.git
cd bank-term-deposit-prediction
pip install -r requirements.txt
jupyter notebook
```

Download `bank.csv` from the UCI page above and place it next to the notebook (on Colab, the notebook prompts for an upload). The final notebook cell saves the fitted preprocessor and model to `Model.pkl`; this file is git-ignored. Once it exists, start the demo with `streamlit run app.py`.

## Next steps

- Reframe as classification and report precision/recall, PR-AUC and ROC-AUC.
- Compare with logistic regression and gradient boosting; handle class imbalance.
- Remove `duration` and re-evaluate.

## License

MIT, see [LICENSE](LICENSE).

## Author

Mark Ayman · [GitHub](https://github.com/Mark-be4o)
