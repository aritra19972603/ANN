# Customer Churn Prediction with an ANN

A small artificial neural network (ANN) that predicts whether a bank customer will leave the bank (churn). The model is trained in a Jupyter notebook with TensorFlow/Keras, and a Streamlit web app lets you enter a customer's details and see the predicted churn probability.

## Dataset

`Churn_Modelling.csv` has 10,000 bank customers. Each row has:

| Column | Description |
|---|---|
| `CreditScore` | Customer's credit score |
| `Geography` | Country: France, Germany or Spain |
| `Gender` | Male or Female |
| `Age` | Age in years |
| `Tenure` | Years as a customer (0–10) |
| `Balance` | Account balance |
| `NumOfProducts` | Number of bank products used (1–4) |
| `HasCrCard` | Has a credit card (1) or not (0) |
| `IsActiveMember` | Active member (1) or not (0) |
| `EstimatedSalary` | Estimated yearly salary |
| `Exited` | **Target:** left the bank (1) or stayed (0) |

`RowNumber`, `CustomerId` and `Surname` are dropped before training.

## How the model is built

All of this happens in [experiments.ipynb](experiments.ipynb):

1. **Preprocessing:** `Gender` is label-encoded, `Geography` is one-hot encoded, and the data is split 80/20 into train and test sets and standardized with `StandardScaler`.
2. **Model:** a Keras `Sequential` network:
   - Dense, 64 units, ReLU
   - Dense, 32 units, ReLU
   - Dense, 1 unit, sigmoid (churn probability)
3. **Training:** Adam optimizer, binary cross-entropy loss, up to 100 epochs. Early stopping watches validation loss (patience 10) and restores the best weights.
4. **Outputs:** the trained model (`model.h5`) and the fitted preprocessors (`scaler.pkl`, `label_encoder_gender.pkl`, `onehotencoder_geo.pkl`), which the app and the prediction notebook load.

Training is logged to `logs/fit/` for TensorBoard.

## Project structure

```
├── app.py                     # Streamlit app for interactive predictions
├── experiments.ipynb          # Data preprocessing, model training, evaluation
├── prediction.ipynb           # Load the saved model and predict for one customer
├── Churn_Modelling.csv        # Dataset
├── model.h5                   # Trained Keras model
├── scaler.pkl                 # Fitted StandardScaler
├── label_encoder_gender.pkl   # Fitted LabelEncoder for Gender
├── onehotencoder_geo.pkl      # Fitted OneHotEncoder for Geography
├── logs/fit/                  # TensorBoard training logs
├── requirements.txt           # Python dependencies
└── run_app.bat                # Windows shortcut to start the app
```

## Setup

You need Python 3.9–3.12. Create a virtual environment and install the dependencies:

```bash
git clone https://github.com/aritra19972603/ANN.git
cd ANN
python -m venv tfenv
```

Activate it:

- Windows: `tfenv\Scripts\activate`
- macOS/Linux: `source tfenv/bin/activate`

Then install:

```bash
pip install -r requirements.txt
```

The environment is called `tfenv` because `run_app.bat` looks for it under that name. It isn't committed to the repo, so create it yourself.

## Usage

### Run the web app

```bash
streamlit run app.py
```

On Windows you can double-click `run_app.bat` instead. It runs the app with the `tfenv` environment, whatever terminal you use.

Streamlit opens the app in your browser (by default at http://localhost:8501). Pick the customer's geography, gender, age and other details, and the app shows the churn probability. A probability above 0.5 means the customer is likely to churn.

### Retrain the model

Open `experiments.ipynb` and run all cells. This overwrites `model.h5` and the `.pkl` files and adds a new run to `logs/fit/`.

### Look at the training curves

```bash
tensorboard --logdir logs/fit
```

### Predict in a notebook

`prediction.ipynb` loads the saved model and preprocessors and predicts churn for one example customer. Change the `input_data` dictionary to try other customers.
