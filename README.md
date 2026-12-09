### Turbofan Engine Remaining Useful Life (RUL) Predictor Dashboard
This repository houses an end-to-end Machine Learning deployment pipeline that predicts the Remaining Useful Life (RUL) of turbofan engines using simulated sensor logs from the famous NASA CMAPSS FD001 dataset. The predictive engine utilizes a deep Stacked LSTM recurrent neural network built in Keras, presented in an interactive dashboard using Streamlit and Plotly.

📊 Model Performance Results

Algorithm Selected: Stacked LSTM (Winner over GRU)

Test RMSE: 13.3971 
Test R2 Score: 0.8882
NASA Score: 377.5915
🚀 How to Run Locally
Clone your repository (or download the files locally):
git clone <your-repo-link>
cd <repo-folder>
Install dependencies:
pip install -r requirements.txt
Start the Streamlit server:
streamlit run app.py
