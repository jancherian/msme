# MSME Growth Platform

Welcome to the **MSME Growth Platform**, a powerful and interactive Streamlit application designed to provide data-driven advisory, growth predictions, and policy optimization for Micro, Small, and Medium Enterprises (MSMEs).

## 🚀 Features

*   **Single MSME Advisory**: Provides tailored recommendations and growth predictions for individual businesses based on their specific profile, financials, and operational details.
*   **Policy Optimization**: Offers a macro-level view of policy impact, allowing stakeholders to simulate the effectiveness of various government schemes across different MSME sectors and regions.
*   **Advanced ML Predictions**: Utilizes a trained Random Forest model (`growth_model.joblib`) to forecast revenue growth trajectories.
*   **Interactive Visualizations**: Generates dynamic, responsive charts using Plotly to display growth forecasts, peer comparisons, and scheme allocations.
*   **Modern Glassmorphism UI**: Features a sleek, dark-themed user interface with blurred glass panels built entirely with Streamlit and custom CSS.
*   **Cinematic Background Animation**: Includes a stunning, AI-generated abstract technology background running seamlessly with CSS-animated circuit data particles, creating an immersive user experience.

## 🛠️ Technology Stack

*   **Frontend / Framework**: [Streamlit](https://streamlit.io/)
*   **Data Manipulation**: Pandas, NumPy
*   **Machine Learning**: Scikit-Learn (Random Forest Regressor)
*   **Data Visualization**: Plotly Express & Plotly Graph Objects
*   **Styling**: Custom CSS (Glassmorphism UI, Base64 embedded backgrounds, Keyframe animations)

## 📁 Project Structure

```
msme/
├── msme_project/
│   ├── app.py                  # Main Streamlit application and UI logic
│   ├── generate_data.py        # Script to generate synthetic MSME dataset
│   ├── optimize.py             # Logic for policy optimization and scheme allocation
│   ├── simulate_schemes.py     # Simulates the impact of different schemes
│   ├── train_model.py          # Script to train the Random Forest growth prediction model
│   ├── growth_model.joblib     # Pre-trained ML model artifact
│   ├── label_encoders.joblib   # Label encoders for categorical data
│   ├── scaler.joblib           # StandardScaler for numerical features
│   └── data/
│       ├── msme_data.csv       # Synthetic historical MSME dataset
│       └── scheme_data.csv     # Data outlining various government schemes
```

## ⚙️ How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/jancherian/msme.git
   cd msme/msme_project
   ```

2. **Setup virtual environment & install dependencies** (assuming you have Python installed):
   ```bash
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1  # On Windows
   # source .venv/bin/activate   # On macOS/Linux
   pip install streamlit pandas plotly scikit-learn requests streamlit-lottie
   ```

3. **Run the application:**
   ```bash
   streamlit run app.py
   ```
   The application will automatically open in your default web browser at `http://localhost:8501`.

## 🎨 UI & Aesthetics

The platform was explicitly designed to be visually striking. It avoids native Streamlit defaults in favor of:
*   **Custom CSS Styling**: Hiding structural elements (headers/footers) for a clean dashboard look.
*   **AI Background**: A Base64-encoded abstract technology wallpaper runs instantly behind the app.
*   **CSS Animations**: Glowing data "electrons" travel across horizontal, vertical, and diagonal circuit paths in the background.

## 📄 License

This project is open-source.