import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Set page layout
st.set_page_config(page_title="Ad Budget Optimization", layout="wide")

st.title("Advertising Budget Optimization & Sales Prediction")
st.write(
    "This application uses a Polynomial Regression model to analyze the impact of "
    "TV, Radio, and Newspaper advertising budgets on product sales, specifically "
    "highlighting how higher spending levels can lead to diminishing returns."
)

# Load Dataset
@st.cache_data
def load_data():
    # Expecting the downloaded Advertising.csv in the same directory
    try:
        data = pd.read_csv("advertising.csv")
        # Drop unnamed index column if it exists
        if "Unnamed: 0" in data.columns:
            data = data.drop(columns=["Unnamed: 0"])
        return data
    except FileNotFoundError:
        st.error("Please download the Advertising Dataset and place 'Advertising.csv' in the project directory.")
        return None

df = load_data()

if df is not None:
    # Sidebar for User Input Predictions
    st.sidebar.header("Predict Custom Budget ROI")
    st.sidebar.write("Adjust the sliders to simulate sales based on ad spend.")
    
    # Get max values from data to set reasonable slider limits
    max_tv = float(df["TV"].max())
    max_radio = float(df["Radio"].max())
    max_newspaper = float(df["Newspaper"].max())
    
    input_tv = st.sidebar.slider("TV Budget ($k)", 0.0, max_tv * 1.5, float(df["TV"].mean()))
    input_radio = st.sidebar.slider("Radio Budget ($k)", 0.0, max_radio * 1.5, float(df["Radio"].mean()))
    input_newspaper = st.sidebar.slider("Newspaper Budget ($k)", 0.0, max_newspaper * 1.5, float(df["Newspaper"].mean()))

    # Model Training Configuration
    # Degree 2 is ideal for capturing the curvature of diminishing returns without overfitting
    X = df[["TV", "Radio", "Newspaper"]]
    y = df["Sales"]
    
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_poly = poly.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.2, random_state=42)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Evaluate Model
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    # Display Prediction Result in Sidebar
    user_input = np.array([[input_tv, input_radio, input_newspaper]])
    user_input_poly = poly.transform(user_input)
    predicted_sales = model.predict(user_input_poly)[0]
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Predicted Sales")
    st.sidebar.metric(label="Estimated Sales Units", value=f"{predicted_sales:.2f}k")
    
    # Main Dashboard Layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model Performance Metrics")
        st.write(
            "By using Polynomial Features, the model fits the curved, non-linear patterns "
            "found in real-world marketing data much better than standard linear formulas."
        )
        metric_col1, metric_col2 = st.columns(2)
        metric_col1.metric("R-squared (Accuracy)", f"{r2*100:.1f}%")
        metric_col2.metric("Root Mean Squared Error", f"{rmse:.2f}")
        
    with col2:
        st.subheader("Dataset Overview")
        st.write("A quick glance at the historical dataset used to train the machine learning model.")
        st.dataframe(df.head(5), use_container_width=True)

    st.markdown("---")
    st.subheader("Visualizing Non-Linear Relationships & Diminishing Returns")
    st.write(
        "The plots below isolate each channel to showcase the trends. Notice how the trend lines "
        "bend, demonstrating that pouring infinite money into a single channel eventually yields fewer sales rewards."
    )
    
    # Generate charts to show non-linear fits for each channel
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    channels = ["TV", "Radio", "Newspaper"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    
    for i, channel in enumerate(channels):
        # Scatter actual data
        axes[i].scatter(df[channel], df["Sales"], alpha=0.5, color="gray", label="Actual Data")
        
        # Fit a local single-feature polynomial to show the trend line clearly
        feat_poly = PolynomialFeatures(degree=2, include_bias=False)
        X_feat_poly = feat_poly.fit_transform(df[[channel]])
        feat_model = LinearRegression().fit(X_feat_poly, df["Sales"])
        
        # Line for trend
        x_line = np.linspace(0, df[channel].max() * 1.5, 100).reshape(-1, 1)
        x_line_poly = feat_poly.transform(x_line)
        y_line = feat_model.predict(x_line_poly)
        
        axes[i].plot(x_line, y_line, color=colors[i], linewidth=3, label="Polynomial Fit")
        
        # Highlight user input position
        current_input = [input_tv, input_radio, input_newspaper][i]
        current_input_poly = feat_poly.transform([[current_input]])
        current_pred = feat_model.predict(current_input_poly)[0]
        axes[i].scatter(current_input, current_pred, color="red", s=150, zorder=5, label="Your Setting")
        
        axes[i].set_title(f"{channel} Budget vs Sales")
        axes[i].set_xlabel(f"{channel} Budget ($k)")
        axes[i].set_ylabel("Sales")
        axes[i].legend()
        axes[i].grid(True, linestyle="--", alpha=0.6)
        
    st.pyplot(fig)
    
    st.markdown("---")
    st.subheader("Strategic Marketing Takeaways")
    st.markdown(
        """
        1. **TV Budget Curves:** TV advertising often shows a strong early push that eventually flattens out. Keeping spend in the sweet spot maximizes your return on investment.
        2. **Radio vs Newspaper:** Radio typically exhibits a higher slope efficiency compared to Newspaper, meaning every dollar spent on Radio generally drives more sales momentum than Newspaper.
        3. **Budget Reallocation:** If your current slider configuration places you on a flat section of any curve, consider reallocating those funds to a channel where the curve is steeper to achieve better overall efficiency.
        """
    )