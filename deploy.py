import streamlit as st
import pandas as pd
import pickle
import os

# ------------------- Paths -------------------
# Get current script directory
current_dir = os.path.dirname(os.path.abspath(__file__))

# Pickle folder (lowercase)
PICKLE_DIR = os.path.join(current_dir, 'pickle')
PREPROCESSOR_PATH = os.path.join(PICKLE_DIR, 'Processing.pkl')
MODEL_PATH = os.path.join(PICKLE_DIR, 'model.pkl')

# ------------------- Load Artifacts -------------------
@st.cache_resource
def load_artifacts():
    try:
        if not os.path.exists(PREPROCESSOR_PATH):
            st.error(f"❌ Preprocessor file not found at {PREPROCESSOR_PATH}")
            return None, None
        if not os.path.exists(MODEL_PATH):
            st.error(f"❌ Model file not found at {MODEL_PATH}")
            st.info("Please run your model.ipynb to save 'model.pkl'.")
            return None, None

        with open(PREPROCESSOR_PATH, 'rb') as f:
            preprocessor = pickle.load(f)

        with open(MODEL_PATH, 'rb') as f_model:
            model = pickle.load(f_model)

        st.success("✅ Artifacts loaded successfully!")
        return preprocessor, model

    except Exception as e:
        st.error(f"An error occurred while loading artifacts: {e}")
        return None, None


# Load preprocessor and model
preprocessor, model = load_artifacts()

# Stop app if not loaded
if preprocessor is None or model is None:
    st.stop()

# ------------------- Streamlit Page Config -------------------
st.set_page_config(page_title='Bank Subscription Prediction', layout='wide')
st.title("🏦 Bank Term Deposit Subscription Prediction")
st.write('Enter customer details on the left to predict if they will subscribe to a term deposit.')

# ------------------- Sidebar Input -------------------
st.sidebar.header("Customer Input Features")

def user_input_features():
    st.sidebar.subheader("Customer Demographics")
    age = st.sidebar.number_input("Age", 18, 100, 35)

    job_options = ['admin.','blue-collar','technician','services','management','retired',
                   'entrepreneur','self-employed','housemaid','unemployed','student','unknown']
    job = st.sidebar.selectbox("Job", job_options, index=0)

    marital_options = ['divorced', 'married', 'single', 'unknown']
    marital = st.sidebar.selectbox("Marital Status", marital_options, index=1)

    education_options = ['basic.4y','basic.6y','basic.9y','high.school','illiterate',
                         'professional.course','university.degree','unknown']
    education = st.sidebar.selectbox("Education Level", education_options, index=6)

    default = st.sidebar.selectbox("Has Credit in Default?", ['no','yes','unknown'], index=0)
    housing = st.sidebar.selectbox("Has Housing Loan?", ['no','yes','unknown'], index=0)
    loan = st.sidebar.selectbox("Has Personal Loan?", ['no','yes','unknown'], index=0)

    st.sidebar.subheader("Last Contact Details")
    contact = st.sidebar.selectbox("Contact Communication Type", ['cellular','telephone'], index=0)
    month = st.sidebar.selectbox("Last Contact Month", 
                                 ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'], index=4)
    day_of_week = st.sidebar.selectbox("Last Contact Day of Week", ['mon','tue','wed','thu','fri'], index=0)
    duration = st.sidebar.number_input("Last Contact Duration (seconds)", 0, 5000, 300)

    st.sidebar.subheader("Campaign Details")
    campaign = st.sidebar.number_input("Contacts This Campaign", 1, 50, 2)
    pdays = st.sidebar.number_input("Days Since Last Contact (999=never)", -1, 999, 999)
    previous = st.sidebar.number_input("Previous Contacts", 0, 30, 0)
    poutcome = st.sidebar.selectbox("Outcome of Previous Campaign", ['failure','nonexistent','success'], index=1)

    st.sidebar.subheader("Economic Indicators")
    emp_var_rate = st.sidebar.number_input("Employment Variation Rate", -4.0, 2.0, 1.1, format="%.1f")
    cons_price_idx = st.sidebar.number_input("Consumer Price Index", 92.0, 95.0, 93.9, format="%.3f")
    cons_conf_idx = st.sidebar.number_input("Consumer Confidence Index", -51.0, -26.0, -42.7, format="%.1f")
    euribor3m = st.sidebar.number_input("Euribor 3 Month Rate", 0.6, 5.1, 4.8, format="%.3f")
    nr_employed = st.sidebar.number_input("Number of Employees", 4900.0, 5230.0, 5191.0, format="%.1f")

    data = {
    'age': age,
    'job': job,
    'marital': marital,
    'education': education,
    'default': default,
    'housing': housing,
    'loan': loan,
    'contact': contact,
    'month': month,
    'day_of_week': day_of_week,
    'duration': duration,
    'campaign': campaign,
    'pdays': pdays,
    'previous': previous,
    'poutcome': poutcome,
    'emp_var_rate': emp_var_rate,      
    'price_idx': cons_price_idx,        
    'conf_idx': cons_conf_idx,          
    'euribor3m': euribor3m,
    'nr_employed': nr_employed     
}

    return pd.DataFrame(data, index=[0])

# Capture user input
input_df = user_input_features()

# Display input data
st.subheader("📋 Customer Data for Prediction")
st.dataframe(input_df)

# ------------------- Prediction -------------------
if st.button("🔮 Predict Subscription"):
    try:
        # 1️⃣ Preprocess
        transformed_data = preprocessor.transform(input_df)

        # 2️⃣ Predict
        prediction = model.predict(transformed_data)
        probability = model.predict_proba(transformed_data)

        # 3️⃣ Display
        st.write("---")
        st.header("📈 Prediction Result")

        prob_no = probability[0][0]
        prob_yes = probability[0][1]

        if prediction[0] == 1 or (isinstance(prediction[0], str) and prediction[0].lower() == 'yes'):
            st.success("✅ Customer WILL Subscribe")
            st.metric(label="Subscription Probability", value=f"{prob_yes:.2%}")
        else:
            st.error("❌ Customer will NOT Subscribe")
            st.metric(label="Non-Subscription Probability", value=f"{prob_no:.2%}")

        # Show probability breakdown
        st.subheader("Prediction Probabilities")
        prob_df = pd.DataFrame({
            'Class': ['Will NOT Subscribe (0)', 'WILL Subscribe (1)'],
            'Probability': [prob_no, prob_yes]
        })
        st.dataframe(prob_df, hide_index=True)

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        st.info("Please ensure your input and preprocessor align with training data.")
