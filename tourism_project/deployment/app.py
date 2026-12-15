
import os
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model_path = os.path.join(
    os.path.dirname(__file__),
    "MLOPS/tourism_project/deployment/best_tourism_model_v1.joblib"
)

model = joblib.load(model_path)

# App Title
st.title("Tourism Package Purchase Prediction App")

st.write("""
This application predicts whether a customer is likely to purchase a tourism package
based on demographic, travel, and personal information.
""")

# =========================
# User Inputs
# =========================

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=35
)

typeof_contact = st.selectbox(
    "Type of Contact",
    ["Self Inquiry", "Company Invited"]
)

city_tier = st.selectbox(
    "City Tier",
    [1, 2, 3]
)

occupation = st.selectbox(
    "Occupation",
    [
        "Salaried",
        "Small Business",
        "Large Business",
        "Freelancer"
    ]
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

number_of_person_visiting = st.number_input(
    "Number of Persons Visiting",
    min_value=1,
    max_value=20,
    value=2
)

preferred_property_star = st.selectbox(
    "Preferred Property Star Rating",
    [1, 2, 3, 4, 5]
)

marital_status = st.selectbox(
    "Marital Status",
    ["Single", "Married", "Divorced"]
)

number_of_trips = st.number_input(
    "Number of Trips per Year",
    min_value=0,
    max_value=50,
    value=2
)

passport = st.selectbox(
    "Has Passport?",
    [0, 1]
)

own_car = st.selectbox(
    "Owns a Car?",
    [0, 1]
)

number_of_children_visiting = st.number_input(
    "Number of Children Visiting",
    min_value=0,
    max_value=10,
    value=0
)

designation = st.selectbox(
    "Designation",
    [
        "Executive",
        "Manager",
        "Senior Manager",
        "AVP",
        "VP"
    ]
)

monthly_income = st.number_input(
    "Monthly Income",
    min_value=1000,
    max_value=500000,
    value=30000
)

# =========================
# Create Input DataFrame
# =========================

input_data = pd.DataFrame([{
    "Age": age,
    "TypeofContact": typeof_contact,
    "CityTier": city_tier,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": number_of_person_visiting,
    "PreferredPropertyStar": preferred_property_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": number_of_trips,
    "Passport": passport,
    "OwnCar": own_car,
    "NumberOfChildrenVisiting": number_of_children_visiting,
    "Designation": designation,
    "MonthlyIncome": monthly_income
}])

# =========================
# Prediction
# =========================

if st.button("Predict Package Purchase"):

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success(
            f"Customer is likely to purchase the tourism package.\n\n"
            f"Probability: {probability:.2%}"
        )
    else:
        st.error(
            f"Customer is unlikely to purchase the tourism package.\n\n"
            f"Probability: {probability:.2%}"
        )

    st.subheader("Input Summary")
    st.dataframe(input_data)
