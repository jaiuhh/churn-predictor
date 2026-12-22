import streamlit as st
import pandas as pd

st.title("Customer Churn Predictor")

df = pd.read_csv("churn.csv")

# Fix: TotalCharges has blank cells, so turn it into numbers
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()

st.subheader("1. The data")
st.write("Rows and columns:", df.shape)
st.dataframe(df.head())

st.subheader("2. How many customers left?")
st.write(df["Churn"].value_counts())
st.bar_chart(df["Churn"].value_counts())

st.subheader("3. Churn by contract type")
st.bar_chart(pd.crosstab(df["Contract"], df["Churn"]))

st.subheader("4. Monthly charges: who leaves?")
st.bar_chart(df.groupby("Churn")["MonthlyCharges"].mean())

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.subheader("5. Train a model")

# Turn text columns into numbers so the model can read them
X = pd.get_dummies(df.drop(columns=["customerID", "Churn"]), drop_first=True)
y = (df["Churn"] == "Yes").astype(int)

# Keep 20% of customers hidden to test the model fairly
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))
st.write("Model accuracy:", round(accuracy * 100, 1), "%")
st.subheader("6. What matters most?")
importance = pd.Series(model.feature_importances_, index=X.columns)
st.bar_chart(importance.sort_values(ascending=False).head(8))

st.subheader("7. Try a prediction")
tenure = st.slider("Months as a customer", 1, 72, 12)
monthly = st.slider("Monthly charges", 18, 120, 70)
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

# Start from a typical customer, then change the values the user chose
row = X.mode().iloc[[0]].copy()
row["tenure"] = tenure
row["MonthlyCharges"] = monthly
row["TotalCharges"] = tenure * monthly
row["Contract_One year"] = int(contract == "One year")
row["Contract_Two year"] = int(contract == "Two year")

if st.button("Predict"):
    chance = model.predict_proba(row)[0][1]
    st.write("Chance this customer leaves:", round(chance * 100, 1), "%")