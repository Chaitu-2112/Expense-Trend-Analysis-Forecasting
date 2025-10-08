import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


st.title("BudgetWise Mini Project: Expense Trend Analysis & Forecasting")
uploaded_file = st.file_uploader("Upload your expense CSV file", type="csv")
if uploaded_file:

    df = pd.read_csv(uploaded_file)
    st.subheader("Expense Data")
    st.dataframe(df)

    monthly_expense = df.groupby("Month")["Amount"].sum().reset_index()

    st.subheader("Total Expense Trend")
    plt.figure(figsize=(8,4))
    plt.plot(monthly_expense["Month"], monthly_expense["Amount"], marker='o')
    plt.xlabel("Month")
    plt.ylabel("Total Expense")
    plt.title("Monthly Expense Trend")
    st.pyplot(plt)

    st.subheader("Category-wise Expenses")
    categories = df["Category"].unique()
    plt.figure(figsize=(8,4))
    for cat in categories:
        cat_data = df[df["Category"] == cat]
        plt.plot(cat_data["Month"], cat_data["Amount"], marker='o', label=cat)
    plt.xlabel("Month")
    plt.ylabel("Amount")
    plt.title("Category-wise Expense Trend")
    plt.legend()
    st.pyplot(plt)

    st.subheader("Highest Spending Category")
    highest_cat = df.groupby("Category")["Amount"].sum().idxmax()
    highest_amt = df.groupby("Category")["Amount"].sum().max()
    st.write(f"**{highest_cat}** with total amount **${highest_amt}**")

    st.subheader("Next Month Expense Prediction (Total)")

    month_mapping = {month:i+1 for i, month in enumerate(df["Month"].unique())}
    monthly_expense["MonthNum"] = monthly_expense["Month"].map(month_mapping)

    X = monthly_expense[["MonthNum"]]
    y = monthly_expense["Amount"]

    model = LinearRegression()
    model.fit(X, y)

    next_month_num = max(monthly_expense["MonthNum"]) + 1
    prediction = model.predict([[next_month_num]])[0]

    st.write(f"Predicted total expense for next month: **${prediction:.2f}**")
