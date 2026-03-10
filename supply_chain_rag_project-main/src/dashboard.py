import streamlit as st
import pandas as pd
import plotly.express as px
from rag import EnhancedRAG  # Import your RAG class from rag.py

@st.cache_resource
def get_rag():
    return EnhancedRAG()

rag = get_rag()

# Sample data from pipeline (replace with actual loading if you save pipeline results to CSV)
# For demo, using placeholder data based on your output
risk_by_region = pd.DataFrame({
    'Order Region': ['Central Africa', 'South of USA', 'East Africa', 'South Asia'],
    'Avg Risk': [0.56, 0.56, 0.55, 0.55],
    'Total Sales': [327263, 785784, 376235, 1553681],
    'Order Count': [1677, 4045, 1852, 7731]
})

category_performance = pd.DataFrame({
    'Category Name': ['Fishing', 'Cleats', 'Camping & Hiking', 'Cardio Equipment'],
    'Total Sales': [6929654, 4431943, 4118426, 3694843],
    'Avg Margin': [0.11, 0.11, 0.10, 0.11],
    'Unique Customers': [8759, 10049, 7788, 7486]
})

high_risk_suppliers = pd.DataFrame({
    'Customer Id': [2723, 5654, 12431, 3708],
    'High Risk Orders': [30, 39, 30, 34],
    'Revenue At Risk': [7719, 7395, 6845, 6684]
})

# Streamlit Dashboard
st.title("Supply Chain Risk Management Dashboard")

# Section 1: RAG Query
st.header("Query Risk Insights")
query = st.text_input("Enter a query (e.g., high risk suppliers in Asia):")
if query:
    results = rag.query(query, top_k=5)  # Use your RAG query method
    st.write('DEBUG RAW Results:', results)
    for res in results:
        st.write(f"**Distance: {res['distance']:.3f}** - {res['metadata']}")

# Section 2: Analytics Tables
st.header("Key Analytics")
st.subheader("Risk by Region")
st.dataframe(risk_by_region)

st.subheader("Category Performance")
st.dataframe(category_performance)

st.subheader("High Risk Suppliers")
st.dataframe(high_risk_suppliers)

# Section 3: Charts
st.header("Visualizations")
fig_risk = px.bar(risk_by_region, x='Order Region', y='Avg Risk', title="Average Risk by Region")
st.plotly_chart(fig_risk)

fig_sales = px.pie(category_performance, values='Total Sales', names='Category Name', title="Sales by Category")
st.plotly_chart(fig_sales)

# Footer
st.write("Data processed via PySpark and queried via RAG. Refresh for updates.")

