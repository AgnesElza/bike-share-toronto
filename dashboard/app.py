import streamlit as st
import pandas as pd
import sys
import os
import matplotlib.pyplot as plt

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import load_bikeshare_data

st.set_page_config(page_title="Toronto Bike Share Analytics", layout="wide")

st.title("Toronto Bike Share – Product Analytics")

# Sidebar
st.sidebar.header("Settings")
# Date range selector placeholder - we need data first to know the range
# But for skeleton we can just put some dummy inputs or load data first

@st.cache_data
def get_data():
    return load_bikeshare_data()

with st.spinner("Loading data..."):
    df = get_data()

if not df.empty:
    # Ensure date column is datetime
    # Assuming 'Start Time' is the column, based on data_loader logic
    if 'Start Time' in df.columns:
        df['Start Time'] = pd.to_datetime(df['Start Time'])
        min_date = df['Start Time'].min().date()
        max_date = df['Start Time'].max().date()
        
        start_date = st.sidebar.date_input("Start Date", min_date)
        end_date = st.sidebar.date_input("End Date", max_date)
        
        if start_date <= end_date:
            mask = (df['Start Time'].dt.date >= start_date) & (df['Start Time'].dt.date <= end_date)
            filtered_df = df.loc[mask]
            
            st.metric("Total Trips", len(filtered_df))
            
            # Simple line chart
            st.subheader("Trips per Day")
            daily_counts = filtered_df.groupby(filtered_df['Start Time'].dt.date).size()
            st.line_chart(daily_counts)
        else:
            st.error("Error: End date must fall after start date.")
    else:
        st.warning("Could not find 'Start Time' column in data.")
        st.write(df.head())
else:
    st.warning("No data found in data/ directory.")
