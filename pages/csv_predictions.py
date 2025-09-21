# CSV Batch Predictions Page
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys
import io
from typing import Dict, Any, Optional
import plotly.express as px
import plotly.graph_objects as go

# Add the current directory to the Python path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

def load_model():
    """Load the trained model"""
    try:
        model_path = os.path.join(parent_dir, 'models', 'best_model.pkl')
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            return model
        else:
            st.error(f"Model file not found at {model_path}")
            return None
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def validate_csv_format(df):
    """Validate that the CSV has the required columns"""
    expected_features = [
        'Customer_Age', 'Gender', 'Dependent_count', 'Education_Level',
        'Marital_Status', 'Income_Category', 'Card_Category', 'Months_on_book',
        'Total_Relationship_Count', 'Months_Inactive_12_mon', 'Contacts_Count_12_mon',
        'Credit_Limit', 'Total_Revolving_Bal', 'Avg_Open_To_Buy', 'Total_Amt_Chng_Q4_Q1',
        'Total_Trans_Amt', 'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1', 'Avg_Utilization_Ratio'
    ]
    
    missing_features = [f for f in expected_features if f not in df.columns]
    
    if missing_features:
        st.error(f"Missing required columns: {missing_features}")
        return False
    
    return True

def make_batch_predictions(model, df):
    """Make predictions for a batch of customers"""
    try:
        # Get prediction probabilities
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(df)
            if proba.shape[1] == 2:
                churn_probabilities = proba[:, 1]  # Probability of churn (class 1)
            else:
                churn_probabilities = proba.max(axis=1)
        else:
            predictions = model.predict(df)
            churn_probabilities = predictions.astype(float)
        
        # Get prediction labels
        prediction_labels = (churn_probabilities >= 0.5).astype(int)
        label_texts = ["Will Churn" if label == 1 else "Will Stay" for label in prediction_labels]
        
        # Create results dataframe
        results_df = df.copy()
        results_df['Churn_Probability'] = churn_probabilities
        results_df['Prediction_Label'] = prediction_labels
        results_df['Prediction_Text'] = label_texts
        results_df['Risk_Level'] = pd.cut(
            churn_probabilities,
            bins=[0, 0.3, 0.7, 1.0],
            labels=['Low Risk', 'Medium Risk', 'High Risk'],
            include_lowest=True
        )
        
        return results_df
        
    except Exception as e:
        st.error(f"Error making predictions: {str(e)}")
        return None

def generate_recommendations(row):
    """Generate recommendations based on prediction results"""
    prob = row['Churn_Probability']
    risk_level = row['Risk_Level']
    
    recommendations = []
    
    if prob > 0.7:
        recommendations.append("🚨 Immediate retention call")
        recommendations.append("💎 Offer personalized incentives")
        recommendations.append("👤 Assign dedicated account manager")
    elif prob > 0.3:
        recommendations.append("⚠️ Schedule follow-up call")
        recommendations.append("📧 Send targeted offers")
        recommendations.append("👀 Monitor account closely")
    else:
        recommendations.append("✅ Continue standard engagement")
        recommendations.append("📞 Regular check-ins")
        recommendations.append("💡 Look for upsell opportunities")
    
    # Add specific recommendations based on features
    if row['Months_Inactive_12_mon'] > 3:
        recommendations.append("🔄 Re-engagement campaign")
    
    if row['Contacts_Count_12_mon'] > 4:
        recommendations.append("🛠️ Review service quality")
    
    if row['Avg_Utilization_Ratio'] > 0.7:
        recommendations.append("💳 Consider credit limit increase")
    elif row['Avg_Utilization_Ratio'] < 0.1:
        recommendations.append("🎁 Encourage card usage with rewards")
    
    if row['Total_Trans_Ct'] < 20:
        recommendations.append("💰 Provide transaction incentives")
    
    return "; ".join(recommendations)

def render_csv_predictions_page():
    """Main function to render the CSV predictions page"""
    st.title("📊 CSV Batch Predictions")
    st.caption("Upload a CSV file to predict churn for multiple customers")
    
    # Load model
    with st.spinner("Loading prediction model..."):
        model = load_model()
    
    if model is None:
        st.error("Unable to load prediction model. Please check if the model file exists.")
        return
    
    st.success("✅ Model loaded successfully!")
    
    # File upload section
    st.subheader("📁 Upload Customer Data")
    
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type="csv",
        help="Upload a CSV file with customer data. See the sample format below."
    )
    
    if uploaded_file is not None:
        try:
            # Read the CSV file
            df = pd.read_csv(uploaded_file)
            
            st.success(f"✅ File uploaded successfully! Found {len(df)} customers.")
            
            # Display basic info about the uploaded data
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Customers", len(df))
            with col2:
                st.metric("Columns", len(df.columns))
            with col3:
                st.metric("File Size", f"{uploaded_file.size / 1024:.1f} KB")
            
            # Show first few rows
            st.subheader("📋 Data Preview")
            st.dataframe(df.head(), use_container_width=True)
            
            # Validate format
            if validate_csv_format(df):
                st.success("✅ CSV format is valid!")
                
                # Make predictions
                if st.button("🔮 Generate Predictions", type="primary", use_container_width=True):
                    with st.spinner("Generating predictions..."):
                        results_df = make_batch_predictions(model, df)
                        
                        if results_df is not None:
                            # Add recommendations
                            results_df['Recommendations'] = results_df.apply(generate_recommendations, axis=1)
                            
                            # Store results in session state
                            st.session_state['prediction_results'] = results_df
                            
                            st.success("✅ Predictions generated successfully!")
                            
                            # Display results
                            render_prediction_results(results_df)
            
        except Exception as e:
            st.error(f"Error reading CSV file: {str(e)}")
    
    # Show sample format
    with st.expander("📋 Sample CSV Format", expanded=True):
        st.markdown("""
        **Required Columns:**
        Your CSV file must contain the following columns with exact names:
        """)
        
        sample_columns = [
            'Customer_Age', 'Gender', 'Dependent_count', 'Education_Level',
            'Marital_Status', 'Income_Category', 'Card_Category', 'Months_on_book',
            'Total_Relationship_Count', 'Months_Inactive_12_mon', 'Contacts_Count_12_mon',
            'Credit_Limit', 'Total_Revolving_Bal', 'Avg_Open_To_Buy', 'Total_Amt_Chng_Q4_Q1',
            'Total_Trans_Amt', 'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1', 'Avg_Utilization_Ratio'
        ]
        
        # Create sample data
        sample_data = {
            'Customer_Age': [45, 32, 58],
            'Gender': ['M', 'F', 'M'],
            'Dependent_count': [1, 2, 0],
            'Education_Level': ['College', 'Graduate', 'High School'],
            'Marital_Status': ['Married', 'Single', 'Divorced'],
            'Income_Category': ['$60K - $80K', '$40K - $60K', '$80K - $120K'],
            'Card_Category': ['Gold', 'Blue', 'Platinum'],
            'Months_on_book': [36, 24, 48],
            'Total_Relationship_Count': [3, 2, 4],
            'Months_Inactive_12_mon': [2, 1, 3],
            'Contacts_Count_12_mon': [3, 2, 4],
            'Credit_Limit': [10000, 8000, 15000],
            'Total_Revolving_Bal': [2000, 1500, 3000],
            'Avg_Open_To_Buy': [8000, 6500, 12000],
            'Total_Amt_Chng_Q4_Q1': [1.2, 0.8, 1.5],
            'Total_Trans_Amt': [5000, 3000, 8000],
            'Total_Trans_Ct': [50, 30, 80],
            'Total_Ct_Chng_Q4_Q1': [1.1, 0.9, 1.3],
            'Avg_Utilization_Ratio': [0.2, 0.19, 0.2]
        }
        
        sample_df = pd.DataFrame(sample_data)
        st.dataframe(sample_df, use_container_width=True)
        
        # Download sample CSV
        csv = sample_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Sample CSV",
            data=csv,
            file_name="sample_customer_data.csv",
            mime="text/csv"
        )

def render_prediction_results(results_df):
    """Render prediction results with analytics"""
    st.markdown("---")
    st.subheader("🔮 Prediction Results")
    
    # Summary statistics
    total_customers = len(results_df)
    churn_predictions = len(results_df[results_df['Prediction_Label'] == 1])
    avg_probability = results_df['Churn_Probability'].mean()
    high_risk_count = len(results_df[results_df['Risk_Level'] == 'High Risk'])
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Customers", f"{total_customers:,}")
    
    with col2:
        st.metric(
            "Churn Predicted", 
            f"{churn_predictions:,}",
            delta=f"{(churn_predictions/total_customers*100):.1f}%"
        )
    
    with col3:
        st.metric("Avg Probability", f"{avg_probability:.1%}")
    
    with col4:
        st.metric("High Risk", f"{high_risk_count:,}")
    
    # Risk level distribution
    st.subheader("📊 Risk Level Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        risk_counts = results_df['Risk_Level'].value_counts()
        fig_pie = px.pie(
            values=risk_counts.values,
            names=risk_counts.index,
            title="Risk Level Distribution",
            color_discrete_map={
                'Low Risk': '#22c55e',
                'Medium Risk': '#f59e0b',
                'High Risk': '#ef4444'
            }
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        # Probability distribution
        fig_hist = px.histogram(
            results_df,
            x='Churn_Probability',
            title="Churn Probability Distribution",
            nbins=20,
            color_discrete_sequence=['#3b82f6']
        )
        fig_hist.update_layout(
            xaxis_title="Churn Probability",
            yaxis_title="Number of Customers"
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    
    # Results table
    st.subheader("📋 Detailed Results")
    
    # Filter options
    col1, col2 = st.columns(2)
    with col1:
        risk_filter = st.selectbox(
            "Filter by Risk Level",
            options=['All', 'Low Risk', 'Medium Risk', 'High Risk']
        )
    with col2:
        prediction_filter = st.selectbox(
            "Filter by Prediction",
            options=['All', 'Will Churn', 'Will Stay']
        )
    
    # Apply filters
    filtered_df = results_df.copy()
    if risk_filter != 'All':
        filtered_df = filtered_df[filtered_df['Risk_Level'] == risk_filter]
    if prediction_filter != 'All':
        filtered_df = filtered_df[filtered_df['Prediction_Text'] == prediction_filter]
    
    # Display filtered results
    display_columns = [
        'Customer_Age', 'Gender', 'Income_Category', 'Card_Category',
        'Churn_Probability', 'Prediction_Text', 'Risk_Level', 'Recommendations'
    ]
    
    # Format probability for display
    display_df = filtered_df[display_columns].copy()
    display_df['Churn_Probability'] = (display_df['Churn_Probability'] * 100).round(1)
    display_df = display_df.rename(columns={'Churn_Probability': 'Probability (%)'})
    
    st.dataframe(display_df, use_container_width=True)
    
    # Download results
    csv = results_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Full Results",
        data=csv,
        file_name="churn_predictions_results.csv",
        mime="text/csv"
    )

# Main execution
if __name__ == "__main__":
    render_csv_predictions_page()