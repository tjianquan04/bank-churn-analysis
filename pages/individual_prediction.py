# Individual Customer Prediction Page
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys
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

def get_feature_inputs():
    """Get customer feature inputs from user"""
    st.subheader("📝 Customer Information")
    
    # Create two columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Demographics")
        customer_age = st.number_input(
            "Customer Age", 
            min_value=18, 
            max_value=100, 
            value=45,
            help="Age of the customer"
        )
        
        gender = st.selectbox(
            "Gender",
            options=["M", "F"],
            help="Customer gender"
        )
        
        dependent_count = st.number_input(
            "Dependent Count",
            min_value=0,
            max_value=10,
            value=1,
            help="Number of dependents"
        )
        
        education_level = st.selectbox(
            "Education Level",
            options=["Uneducated", "High School", "College", "Graduate", "Post-Graduate", "Doctorate"],
            help="Customer education level"
        )
        
        marital_status = st.selectbox(
            "Marital Status",
            options=["Single", "Married", "Divorced"],
            help="Customer marital status"
        )
        
        income_category = st.selectbox(
            "Income Category",
            options=["Less than $40K", "$40K - $60K", "$60K - $80K", "$80K - $120K", "$120K +"],
            help="Customer income range"
        )
        
        card_category = st.selectbox(
            "Card Category",
            options=["Blue", "Silver", "Gold", "Platinum"],
            help="Credit card category"
        )
    
    with col2:
        st.markdown("#### Account Details")
        months_on_book = st.number_input(
            "Months on Book",
            min_value=1,
            max_value=60,
            value=36,
            help="Number of months as customer"
        )
        
        total_relationship_count = st.number_input(
            "Total Relationship Count",
            min_value=1,
            max_value=10,
            value=3,
            help="Total number of products held"
        )
        
        months_inactive_12_mon = st.number_input(
            "Months Inactive (12 months)",
            min_value=0,
            max_value=12,
            value=2,
            help="Number of inactive months in last 12"
        )
        
        contacts_count_12_mon = st.number_input(
            "Contacts Count (12 months)",
            min_value=0,
            max_value=10,
            value=3,
            help="Number of contacts in last 12 months"
        )
        
        credit_limit = st.number_input(
            "Credit Limit",
            min_value=1000,
            max_value=50000,
            value=10000,
            help="Credit limit amount"
        )
        
        total_revolving_bal = st.number_input(
            "Total Revolving Balance",
            min_value=0,
            max_value=50000,
            value=2000,
            help="Total revolving balance"
        )
        
        avg_open_to_buy = st.number_input(
            "Average Open to Buy",
            min_value=0,
            max_value=50000,
            value=8000,
            help="Average open to buy amount"
        )
        
        total_amt_chng_q4_q1 = st.number_input(
            "Total Amount Change (Q4 vs Q1)",
            min_value=0.0,
            max_value=5.0,
            value=1.0,
            step=0.1,
            help="Change in transaction amount from Q4 to Q1"
        )
        
        total_trans_amt = st.number_input(
            "Total Transaction Amount",
            min_value=0,
            max_value=20000,
            value=5000,
            help="Total transaction amount"
        )
        
        total_trans_ct = st.number_input(
            "Total Transaction Count",
            min_value=0,
            max_value=200,
            value=50,
            help="Total number of transactions"
        )
        
        total_ct_chng_q4_q1 = st.number_input(
            "Total Count Change (Q4 vs Q1)",
            min_value=0.0,
            max_value=5.0,
            value=1.0,
            step=0.1,
            help="Change in transaction count from Q4 to Q1"
        )
        
        avg_utilization_ratio = st.number_input(
            "Average Utilization Ratio",
            min_value=0.0,
            max_value=1.0,
            value=0.2,
            step=0.01,
            help="Average credit utilization ratio"
        )
    
    # Create customer data dictionary
    customer_data = {
        'Customer_Age': customer_age,
        'Gender': gender,
        'Dependent_count': dependent_count,
        'Education_Level': education_level,
        'Marital_Status': marital_status,
        'Income_Category': income_category,
        'Card_Category': card_category,
        'Months_on_book': months_on_book,
        'Total_Relationship_Count': total_relationship_count,
        'Months_Inactive_12_mon': months_inactive_12_mon,
        'Contacts_Count_12_mon': contacts_count_12_mon,
        'Credit_Limit': credit_limit,
        'Total_Revolving_Bal': total_revolving_bal,
        'Avg_Open_To_Buy': avg_open_to_buy,
        'Total_Amt_Chng_Q4_Q1': total_amt_chng_q4_q1,
        'Total_Trans_Amt': total_trans_amt,
        'Total_Trans_Ct': total_trans_ct,
        'Total_Ct_Chng_Q4_Q1': total_ct_chng_q4_q1,
        'Avg_Utilization_Ratio': avg_utilization_ratio
    }
    
    return customer_data

def make_prediction(model, customer_data):
    """Make prediction using the loaded model"""
    try:
        # Convert to DataFrame
        df = pd.DataFrame([customer_data])
        
        # Get prediction probability
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(df)
            if proba.shape[1] == 2:
                churn_probability = proba[0, 1]  # Probability of churn (class 1)
            else:
                churn_probability = proba[0].max()
        else:
            prediction = model.predict(df)
            churn_probability = float(prediction[0])
        
        # Get prediction label
        prediction_label = 1 if churn_probability >= 0.5 else 0
        label_text = "Will Churn" if prediction_label == 1 else "Will Stay"
        
        return {
            'churn_probability': churn_probability,
            'prediction_label': prediction_label,
            'label_text': label_text
        }
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return None

def render_prediction_results(prediction_result, customer_data):
    """Render prediction results with visualizations"""
    if prediction_result is None:
        return
    
    st.markdown("---")
    st.subheader("🔮 Prediction Results")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Churn Probability",
            f"{prediction_result['churn_probability']:.1%}",
            help="Probability that customer will churn"
        )
    
    with col2:
        st.metric(
            "Prediction",
            prediction_result['label_text'],
            help="Model prediction"
        )
    
    with col3:
        risk_level = "High" if prediction_result['churn_probability'] > 0.7 else "Medium" if prediction_result['churn_probability'] > 0.3 else "Low"
        st.metric(
            "Risk Level",
            risk_level,
            help="Customer churn risk level"
        )
    
    with col4:
        confidence = max(prediction_result['churn_probability'], 1 - prediction_result['churn_probability'])
        st.metric(
            "Confidence",
            f"{confidence:.1%}",
            help="Model confidence in prediction"
        )
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        # Probability gauge
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = prediction_result['churn_probability'] * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Churn Risk Score"},
            delta = {'reference': 50},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 70], 'color': "yellow"},
                    {'range': [70, 100], 'color': "red"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 70
                }
            }
        ))
        fig_gauge.update_layout(height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)
    
    with col2:
        # Risk factors analysis
        st.subheader("🎯 Risk Factors")
        
        risk_factors = []
        
        # Analyze key risk factors
        if customer_data['Months_Inactive_12_mon'] > 3:
            risk_factors.append("⚠️ High inactivity ({} months)".format(customer_data['Months_Inactive_12_mon']))
        
        if customer_data['Contacts_Count_12_mon'] > 4:
            risk_factors.append("📞 High service contacts ({} contacts)".format(customer_data['Contacts_Count_12_mon']))
        
        if customer_data['Avg_Utilization_Ratio'] > 0.7:
            risk_factors.append("💳 High credit utilization ({:.1%})".format(customer_data['Avg_Utilization_Ratio']))
        elif customer_data['Avg_Utilization_Ratio'] < 0.1:
            risk_factors.append("💳 Very low credit utilization ({:.1%})".format(customer_data['Avg_Utilization_Ratio']))
        
        if customer_data['Total_Trans_Ct'] < 20:
            risk_factors.append("📉 Low transaction activity ({} transactions)".format(customer_data['Total_Trans_Ct']))
        
        if customer_data['Income_Category'] == 'Less than $40K':
            risk_factors.append("💰 Low income category")
        
        if customer_data['Customer_Age'] > 60:
            risk_factors.append("👴 Senior customer (age {})".format(customer_data['Customer_Age']))
        elif customer_data['Customer_Age'] < 30:
            risk_factors.append("👶 Young customer (age {})".format(customer_data['Customer_Age']))
        
        if risk_factors:
            for factor in risk_factors:
                st.write(factor)
        else:
            st.success("✅ No major risk factors identified")
    
    # Recommendations
    st.subheader("💡 Recommended Actions")
    
    recommendations = []
    
    if prediction_result['churn_probability'] > 0.7:
        recommendations.extend([
            "🚨 **Immediate Action Required**",
            "• Schedule urgent retention call within 24 hours",
            "• Offer personalized retention incentives",
            "• Assign dedicated account manager",
            "• Review and address all risk factors"
        ])
    elif prediction_result['churn_probability'] > 0.3:
        recommendations.extend([
            "⚠️ **Proactive Engagement**",
            "• Schedule follow-up call within 1 week",
            "• Send targeted product recommendations",
            "• Monitor account activity closely",
            "• Address identified risk factors"
        ])
    else:
        recommendations.extend([
            "✅ **Maintain Current Relationship**",
            "• Continue standard engagement",
            "• Regular check-ins every 3 months",
            "• Upsell opportunities when appropriate",
            "• Monitor for any changes in behavior"
        ])
    
    # Add specific recommendations based on risk factors
    if customer_data['Months_Inactive_12_mon'] > 3:
        recommendations.append("• Launch re-engagement campaign with special offers")
    
    if customer_data['Contacts_Count_12_mon'] > 4:
        recommendations.append("• Review and improve service quality")
    
    if customer_data['Avg_Utilization_Ratio'] > 0.7:
        recommendations.append("• Offer credit limit increase or debt consolidation")
    elif customer_data['Avg_Utilization_Ratio'] < 0.1:
        recommendations.append("• Encourage more card usage with rewards")
    
    if customer_data['Total_Trans_Ct'] < 20:
        recommendations.append("• Provide transaction incentives or rewards")
    
    for rec in recommendations:
        st.write(rec)

def render_individual_prediction_page():
    """Main function to render the individual prediction page"""
    st.title("🔮 New Customer Prediction")
    st.caption("Predict churn probability for a new customer")
    
    # Load model
    with st.spinner("Loading prediction model..."):
        model = load_model()
    
    if model is None:
        st.error("Unable to load prediction model. Please check if the model file exists.")
        return
    
    st.success("✅ Model loaded successfully!")
    
    # Get customer inputs
    customer_data = get_feature_inputs()
    
    # Prediction button
    if st.button("🔮 Predict Churn Probability", type="primary", use_container_width=True):
        with st.spinner("Making prediction..."):
            prediction_result = make_prediction(model, customer_data)
            
            if prediction_result:
                render_prediction_results(prediction_result, customer_data)
    
    # Show sample data format
    with st.expander("📋 Sample Data Format", expanded=False):
        st.markdown("""
        **Expected Input Features:**
        - Customer demographics (age, gender, education, etc.)
        - Account details (credit limit, balance, etc.)
        - Transaction history (amount, count, changes)
        - Activity metrics (inactivity, contacts, utilization)
        
        **Output:**
        - Churn probability (0-100%)
        - Risk level assessment
        - Recommended actions
        - Risk factor analysis
        """)
        
        # Show sample customer data
        sample_data = {
            'Feature': ['Customer_Age', 'Gender', 'Education_Level', 'Income_Category', 
                       'Credit_Limit', 'Total_Trans_Ct', 'Avg_Utilization_Ratio'],
            'Sample_Value': [45, 'M', 'College', '$60K - $80K', 10000, 50, 0.2],
            'Description': ['Customer age', 'Gender', 'Education level', 'Income range',
                          'Credit limit amount', 'Transaction count', 'Credit utilization']
        }
        
        sample_df = pd.DataFrame(sample_data)
        st.dataframe(sample_df, use_container_width=True)

# Main execution
if __name__ == "__main__":
    render_individual_prediction_page()