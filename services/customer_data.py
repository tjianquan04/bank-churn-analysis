# Customer Data Service - Streamlit version
import pandas as pd
import numpy as np
import os
from typing import List, Dict, Any, Optional
# from .sagemaker_service import sagemaker_service

class CustomerDataService:
    def __init__(self):
        self.customers_df = None
        self.predictions_df = None
        self._load_data()

    def _load_data(self):
        """Load customer data and predictions"""
        try:
            # Try multiple paths to find the data files
            data_paths = [
                '../data/bank_churn_cleaned.csv',
                '../../data/bank_churn_cleaned.csv', 
                '../UI/public/data/bank_churn_cleaned.csv',
                'data/bank_churn_cleaned.csv',
                '/home/ubuntu/churn-app/data/bank_churn_cleaned.csv'
            ]
            
            prediction_paths = [
                'data/new_customers_predictions.csv',
                'data/predictions_with_explanations.csv',
                '../outputs/explanations/predictions_with_reasons.csv',
                '../../outputs/explanations/predictions_with_reasons.csv',
                '../UI/public/data/predictions_with_reasons.csv',
                'outputs/explanations/predictions_with_reasons.csv',
                '/home/ubuntu/churn-app/outputs/explanations/predictions_with_reasons.csv',
                'data/predictions_with_actions.csv',
                '/home/ubuntu/churn-app/data/predictions_with_actions.csv',
                'src/predictions_with_actions.csv',
                '/home/ubuntu/churn-app/src/predictions_with_actions.csv'
            ]
            
            # Load customer data
            for path in data_paths:
                try:
                    self.customers_df = pd.read_csv(path)
                    break
                except FileNotFoundError:
                    continue
            
            # Load predictions data
            for path in prediction_paths:
                try:
                    self.predictions_df = pd.read_csv(path)
                    break
                except FileNotFoundError:
                    continue
                    
            # If files not found, create sample data
            if self.customers_df is None:
                self.customers_df = self._create_sample_customer_data()
            
            if self.predictions_df is None:
                self.predictions_df = self._create_sample_prediction_data()
                
        except Exception as e:
            print(f"Error loading customer data: {e}")
            self.customers_df = self._create_sample_customer_data()
            self.predictions_df = self._create_sample_prediction_data()

    def _create_sample_customer_data(self) -> pd.DataFrame:
        """Create sample customer data if files are not available"""
        np.random.seed(42)
        n_customers = 100
        
        return pd.DataFrame({
            'CLIENTNUM': range(100000, 100000 + n_customers),
            'Customer_Age': np.random.randint(20, 80, n_customers),
            'Gender': np.random.choice(['M', 'F'], n_customers),
            'Dependent_count': np.random.randint(0, 6, n_customers),
            'Education_Level': np.random.choice(['High School', 'Graduate', 'College', 'Post-Graduate'], n_customers),
            'Marital_Status': np.random.choice(['Single', 'Married', 'Divorced'], n_customers),
            'Income_Category': np.random.choice(['Less than $40K', '$40K - $60K', '$60K - $80K', '$80K - $120K', '$120K +'], n_customers),
            'Card_Category': np.random.choice(['Blue', 'Gold', 'Silver', 'Platinum'], n_customers),
            'Months_on_book': np.random.randint(12, 60, n_customers),
            'Total_Relationship_Count': np.random.randint(1, 7, n_customers),
            'Months_Inactive_12_mon': np.random.randint(0, 6, n_customers),
            'Contacts_Count_12_mon': np.random.randint(0, 7, n_customers),
            'Credit_Limit': np.random.uniform(1000, 35000, n_customers),
            'Total_Revolving_Bal': np.random.uniform(0, 2500, n_customers),
            'Avg_Open_To_Buy': np.random.uniform(500, 20000, n_customers),
            'Total_Trans_Amt': np.random.uniform(500, 20000, n_customers),
            'Total_Trans_Ct': np.random.randint(10, 150, n_customers),
            'Avg_Utilization_Ratio': np.random.uniform(0, 1, n_customers),
            'Attrition_Flag': np.random.choice(['Existing Customer', 'Attrited Customer'], n_customers, p=[0.84, 0.16])
        })

    def _create_sample_prediction_data(self) -> pd.DataFrame:
        """Create sample prediction data if files are not available"""
        np.random.seed(42)
        n_predictions = 50
        
        return pd.DataFrame({
            'Churn_Probability': np.random.uniform(0, 1, n_predictions),
            'Predicted_Label': np.random.choice(['Churn', 'No Churn'], n_predictions, p=[0.3, 0.7]),
            'Recommended_Action': [f'Action {i}' for i in range(n_predictions)],
            'Top_Reasons': [f'Reason {i}' for i in range(n_predictions)],
            'Reason_Comment': [f'Comment {i}' for i in range(n_predictions)]
        })

    def get_customers(self, limit: Optional[int] = None) -> pd.DataFrame:
        """Get customer data with optional limit"""
        if limit:
            return self.customers_df.head(limit)
        return self.customers_df

    def get_predictions(self, limit: Optional[int] = None) -> pd.DataFrame:
        """Get prediction data with optional limit"""
        if limit:
            return self.predictions_df.head(limit)
        return self.predictions_df

    def calculate_churn_risk(self, customer: Dict[str, Any]) -> float:
        """Calculate churn risk score for a customer"""
        risk_score = 0
        
        # Age factor
        age = customer.get('Customer_Age', 0)
        if age > 60:
            risk_score += 10
        elif age < 30:
            risk_score += 15
        
        # Inactivity factor
        inactive_months = customer.get('Months_Inactive_12_mon', 0)
        if inactive_months > 3:
            risk_score += 20
        
        # Contact frequency factor
        contacts = customer.get('Contacts_Count_12_mon', 0)
        if contacts > 4:
            risk_score += 15
        
        # Utilization factor
        utilization = customer.get('Avg_Utilization_Ratio', 0)
        if utilization > 0.7:
            risk_score += 25
        elif utilization < 0.1:
            risk_score += 10
        
        # Transaction factor
        transactions = customer.get('Total_Trans_Ct', 0)
        if transactions < 20:
            risk_score += 20
        
        # Income factor
        income = customer.get('Income_Category', '')
        if income == 'Less than $40K':
            risk_score += 10
        
        return min(risk_score, 100)

    def get_risk_level(self, risk_score: float) -> Dict[str, str]:
        """Get risk level and color based on risk score"""
        if risk_score <= 20:
            return {'level': 'Low', 'color': 'green'}
        elif risk_score <= 50:
            return {'level': 'Medium', 'color': 'orange'}
        else:
            return {'level': 'High', 'color': 'red'}

    def format_currency(self, amount: float) -> str:
        """Format amount as currency"""
        return f"${amount:,.0f}"

    def search_customers(self, search_term: str = '', risk_filter: str = 'all', 
                        status_filter: str = 'all') -> pd.DataFrame:
        """Search and filter customers"""
        df = self.customers_df.copy()
        
        # Add calculated risk scores
        df['churn_risk'] = df.apply(lambda row: self.calculate_churn_risk(row.to_dict()), axis=1)
        df['risk_level'] = df['churn_risk'].apply(lambda x: self.get_risk_level(x)['level'])
        
        # Apply search filter
        if search_term:
            mask = (
                df['CLIENTNUM'].astype(str).str.contains(search_term, case=False, na=False) |
                df['Income_Category'].str.contains(search_term, case=False, na=False) |
                df['Education_Level'].str.contains(search_term, case=False, na=False)
            )
            df = df[mask]
        
        # Apply risk filter
        if risk_filter != 'all':
            if risk_filter == 'low':
                df = df[df['churn_risk'] <= 20]
            elif risk_filter == 'medium':
                df = df[(df['churn_risk'] > 20) & (df['churn_risk'] <= 50)]
            elif risk_filter == 'high':
                df = df[df['churn_risk'] > 50]
        
        # Apply status filter
        if status_filter != 'all':
            if status_filter == 'existing':
                df = df[df['Attrition_Flag'] == 'Existing Customer']
            elif status_filter == 'attrited':
                df = df[df['Attrition_Flag'] == 'Attrited Customer']
        
        return df

    def get_customer_stats(self, filtered_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate statistics for filtered customer data"""
        total = len(filtered_df)
        if total == 0:
            return {
                'total': 0,
                'attrited': 0,
                'high_risk': 0,
                'avg_credit_limit': '$0',
                'churn_rate': '0.0'
            }
        
        attrited = len(filtered_df[filtered_df['Attrition_Flag'] == 'Attrited Customer'])
        high_risk = len(filtered_df[filtered_df['churn_risk'] > 50])
        avg_credit_limit = filtered_df['Credit_Limit'].mean()
        churn_rate = (attrited / total) * 100
        
        return {
            'total': total,
            'attrited': attrited,
            'high_risk': high_risk,
            'avg_credit_limit': self.format_currency(avg_credit_limit),
            'churn_rate': f'{churn_rate:.1f}'
        }

    def predict_with_sagemaker(self, customer_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get churn prediction using SageMaker endpoint
        
        Args:
            customer_data: Dictionary with customer features
            
        Returns:
            Dictionary with prediction results
        """
        # return sagemaker_service.predict_single_customer(customer_data)
        return {"error": "SageMaker service not available"}
    
    def batch_predict_sagemaker(self, customers_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate churn predictions for multiple customers using SageMaker
        
        Args:
            customers_df: DataFrame with customer features
            
        Returns:
            DataFrame with prediction results
        """
        # return sagemaker_service.predict_batch(customers_df)
        return pd.DataFrame()
    
    def refresh_predictions_with_sagemaker(self):
        """
        Refresh prediction data using SageMaker endpoint instead of local model
        """
        if self.customers_df is None:
            print("No customer data available for prediction")
            return
        
        print("Generating predictions using SageMaker endpoint...")
        
        # Use a subset of customers for demo (first 50 to avoid long processing time)
        sample_customers = self.customers_df.head(50).copy()
        
        # Generate predictions using SageMaker
        predictions_df = self.batch_predict_sagemaker(sample_customers)
        
        # Add SHAP-style explanations (reuse existing logic)
        predictions_df = self._add_explanations(predictions_df)
        
        # Save the updated predictions
        predictions_df.to_csv('data/predictions_with_explanations.csv', index=False)
        
        # Update the internal predictions data
        self.predictions_df = predictions_df
        
        print(f"✅ Generated {len(predictions_df)} predictions using SageMaker endpoint")
        
        return predictions_df
    
    def _add_explanations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add SHAP-style explanations based on customer characteristics
        """
        top_reasons_list = []
        reason_comments_list = []

        for idx, row in df.iterrows():
            reasons = []
            
            # Analyze customer characteristics to create relevant explanations
            if row.get('Months_Inactive_12_mon', 0) >= 3:
                reasons.append(f"High inactivity ({row['Months_Inactive_12_mon']} months) increases churn risk")
            
            if row.get('Contacts_Count_12_mon', 0) >= 3:
                reasons.append(f"Frequent customer service contacts ({row['Contacts_Count_12_mon']}) indicate dissatisfaction")
            
            if row.get('Total_Trans_Ct', 100) <= 50:
                reasons.append(f"Low transaction count ({row['Total_Trans_Ct']}) suggests reduced engagement")
            
            if row.get('Avg_Utilization_Ratio', 0.5) <= 0.3:
                reasons.append(f"Low credit utilization ({row['Avg_Utilization_Ratio']:.2f}) indicates potential account closure")
            elif row.get('Avg_Utilization_Ratio', 0.5) >= 0.8:
                reasons.append(f"High credit utilization ({row['Avg_Utilization_Ratio']:.2f}) suggests financial stress")
            
            if row.get('Total_Ct_Chng_Q4_Q1', 1.0) <= 0.6:
                reasons.append(f"Declining transaction frequency (Q4/Q1: {row['Total_Ct_Chng_Q4_Q1']:.2f}) shows reduced usage")
            
            if row.get('Months_on_book', 36) <= 24:
                reasons.append(f"Short tenure ({row['Months_on_book']} months) correlates with higher churn")
            
            # If no specific reasons, add general ones
            if len(reasons) == 0:
                churn_prob = row.get('Churn_Probability', 0)
                if churn_prob > 0.5:
                    reasons.append("Multiple behavioral patterns indicate elevated churn risk")
                    reasons.append("Transaction and engagement metrics suggest declining interest")
                else:
                    reasons.append("Customer profile shows stable engagement patterns")
                    reasons.append("Low churn indicators across multiple factors")
            
            # Take top 3 reasons
            top_reasons = "; ".join(reasons[:3])
            top_reasons_list.append(top_reasons)
            
            # Create detailed comment
            churn_prob = row.get('Churn_Probability', 0)
            if churn_prob > 0.7:
                comment = "High-risk customer showing multiple concerning behavioral patterns requiring immediate retention focus"
            elif churn_prob > 0.3:
                comment = "Moderate-risk customer with some concerning trends that should be monitored closely"
            else:
                comment = "Low-risk customer showing positive engagement patterns with stable relationship indicators"
            
            reason_comments_list.append(comment)

        # Add the explanations to the dataframe
        df['Top_Reasons'] = top_reasons_list
        df['Reason_Comment'] = reason_comments_list
        
        return df
    
    def get_sagemaker_health(self) -> Dict[str, Any]:
        """
        Check SageMaker endpoint health
        
        Returns:
            Health check results
        """
        # return sagemaker_service.health_check()
        return {"status": "error", "message": "SageMaker service not available"}

# Create singleton instance
customer_data = CustomerDataService()

