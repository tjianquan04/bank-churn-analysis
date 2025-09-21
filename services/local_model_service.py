"""
Local Model Inference Service for Churn Prediction
"""

import joblib
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import logging
import os

logger = logging.getLogger(__name__)

class LocalChurnModelService:
    def __init__(self, model_path: str = "/home/ubuntu/churn-app/models/best_model.pkl"):
        """
        Initialize local model service for churn prediction
        """
        self.model_path = model_path
        self.model = None
        self.load_model()
    
    def load_model(self):
        """
        Load the trained model from disk
        """
        try:
            if os.path.exists(self.model_path):
                self.model = joblib.load(self.model_path)
                logger.info(f"Model loaded successfully from: {self.model_path}")
                logger.info(f"Model type: {type(self.model)}")
            else:
                logger.error(f"Model file not found at: {self.model_path}")
                raise FileNotFoundError(f"Model file not found at: {self.model_path}")
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            self.model = None
            raise
    
    def predict_single_customer(self, customer_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict churn for a single customer using local model
        """
        if self.model is None:
            raise Exception("Model not loaded - cannot make predictions")
        
        try:
            # Convert customer data to DataFrame for the model
            df = pd.DataFrame([customer_data])
            
            # Ensure we have all required features in the correct order
            expected_features = [
                'Customer_Age', 'Gender', 'Dependent_count', 'Education_Level',
                'Marital_Status', 'Income_Category', 'Card_Category', 'Months_on_book',
                'Total_Relationship_Count', 'Months_Inactive_12_mon', 'Contacts_Count_12_mon',
                'Credit_Limit', 'Total_Revolving_Bal', 'Avg_Open_To_Buy', 'Total_Amt_Chng_Q4_Q1',
                'Total_Trans_Amt', 'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1', 'Avg_Utilization_Ratio'
            ]
            
            # Check for missing features and add defaults if needed
            for feature in expected_features:
                if feature not in df.columns:
                    if feature in ['Gender', 'Education_Level', 'Marital_Status', 'Income_Category', 'Card_Category']:
                        df[feature] = 'Unknown'  # Default for categorical
                    else:
                        df[feature] = 0.0  # Default for numerical
            
            # Reorder columns to match expected order
            df = df[expected_features]
            
            # Get predictions from the pipeline (which handles preprocessing automatically)
            if hasattr(self.model, 'predict_proba'):
                # Get probability predictions
                proba = self.model.predict_proba(df)
                if proba.shape[1] == 2:
                    # Binary classification - return probability of churn (class 1)
                    churn_probability = float(proba[0, 1])
                else:
                    # Multi-class - shouldn't happen for churn but handle gracefully
                    churn_probability = float(proba[0].max())
            else:
                # Fallback to predict if predict_proba not available
                prediction = self.model.predict(df)
                churn_probability = float(prediction[0])
            
            # Generate predicted label based on probability
            predicted_label = 1 if churn_probability > 0.5 else 0
            
            # Generate recommendation based on probability
            recommended_action = self._generate_recommendation(churn_probability)
            
            return {
                "churn_probability": churn_probability,
                "predicted_label": predicted_label,
                "recommended_action": recommended_action,
                "model_source": "local_model"
            }
            
        except Exception as e:
            logger.error(f"Local model prediction failed: {str(e)}")
            raise Exception(f"Local model prediction error: {str(e)}")
    
    def predict_batch(self, customers_df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict churn for multiple customers
        """
        if self.model is None:
            raise Exception("Model not loaded - cannot make predictions")
        
        try:
            results_df = customers_df.copy()
            
            # Ensure we have all required features
            expected_features = [
                'Customer_Age', 'Gender', 'Dependent_count', 'Education_Level',
                'Marital_Status', 'Income_Category', 'Card_Category', 'Months_on_book',
                'Total_Relationship_Count', 'Months_Inactive_12_mon', 'Contacts_Count_12_mon',
                'Credit_Limit', 'Total_Revolving_Bal', 'Avg_Open_To_Buy', 'Total_Amt_Chng_Q4_Q1',
                'Total_Trans_Amt', 'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1', 'Avg_Utilization_Ratio'
            ]
            
            # Check for missing features and add defaults if needed
            for feature in expected_features:
                if feature not in results_df.columns:
                    if feature in ['Gender', 'Education_Level', 'Marital_Status', 'Income_Category', 'Card_Category']:
                        results_df[feature] = 'Unknown'  # Default for categorical
                    else:
                        results_df[feature] = 0.0  # Default for numerical
            
            # Prepare data for prediction
            prediction_df = results_df[expected_features].copy()
            
            # Get batch predictions
            if hasattr(self.model, 'predict_proba'):
                # Get probability predictions
                proba = self.model.predict_proba(prediction_df)
                if proba.shape[1] == 2:
                    # Binary classification - return probability of churn (class 1)
                    churn_probabilities = proba[:, 1]
                else:
                    # Multi-class - shouldn't happen for churn but handle gracefully
                    churn_probabilities = proba.max(axis=1)
            else:
                # Fallback to predict if predict_proba not available
                predictions = self.model.predict(prediction_df)
                churn_probabilities = predictions
            
            # Add predictions to results
            results_df['Churn_Probability'] = churn_probabilities
            results_df['Predicted_Label'] = (churn_probabilities > 0.5).astype(int)
            results_df['Recommended_Action'] = [self._generate_recommendation(prob) for prob in churn_probabilities]
            results_df['Model_Source'] = 'local_model'
            
            return results_df
            
        except Exception as e:
            logger.error(f"Batch prediction failed: {str(e)}")
            raise Exception(f"Batch prediction error: {str(e)}")
    
    def _generate_recommendation(self, churn_probability: float) -> str:
        """
        Generate recommendation based on churn probability
        """
        if churn_probability >= 0.8:
            return "Immediate retention call with premium offers"
        elif churn_probability >= 0.6:
            return "Offer retention benefits and personalized incentives"
        elif churn_probability >= 0.4:
            return "Monitor closely and engage with targeted campaigns"
        elif churn_probability >= 0.2:
            return "Standard engagement with satisfaction surveys"
        else:
            return "No action needed - continue regular service"
    
    def health_check(self) -> Dict[str, Any]:
        """
        Check if local model is loaded and working
        """
        if self.model is None:
            return {
                "status": "error",
                "message": "Local model not loaded",
                "model_path": self.model_path
            }
        
        try:
            # Test with sample data
            test_data = {
                "Customer_Age": 45,
                "Gender": "M",
                "Dependent_count": 2,
                "Education_Level": "Graduate",
                "Marital_Status": "Married",
                "Income_Category": "Less than $40K",
                "Card_Category": "Blue",
                "Months_on_book": 39,
                "Total_Relationship_Count": 5,
                "Months_Inactive_12_mon": 1,
                "Contacts_Count_12_mon": 3,
                "Credit_Limit": 34516.0,
                "Total_Revolving_Bal": 1937.0,
                "Avg_Open_To_Buy": 32579.0,
                "Total_Amt_Chng_Q4_Q1": 0.977,
                "Total_Trans_Amt": 1144,
                "Total_Trans_Ct": 42,
                "Total_Ct_Chng_Q4_Q1": 0.714,
                "Avg_Utilization_Ratio": 0.061
            }
            
            result = self.predict_single_customer(test_data)
            
            return {
                "status": "healthy",
                "message": "Local model loaded and working",
                "model_path": self.model_path,
                "model_type": str(type(self.model)),
                "model_source": result.get("model_source", "unknown"),
                "test_prediction": result.get("churn_probability", 0.0)
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Local model test failed: {str(e)}",
                "model_path": self.model_path
            }

# Global instance for the application
local_model_service = LocalChurnModelService()
