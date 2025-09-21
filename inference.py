"""
SageMaker Inference Script for Bank Churn Model
Handles CSV input and provides churn probability predictions
"""

import io
import json
import joblib
import numpy as np
import pandas as pd
import logging

# Set up logging
logger = logging.getLogger(__name__)

def model_fn(model_dir):
    """Load model from SageMaker model directory"""
    try:
        model = joblib.load(f"{model_dir}/best_model.pkl")
        logger.info(f"Model loaded successfully: {type(model)}")
        return model
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise

def input_fn(request_body, request_content_type):
    """Parse input data"""
    try:
        if request_content_type == "text/csv":
            # Expected feature names
            expected_features = [
                'Customer_Age', 'Gender', 'Dependent_count', 'Education_Level',
                'Marital_Status', 'Income_Category', 'Card_Category', 'Months_on_book',
                'Total_Relationship_Count', 'Months_Inactive_12_mon', 'Contacts_Count_12_mon',
                'Credit_Limit', 'Total_Revolving_Bal', 'Avg_Open_To_Buy', 'Total_Amt_Chng_Q4_Q1',
                'Total_Trans_Amt', 'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1', 'Avg_Utilization_Ratio'
            ]
            
            # First, try to read with headers
            df = pd.read_csv(io.StringIO(request_body))
            
            # Check if first row seems to be data (numeric first column) rather than headers
            first_col_name = str(df.columns[0])
            
            # If first column looks like data (numeric) or doesn't match expected features, treat as no headers
            if (first_col_name.replace('.', '').isdigit() or 
                first_col_name not in expected_features or
                all(col not in expected_features for col in df.columns[:3])):
                
                # Re-read CSV without headers
                df = pd.read_csv(io.StringIO(request_body), header=None)
                
                # Assign expected feature names
                if len(df.columns) == len(expected_features):
                    df.columns = expected_features
                    logger.info(f"CSV parsed without headers, assigned feature names")
                else:
                    logger.warning(f"Column count mismatch. Expected {len(expected_features)}, got {len(df.columns)}")
                    # Pad with default values if fewer columns
                    if len(df.columns) < len(expected_features):
                        for i in range(len(df.columns), len(expected_features)):
                            df[expected_features[i]] = 0 if i > 1 else 'Unknown'  # Default values
                    df.columns = expected_features[:len(df.columns)]
            else:
                logger.info(f"CSV parsed with headers")
            
            logger.info(f"Parsed CSV with shape: {df.shape}")
            logger.info(f"Columns: {list(df.columns)}")
            return df
            
        elif request_content_type == "application/json":
            data = json.loads(request_body)
            
            # Handle different JSON formats
            if isinstance(data, dict) and "instances" in data:
                # Format: {"instances": [{"feature1": value1, ...}, ...]}
                df = pd.DataFrame(data["instances"])
            elif isinstance(data, dict) and "features" in data:
                # Format: {"features": {"feature1": value1, ...}}
                df = pd.DataFrame([data["features"]])
            elif isinstance(data, list):
                # Format: [{"feature1": value1, ...}, ...]
                df = pd.DataFrame(data)
            elif isinstance(data, dict):
                # Single instance format: {"feature1": value1, ...}
                df = pd.DataFrame([data])
            else:
                raise ValueError(f"Unsupported JSON format: {type(data)}")
                
            logger.info(f"Parsed JSON with shape: {df.shape}")
            return df
            
        else:
            raise ValueError(f"Unsupported content type: {request_content_type}")
            
    except Exception as e:
        logger.error(f"Error parsing input: {str(e)}")
        raise

def predict_fn(input_data, model):
    """Run prediction"""
    try:
        # Ensure we have the expected features
        expected_features = [
            'Customer_Age', 'Gender', 'Dependent_count', 'Education_Level',
            'Marital_Status', 'Income_Category', 'Card_Category', 'Months_on_book',
            'Total_Relationship_Count', 'Months_Inactive_12_mon', 'Contacts_Count_12_mon',
            'Credit_Limit', 'Total_Revolving_Bal', 'Avg_Open_To_Buy', 'Total_Amt_Chng_Q4_Q1',
            'Total_Trans_Amt', 'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1', 'Avg_Utilization_Ratio'
        ]
        
        # Check if we have all required features
        missing_features = [f for f in expected_features if f not in input_data.columns]
        if missing_features:
            logger.warning(f"Missing features: {missing_features}")
            # Add missing features with default values
            for feature in missing_features:
                if feature in ['Gender', 'Education_Level', 'Marital_Status', 'Income_Category', 'Card_Category']:
                    input_data[feature] = 'Unknown'  # Default for categorical
                else:
                    input_data[feature] = 0.0  # Default for numerical
        
        # Reorder columns to match expected order
        input_data = input_data[expected_features]
        
        logger.info(f"Predicting for {len(input_data)} samples")
        
        # Get predictions - the pipeline handles preprocessing automatically
        # Since this is an imblearn pipeline, we need to use predict_proba
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(input_data)
            if proba.shape[1] == 2:
                # Binary classification - return probability of churn (class 1)
                churn_probabilities = proba[:, 1].tolist()
            else:
                # Multi-class - shouldn't happen for churn but handle gracefully
                churn_probabilities = proba.max(axis=1).tolist()
        else:
            # Fallback to predict if predict_proba not available
            predictions = model.predict(input_data)
            churn_probabilities = predictions.tolist()
        
        logger.info(f"Generated {len(churn_probabilities)} predictions")
        return churn_probabilities
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise

def output_fn(prediction, response_content_type):
    """Format output"""
    try:
        if response_content_type == "application/json":
            # Return structured JSON with predictions and metadata
            result = {
                "predictions": prediction,
                "model_type": "bank_churn_classifier",
                "prediction_count": len(prediction)
            }
            return json.dumps(result)
            
        elif response_content_type == "text/csv":
            # Return CSV format
            if isinstance(prediction, list):
                return ",".join(str(p) for p in prediction)
            else:
                return str(prediction)
                
        else:
            raise ValueError(f"Unsupported response content type: {response_content_type}")
            
    except Exception as e:
        logger.error(f"Output formatting error: {str(e)}")
        raise
