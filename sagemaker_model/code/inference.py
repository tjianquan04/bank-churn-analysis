"""
SageMaker Inference Script for Bank Churn Model
Handles multiple input formats robustly for endpoint deployment
"""

import io
import json
import joblib
import numpy as np
import pandas as pd
import logging
import warnings

# Suppress sklearn version warnings for deployment
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
import traceback

# Set up logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Define expected features in exact order
EXPECTED_FEATURES = [
    'Customer_Age', 'Gender', 'Dependent_count', 'Education_Level',
    'Marital_Status', 'Income_Category', 'Card_Category', 'Months_on_book',
    'Total_Relationship_Count', 'Months_Inactive_12_mon', 'Contacts_Count_12_mon',
    'Credit_Limit', 'Total_Revolving_Bal', 'Avg_Open_To_Buy', 'Total_Amt_Chng_Q4_Q1',
    'Total_Trans_Amt', 'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1', 'Avg_Utilization_Ratio'
]

# Default values for missing features
FEATURE_DEFAULTS = {
    'Customer_Age': 35.0,
    'Gender': 'M',
    'Dependent_count': 2.0,
    'Education_Level': 'Graduate',
    'Marital_Status': 'Married',
    'Income_Category': '$40K - $60K',
    'Card_Category': 'Blue',
    'Months_on_book': 36.0,
    'Total_Relationship_Count': 3.0,
    'Months_Inactive_12_mon': 2.0,
    'Contacts_Count_12_mon': 2.0,
    'Credit_Limit': 4500.0,
    'Total_Revolving_Bal': 1000.0,
    'Avg_Open_To_Buy': 3500.0,
    'Total_Amt_Chng_Q4_Q1': 0.8,
    'Total_Trans_Amt': 2500.0,
    'Total_Trans_Ct': 45.0,
    'Total_Ct_Chng_Q4_Q1': 0.8,
    'Avg_Utilization_Ratio': 0.25
}

def model_fn(model_dir):
    """Load model from SageMaker model directory"""
    try:
        model = joblib.load(f"{model_dir}/best_model.pkl")
        logger.info(f"Model loaded successfully: {type(model)}")
        logger.info(f"Model has {model.n_features_in_} features")
        return model
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        logger.error(traceback.format_exc())
        raise

def input_fn(request_body, request_content_type):
    """Parse input data with robust error handling"""
    try:
        logger.info(f"Processing request with content type: {request_content_type}")
        logger.info(f"Request body preview: {str(request_body)[:200]}...")
        
        df = None
        
        # Handle different content types
        if request_content_type in ["text/csv", "application/x-csv"]:
            df = _parse_csv_input(request_body)
        elif request_content_type in ["application/json", "text/json"]:
            df = _parse_json_input(request_body)
        else:
            # Try to auto-detect format
            try:
                # Try JSON first
                json.loads(request_body)
                df = _parse_json_input(request_body)
                logger.info("Auto-detected JSON format")
            except:
                # Try CSV
                df = _parse_csv_input(request_body)
                logger.info("Auto-detected CSV format")
        
        if df is None or df.empty:
            raise ValueError("No valid data found in request")
        
        # Ensure proper data types and structure
        df = _prepare_dataframe(df)
        
        logger.info(f"Successfully parsed input with shape: {df.shape}")
        logger.info(f"Columns: {list(df.columns)}")
        return df
        
    except Exception as e:
        logger.error(f"Error in input_fn: {str(e)}")
        logger.error(traceback.format_exc())
        raise ValueError(f"Input parsing failed: {str(e)}")

def _parse_csv_input(request_body):
    """Parse CSV input with various formats"""
    try:
        # Handle both string and bytes
        if isinstance(request_body, bytes):
            request_body = request_body.decode('utf-8')
        
        # Try parsing with headers first
        df = pd.read_csv(io.StringIO(request_body))
        
        # Check if columns are numeric (indicating no headers)
        if df.columns[0].replace('.', '').replace('-', '').isdigit() or len(df.columns) == len(EXPECTED_FEATURES):
            # No headers or wrong headers - use positional mapping
            if len(df.columns) == len(EXPECTED_FEATURES):
                df.columns = EXPECTED_FEATURES
                logger.info("Applied expected feature names to CSV")
            else:
                logger.warning(f"CSV column count mismatch: got {len(df.columns)}, expected {len(EXPECTED_FEATURES)}")
                
        return df
        
    except Exception as e:
        logger.error(f"CSV parsing error: {str(e)}")
        raise

def _parse_json_input(request_body):
    """Parse JSON input with various formats"""
    try:
        # Handle both string and bytes
        if isinstance(request_body, bytes):
            request_body = request_body.decode('utf-8')
            
        data = json.loads(request_body)
        
        # Handle different JSON structures
        if isinstance(data, dict):
            if "instances" in data:
                # SageMaker format: {"instances": [...]}
                df = pd.DataFrame(data["instances"])
            elif "features" in data:
                # Custom format: {"features": {...}}
                df = pd.DataFrame([data["features"]])
            elif "data" in data:
                # Alternative format: {"data": [...]}
                if isinstance(data["data"], list):
                    df = pd.DataFrame(data["data"])
                else:
                    df = pd.DataFrame([data["data"]])
            else:
                # Direct feature dict: {"feature1": value1, ...}
                df = pd.DataFrame([data])
                
        elif isinstance(data, list):
            if len(data) > 0:
                if isinstance(data[0], dict):
                    # List of feature dicts: [{...}, {...}]
                    df = pd.DataFrame(data)
                elif isinstance(data[0], list):
                    # List of lists: [[val1, val2, ...], ...]
                    df = pd.DataFrame(data, columns=EXPECTED_FEATURES[:len(data[0])])
                else:
                    # Single row as list: [val1, val2, ...]
                    df = pd.DataFrame([data], columns=EXPECTED_FEATURES[:len(data)])
            else:
                raise ValueError("Empty data list")
        else:
            raise ValueError(f"Unsupported JSON structure: {type(data)}")
            
        return df
        
    except json.JSONDecodeError as e:
        logger.error(f"JSON parsing error: {str(e)}")
        raise ValueError(f"Invalid JSON: {str(e)}")
    except Exception as e:
        logger.error(f"JSON processing error: {str(e)}")
        raise

def _prepare_dataframe(df):
    """Prepare dataframe with proper features and types"""
    try:
        # Add missing features with defaults
        for feature in EXPECTED_FEATURES:
            if feature not in df.columns:
                df[feature] = FEATURE_DEFAULTS[feature]
                logger.info(f"Added missing feature '{feature}' with default value")
        
        # Ensure correct column order
        df = df[EXPECTED_FEATURES]
        
        # Convert data types
        numerical_features = [f for f in EXPECTED_FEATURES if f not in ['Gender', 'Education_Level', 'Marital_Status', 'Income_Category', 'Card_Category']]
        categorical_features = ['Gender', 'Education_Level', 'Marital_Status', 'Income_Category', 'Card_Category']
        
        # Convert numerical columns
        for col in numerical_features:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            # Fill NaN with defaults
            df[col] = df[col].fillna(FEATURE_DEFAULTS[col])
        
        # Convert categorical columns
        for col in categorical_features:
            df[col] = df[col].astype(str)
            # Replace empty/null strings with defaults
            df[col] = df[col].replace(['', 'nan', 'None', 'null'], FEATURE_DEFAULTS[col])
        
        return df
        
    except Exception as e:
        logger.error(f"DataFrame preparation error: {str(e)}")
        raise

def predict_fn(input_data, model):
    """Run prediction with robust error handling"""
    try:
        logger.info(f"Starting prediction for {len(input_data)} samples")
        logger.info(f"Input data shape: {input_data.shape}")
        logger.info(f"Input columns: {list(input_data.columns)}")
        
        # Validate input data structure
        if input_data.empty:
            raise ValueError("Empty input data provided")
        
        # Ensure we have exactly the expected features in the right order
        if list(input_data.columns) != EXPECTED_FEATURES:
            logger.warning("Column order mismatch, reordering...")
            input_data = input_data[EXPECTED_FEATURES]
        
        # Log sample of input data for debugging
        logger.info(f"Sample input data:\n{input_data.head(2).to_dict()}")
        
        # Make predictions using the imblearn pipeline
        logger.info("Running model prediction...")
        
        if hasattr(model, 'predict_proba'):
            # Get prediction probabilities
            proba = model.predict_proba(input_data)
            logger.info(f"Probability matrix shape: {proba.shape}")
            
            if proba.shape[1] >= 2:
                # Binary classification - return probability of churn (class 1)
                churn_probabilities = proba[:, 1]
            else:
                # Single class case - use first column
                churn_probabilities = proba[:, 0]
                
        elif hasattr(model, 'predict'):
            # Fallback to predict method
            logger.warning("Using predict() instead of predict_proba()")
            predictions = model.predict(input_data)
            # Convert binary predictions to probabilities
            churn_probabilities = np.where(predictions == 1, 0.8, 0.2)
        else:
            raise ValueError("Model has neither predict_proba nor predict method")
        
        # Convert to list and ensure valid probabilities
        result = []
        for prob in churn_probabilities:
            if np.isnan(prob) or np.isinf(prob):
                logger.warning(f"Invalid probability detected: {prob}, using default 0.5")
                result.append(0.5)
            else:
                # Ensure probability is between 0 and 1
                result.append(float(max(0.0, min(1.0, prob))))
        
        logger.info(f"Generated {len(result)} predictions")
        logger.info(f"Prediction range: {min(result):.4f} - {max(result):.4f}")
        
        return result
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        logger.error(traceback.format_exc())
        raise ValueError(f"Prediction failed: {str(e)}")

def output_fn(prediction, response_content_type):
    """Format output with robust handling"""
    try:
        logger.info(f"Formatting output for content type: {response_content_type}")
        logger.info(f"Prediction type: {type(prediction)}, length: {len(prediction) if hasattr(prediction, '__len__') else 'N/A'}")
        
        # Ensure prediction is a list
        if not isinstance(prediction, list):
            if hasattr(prediction, 'tolist'):
                prediction = prediction.tolist()
            else:
                prediction = [prediction]
        
        # Handle different response content types
        if response_content_type in ["application/json", "text/json"] or response_content_type is None:
            # SageMaker default JSON format
            result = {
                "predictions": [
                    {
                        "churn_probability": float(pred),
                        "churn_prediction": "Yes" if pred > 0.5 else "No",
                        "confidence": "High" if abs(pred - 0.5) > 0.3 else "Medium" if abs(pred - 0.5) > 0.1 else "Low"
                    } for pred in prediction
                ],
                "model_info": {
                    "model_type": "bank_churn_classifier",
                    "version": "1.0",
                    "prediction_count": len(prediction)
                }
            }
            return json.dumps(result, indent=2)
            
        elif response_content_type in ["text/csv", "application/x-csv"]:
            # CSV format with headers
            headers = "churn_probability,churn_prediction,confidence"
            rows = []
            for pred in prediction:
                churn_pred = "Yes" if pred > 0.5 else "No"
                confidence = "High" if abs(pred - 0.5) > 0.3 else "Medium" if abs(pred - 0.5) > 0.1 else "Low"
                rows.append(f"{pred:.4f},{churn_pred},{confidence}")
            
            return headers + "\n" + "\n".join(rows)
            
        elif response_content_type == "text/plain":
            # Simple text format
            if len(prediction) == 1:
                return f"Churn Probability: {prediction[0]:.4f}"
            else:
                return "\n".join([f"Sample {i+1}: {pred:.4f}" for i, pred in enumerate(prediction)])
                
        else:
            # Default to JSON for unknown content types
            logger.warning(f"Unknown content type '{response_content_type}', defaulting to JSON")
            result = {
                "predictions": prediction,
                "model_type": "bank_churn_classifier",
                "prediction_count": len(prediction)
            }
            return json.dumps(result)
            
    except Exception as e:
        logger.error(f"Output formatting error: {str(e)}")
        logger.error(traceback.format_exc())
        # Return basic JSON on error
        try:
            return json.dumps({
                "error": "Output formatting failed",
                "predictions": prediction if isinstance(prediction, list) else [prediction],
                "raw_prediction": str(prediction)
            })
        except:
            return '{"error": "Critical output formatting failure"}'
