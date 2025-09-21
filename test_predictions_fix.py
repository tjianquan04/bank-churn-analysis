#!/usr/bin/env python3
"""
Test script to verify the predictions view functionality fix
"""
import sys
import os
sys.path.append('/home/ubuntu/churn-app')

from services.dynamoDB import customer_data
import pandas as pd

def test_predictions_data():
    """Test that predictions data is loaded correctly with all required fields"""
    print("Testing predictions data loading...")
    
    # Get predictions data
    predictions_df = customer_data.get_predictions()
    
    if predictions_df.empty:
        print("❌ No predictions data found")
        return False
    
    print(f"✅ Found {len(predictions_df)} predictions")
    
    # Check required columns
    required_columns = ['Churn_Probability', 'Predicted_Label', 'Recommended_Action', 'Top_Reasons', 'Reason_Comment']
    missing_columns = [col for col in required_columns if col not in predictions_df.columns]
    
    if missing_columns:
        print(f"❌ Missing columns: {missing_columns}")
        return False
    
    print("✅ All required columns present")
    
    # Check data quality
    print("\nData sample:")
    print(predictions_df[['Churn_Probability', 'Predicted_Label', 'Recommended_Action']].head())
    
    # Check for empty recommended actions
    empty_actions = predictions_df['Recommended_Action'].isna() | (predictions_df['Recommended_Action'] == '')
    if empty_actions.any():
        print(f"⚠️  Found {empty_actions.sum()} rows with empty recommended actions")
    else:
        print("✅ All rows have recommended actions")
    
    return True

def test_row_id_generation():
    """Test the row ID generation logic"""
    print("\nTesting row ID generation...")
    
    predictions_df = customer_data.get_predictions()
    if predictions_df.empty:
        print("❌ No data to test")
        return False
    
    # Simulate the row ID generation logic
    if 'CLIENTNUM' in predictions_df.columns:
        row_ids = predictions_df['CLIENTNUM'].astype(str)
    elif 'PredictionID' in predictions_df.columns:
        row_ids = predictions_df['PredictionID'].astype(str)
    else:
        row_ids = (predictions_df.index.astype(str) + '_' + 
                  predictions_df.get('Churn_Probability', pd.Series([0] * len(predictions_df))).astype(str))
    
    print(f"✅ Generated {len(row_ids)} unique row IDs")
    print(f"Sample row IDs: {row_ids.head().tolist()}")
    
    # Check for duplicates
    if len(row_ids) != len(row_ids.unique()):
        print("❌ Found duplicate row IDs")
        return False
    
    print("✅ All row IDs are unique")
    return True

if __name__ == "__main__":
    print("🧪 Testing Predictions View Fix")
    print("=" * 40)
    
    success = True
    success &= test_predictions_data()
    success &= test_row_id_generation()
    
    print("\n" + "=" * 40)
    if success:
        print("✅ All tests passed! The fix should work correctly.")
    else:
        print("❌ Some tests failed. Please check the issues above.")
