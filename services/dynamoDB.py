# Customer Data Service - DynamoDB version
import pandas as pd
import numpy as np
import os
import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional

import boto3
from decimal import Decimal

# ---------- DynamoDB setup ----------
dynamodb = boto3.resource("dynamodb", region_name="ap-southeast-5")
churn_table = dynamodb.Table("Churn-Predictions")
customer_table = dynamodb.Table("Customer-DB")




# ---------- Churn Predictions ----------
def save_prediction(data: dict):
    """Save prediction result into Churn-Predictions table"""
    item = {
        "prediction_id": str(uuid.uuid4()),
        "created_at": datetime.utcnow().isoformat(),
        **_serialize(data)
    }
    churn_table.put_item(Item=item)
    return item


class churn_data:
    @staticmethod
    def get_predictions():
        """Fetch churn predictions from DynamoDB"""
        response = churn_table.scan()
        items = response.get("Items", [])

        normalized = []
        for item in items:
            raw_label = item.get("predicted_label", 0)
            label_text = "Will Churn" if int(raw_label) == 1 else "Will Stay"

            normalized.append({
                "PredictionID": item.get("prediction_id", ""),
                "Created_At": item.get("created_at", ""),
                "Churn_Probability": float(item.get("churn_probability", 0)),
                "Predicted_Label": label_text,
                "Predicted_Label_Raw": raw_label,
                "Recommended_Action": item.get("recommended_action", ""),
                "Top_Reasons": item.get("top_reasons", "N/A"),
                "Reason_Comment": item.get("reason_comment", "N/A"),
            })

        return pd.DataFrame(normalized) if normalized else pd.DataFrame()


# ---------- Customer DB ----------
def save_customer(data: dict):
    """Save raw customer data into Customer-DB"""
    item = {
        **_serialize(data)
    }
    customer_table.put_item(Item=item)
    return item


class customer_data:
    @staticmethod
    def get_customers():
        """Fetch raw customers from Customer-DB"""
        response = customer_table.scan()
        items = response.get("Items", [])

        # just return DataFrame of raw items
        return pd.DataFrame(items) if items else pd.DataFrame()


def _serialize(item: Dict[str, Any]) -> Dict[str, Any]:
    """Convert Python types to DynamoDB compatible types."""
    def convert(v):
        if isinstance(v, list):
            return [convert(x) for x in v]
        elif isinstance(v, dict):
            return {k: convert(x) for k, x in v.items()}
        elif isinstance(v, float):
            return Decimal(str(v))
        elif isinstance(v, np.int64):
            return int(v)
        elif isinstance(v, np.float64):
            return Decimal(str(v))
        else:
            return v
    return {k: convert(v) for k, v in item.items()}

def _deserialize(item: Dict[str, Any]) -> Dict[str, Any]:
    """Convert DynamoDB Decimals back into Python floats/ints."""
    def convert(v):
        if isinstance(v, list):
            return [convert(x) for x in v]
        elif isinstance(v, dict):
            return {k: convert(x) for k, x in v.items()}
        elif isinstance(v, Decimal):
            # safely cast Decimal to int or float
            if v % 1 == 0:
                return int(v)
            return float(v)
        else:
            return v
    return {k: convert(v) for k, v in item.items()}


class CustomerDataService:
    def __init__(self):
        self.customers_df = None
        self.predictions_df = None
        self._load_data()

    def _load_data(self):
        """Load customer data and predictions from DynamoDB"""
        try:
            # ---- Fetch customers ----
            cust_resp = customer_table.scan()
            cust_items = cust_resp.get("Items", [])
            if cust_items:
                self.customers_df = pd.DataFrame([_deserialize(i) for i in cust_items])
            
            # ---- Fetch predictions ----
            pred_resp = churn_table.scan()
            pred_items = pred_resp.get("Items", [])
            if pred_items:
                normalized = []
                for item in pred_items:
                    item = _deserialize(item)
                    raw_label = item.get("predicted_label", 0)
                    label_text = "Will Churn" if int(raw_label) == 1 else "Will Stay"
                    normalized.append({
                        "PredictionID": item.get("prediction_id", ""),
                        "Created_At": item.get("created_at", ""),
                        "Churn_Probability": float(item.get("churn_probability", 0)),
                        "Predicted_Label": label_text,
                        "Predicted_Label_Raw": raw_label,
                        "Recommended_Action": item.get("recommended_action", ""),
                        "Top_Reasons": item.get("top_reasons", "N/A"),
                        "Reason_Comment": item.get("reason_comment", "N/A"),
                    })
                self.predictions_df = pd.DataFrame(normalized)
            
            # ---- Fallbacks ----
            if self.customers_df is None:
                self.customers_df = self._create_sample_customer_data()
            if self.predictions_df is None:
                self.predictions_df = self._create_sample_prediction_data()

        except Exception as e:
            print(f"Error loading from DynamoDB: {e}")
            self.customers_df = self._create_sample_customer_data()
            self.predictions_df = self._create_sample_prediction_data()

    # ----------------- keep your helper methods unchanged -----------------
    def _create_sample_customer_data(self) -> pd.DataFrame:
        np.random.seed(42)
        n_customers = 50
        return pd.DataFrame({
            "CLIENTNUM": range(100000, 100000 + n_customers),
            "Customer_Age": np.random.randint(20, 80, n_customers),
            "Gender": np.random.choice(["M", "F"], n_customers),
            "Income_Category": np.random.choice(
                ["Less than $40K", "$40K - $60K", "$60K - $80K", "$80K - $120K", "$120K +"],
                n_customers
            ),
            "Attrition_Flag": np.random.choice(
                ["Existing Customer", "Attrited Customer"],
                n_customers,
                p=[0.84, 0.16]
            )
        })

    def _create_sample_prediction_data(self) -> pd.DataFrame:
        np.random.seed(42)
        n_predictions = 20
        return pd.DataFrame({
            "Churn_Probability": np.random.uniform(0, 1, n_predictions),
            "Predicted_Label": np.random.choice(["Churn", "No Churn"], n_predictions),
            "Recommended_Action": [f"Action {i}" for i in range(n_predictions)],
            "Top_Reasons": [f"Reason {i}" for i in range(n_predictions)],
            "Reason_Comment": [f"Comment {i}" for i in range(n_predictions)],
        })

    # ---- keep get_customers / get_predictions same, but now they use DynamoDB ----
    def get_customers(self, limit: Optional[int] = None) -> pd.DataFrame:
        if self.customers_df is None:
            return pd.DataFrame()
        if limit:
            return self.customers_df.head(limit)
        return self.customers_df

    def get_predictions(self, limit: Optional[int] = None) -> pd.DataFrame:
        if self.predictions_df is None:
            return pd.DataFrame()
        if limit:
            return self.predictions_df.head(limit)
        return self.predictions_df
    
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
        avg_credit_limit = filtered_df['Credit_Limit'].apply(pd.to_numeric, errors='coerce').mean()
        churn_rate = (attrited / total) * 100
        
        return {
            'total': total,
            'attrited': attrited,
            'high_risk': high_risk,
            'avg_credit_limit': self.format_currency(avg_credit_limit),
            'churn_rate': f'{churn_rate:.1f}'
        }
        
        
    def calculate_churn_risk(self, customer: Dict[str, Any]) -> float:
        """Calculate churn risk score for a customer"""
        risk_score = 0
        
        # Age factor
        age = customer.get('Customer_Age', 0)
        if int(age) > 60:
            risk_score += 10
        elif int(age) < 30:
            risk_score += 15
        
        # Inactivity factor
        inactive_months = customer.get('Months_Inactive_12_mon', 0)
        if int(inactive_months) > 3:
            risk_score += 20
        
        # Contact frequency factor
        contacts = customer.get('Contacts_Count_12_mon', 0)
        if int(contacts) > 4:
            risk_score += 15
        
        # Utilization factor
        utilization = customer.get('Avg_Utilization_Ratio', 0)
        if float(utilization) > 0.7:
            risk_score += 25
        elif float(utilization) < 0.1:
            risk_score += 10
        
        # Transaction factor
        transactions = customer.get('Total_Trans_Ct', 0)
        if int(transactions) < 20:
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

# Create singleton instance
customer_data = CustomerDataService()
