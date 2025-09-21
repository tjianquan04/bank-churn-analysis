# 🏦 Bank Customer Churn Analysis Dashboard

A comprehensive AI-powered analytics dashboard for predicting and analyzing customer churn in banking services. This project combines advanced machine learning models with interactive visualizations to provide actionable insights for customer retention strategies.

## 🌟 Features

### 📊 **Interactive Dashboard**
- **Real-time Analytics**: Live monitoring of customer churn patterns
- **Modern UI**: Dark-themed, responsive design with gradient styling
- **Multi-page Navigation**: Organized sections for different analysis types

### 🤖 **Machine Learning Capabilities**
- **Local ML Model**: Pre-trained model for churn prediction
- **SHAP Explanations**: Model interpretability with feature importance
- **Batch Predictions**: Process multiple customers simultaneously
- **Individual Predictions**: Single customer risk assessment

### 📈 **Analytics & Insights**
- **Demographic Analysis**: Age, income, and card category patterns
- **Financial Behavior**: Transaction patterns and credit utilization
- **Customer Segmentation**: Risk-based customer grouping
- **Actionable Recommendations**: Data-driven retention strategies

### 🎯 **Key Performance Indicators**
- Total customer count and churn rates
- Average churn probability
- High-risk customer identification
- Real-time business intelligence metrics

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/bank-churn-analysis.git
   cd bank-churn-analysis
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

5. **Access the dashboard**
   Open your browser and navigate to `http://localhost:8501`

## 📁 Project Structure

```
bank-churn-analysis/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                      # Project documentation
├── .gitignore                     # Git ignore rules
├── components/                    # UI components
│   ├── kpi_cards.py              # KPI dashboard cards
│   ├── churn_charts.py           # Visualization components
│   ├── customer_segments.py      # Customer segmentation
│   └── insights.py               # AI insights and recommendations
├── pages/                        # Application pages
│   ├── customers.py              # Customer management
│   ├── predictions.py            # Batch predictions
│   ├── individual_prediction.py  # Single customer prediction
│   └── csv_predictions.py        # CSV file predictions
├── services/                     # Backend services
│   ├── customer_data.py          # Data processing
│   ├── dashboard_data.py         # Dashboard data management
│   ├── local_model_service.py    # ML model service
│   └── dynamoDB.py              # Database operations
├── data/                         # Data files
├── models/                       # ML model files
├── outputs/                      # Generated outputs
└── utils/                        # Utility functions
```

## 🛠️ Technology Stack

- **Frontend**: Streamlit, HTML/CSS, JavaScript
- **Backend**: Python, Flask
- **Machine Learning**: scikit-learn, SHAP, imbalanced-learn
- **Data Processing**: pandas, numpy, scipy
- **Visualization**: Plotly, matplotlib, seaborn
- **Cloud**: AWS (SageMaker, DynamoDB, S3)
- **Deployment**: Docker, AWS Elastic Beanstalk

## 📊 Dashboard Pages

### 1. **Main Dashboard** 📈
- Key performance indicators
- Demographic analysis charts
- Financial behavior patterns
- Customer segmentation insights

### 2. **Customer Management** 👥
- Customer database exploration
- Individual customer profiles
- Search and filter capabilities

### 3. **Predictions** 🔮
- Batch churn predictions
- Model performance metrics
- SHAP-based explanations
- Risk assessment tables

### 4. **Individual Prediction** 🎯
- Single customer risk assessment
- Feature importance analysis
- Personalized recommendations

### 5. **CSV Predictions** 📊
- Bulk prediction processing
- File upload and validation
- Results export functionality

## 🔧 Configuration

### Environment Variables
Create a `.env` file in the root directory:
```env
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_REGION=your_region
```

### Model Configuration
- Place your trained model file as `models/best_model.pkl`
- Ensure the model is compatible with scikit-learn
- Update model path in `services/local_model_service.py` if needed

## 📈 Usage Examples

### Running Predictions
```python
# Individual prediction
from services.local_model_service import LocalModelService
model_service = LocalModelService()
prediction = model_service.predict_single(customer_data)

# Batch predictions
predictions = model_service.predict_batch(customer_dataframe)
```

### Data Processing
```python
from services.customer_data import CustomerDataProcessor
processor = CustomerDataProcessor()
processed_data = processor.process_customer_data(raw_data)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Streamlit team for the amazing framework
- scikit-learn for machine learning capabilities
- SHAP for model interpretability
- AWS for cloud services
- The open-source community for various libraries

## 📞 Support

For support, email your-email@example.com or create an issue in this repository.

## 🔄 Version History

- **v4.0** - Local model integration, enhanced UI, SHAP explanations
- **v3.0** - AWS integration, batch predictions
- **v2.0** - Advanced analytics, customer segmentation
- **v1.0** - Initial release with basic dashboard

---

**Built with ❤️ using Python, Streamlit, and Machine Learning**
