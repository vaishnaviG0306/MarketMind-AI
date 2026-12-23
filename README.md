# MarketMind AI
### AI-Powered Retail Intelligence and Inventory Optimization Platform

**Transforming retail data into actionable business intelligence through data engineering, machine learning, predictive analytics, and interactive dashboards.**

---

## 1. Project Overview

Retail businesses generate enormous amounts of data through product sales, customer orders, purchasing patterns, and inventory operations. However, converting this data into meaningful business decisions remains a major challenge.

Businesses need to understand:

- Which products are likely to experience higher demand?
- What purchasing patterns can be identified among customers?
- Which products are frequently purchased or reordered together?
- Which products are at risk of stockouts?
- Are there unusual changes in product demand?
- What factors influence machine learning predictions?

**MarketMind AI** is an end-to-end retail intelligence platform designed to address these challenges.

It integrates data processing, statistical analysis, machine learning, predictive modeling, recommendation systems, inventory optimization, and explainable AI into a unified application.

The platform converts historical retail datasets into analytical insights and presents them through interactive business dashboards and downloadable reports.

## 2. Problem Statement

Retail businesses face several important challenges:

| Business Challenge | Description |
|---|---|
| Demand Forecasting | Predicting future product demand from historical sales patterns is difficult. |
| Customer Understanding | Identifying different customer purchasing behaviors requires extensive order analysis. |
| Product Discovery | Understanding product relationships and frequently purchased combinations is challenging. |
| Inventory Management | Poor replenishment planning can lead to stockouts or unnecessary inventory. |
| Demand Anomalies | Unusual increases or decreases in product demand may go unnoticed. |
| Model Transparency | Business users need to understand why machine learning models generate particular predictions. |
| Fragmented Analytics | Insights distributed across different datasets and analytical tools are difficult to interpret together. |

**Core Problem:** How can historical retail data be transformed into predictive, explainable, and actionable business intelligence to support better retail planning and decision-making?

## 3. Proposed Solution

MarketMind AI provides an integrated analytical workflow that addresses these challenges.

The platform:

1. Processes historical retail datasets and prepares analytical data.
2. Performs data cleaning, transformation, and feature engineering.
3. Applies machine learning and statistical techniques to retail problems.
4. Analyzes demand, customer behavior, product relationships, and inventory requirements.
5. Detects unusual demand patterns.
6. Explains model predictions using SHAP.
7. Exposes analytical results through a FastAPI backend.
8. Presents insights through interactive React dashboards.
9. Generates downloadable executive PDF and Excel reports.

The goal is not simply to produce predictions, but to make analytical results understandable and useful for business decisions.

---

## 4. Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, JavaScript, Vite |
| UI and Styling | Tailwind CSS, CSS |
| Data Visualization | Recharts |
| Icons | Lucide React |
| API Communication | Axios |
| Backend | Python, FastAPI, Uvicorn |
| Data Processing | Pandas, NumPy, PyArrow |
| Analytical Database | DuckDB |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Statistical Analysis | SciPy |
| PDF Reporting | ReportLab, Matplotlib |
| Excel Reporting | OpenPyXL |
| Version Control | Git, GitHub |

---

## 5. System Architecture

The architecture follows a layered approach, separating data processing, machine learning, backend services, and frontend presentation.

### 5.1 High-Level Architecture

```text
                         MARKETMIND AI
            AI-POWERED RETAIL INTELLIGENCE PLATFORM
                              |
                              |
             +----------------+----------------+
             |                                 |
             v                                 v
      DATA SCIENCE LAYER                APPLICATION LAYER
             |                                 |
             v                                 v
       DATA SOURCES                    REACT FRONTEND
             |                                 |
    +--------+--------+                         |
    |        |        |                         |
    v        v        v                         |
 Walmart  Instacart Synthetic                    |
   M5      Dataset  Operational                  |
                    Data                         |
    |        |        |                          |
    +--------+--------+                          |
             |                                  |
             v                                  |
      DATA PROCESSING                           |
             |                                  |
             v                                  |
      FEATURE ENGINEERING                       |
             |                                  |
             v                                  |
    ANALYTICS AND ML ENGINE                      |
             |                                  |
     +-------+--------+                          |
     |       |        |                          |
     v       v        v                          |
 Forecast Customer Product                      |
  Models  Analytics Analytics                   |
     |       |        |                          |
     +-------+--------+                          |
             |                                  |
     +-------+--------+                          |
     |       |        |                          |
     v       v        v                          |
 Inventory Anomaly Explainability               |
 Analytics Detection                            |
     |       |        |                          |
     +-------+--------+                          |
             |                                  |
             v                                  |
      ANALYTICAL OUTPUTS                         |
             |                                  |
     +-------+--------+                          |
     |       |        |                          |
     v       v        v                          |
 Processed Model  Generated                     |
   Data   Artifacts Reports                     |
     |       |        |                          |
     +-------+--------+                          |
             |                                  |
             v                                  |
       FASTAPI BACKEND                           |
             |                                  |
       API ROUTES AND SERVICES                   |
             |                                  |
             +----------------+-----------------+
                              |
                              v
                       AXIOS API SERVICE
                              |
                              v
                       REACT DASHBOARDS
                              |
                +-------------+-------------+
                |             |             |
                v             v             v
              KPI METRICS   CHARTS       TABLES
                |             |             |
                +-------------+-------------+
                              |
                              v
                       BUSINESS INSIGHTS
                              |
                              v
                       PDF / EXCEL REPORTS
```

### 5.2 Data Science Workflow

```text
             RAW RETAIL DATASETS
                     |
                     v
              DATA INGESTION
                     |
                     v
          DATA INSPECTION AND CLEANING
                     |
                     v
            DATA TRANSFORMATION
                     |
                     v
            FEATURE ENGINEERING
                     |
                     v
           ANALYTICAL DATASETS
                     |
          +----------+----------+
          |                     |
          v                     v
    STATISTICAL ANALYSIS   MACHINE LEARNING
          |                     |
          |              +------+------+
          |              |      |      |
          |              v      v      v
          |          Training Evaluation
          |                 and
          |              Validation
          |                     |
          +----------+----------+
                     |
                     v
             ANALYTICAL RESULTS
                     |
          +----------+----------+
          |          |          |
          v          v          v
       Parquet     DuckDB    Model Files
          |          |          |
          +----------+----------+
                     |
                     v
              BACKEND SERVICES
                     |
                     v
             INTERACTIVE DASHBOARDS
                     |
                     v
              BUSINESS REPORTING
```

### 5.3 Application Request Flow

```text
                 BUSINESS USER
                       |
                       v
                REACT FRONTEND
                       |
                       v
                 AXIOS CLIENT
                       |
                       v
                FASTAPI BACKEND
                       |
                       v
                    API ROUTES
                       |
              +--------+--------+
              |                 |
              v                 v
       ANALYTICS SERVICES   REPORT SERVICES
              |                 |
              v                 v
        Processed Data       PDF / Excel
        Model Results        Documents
        Analytics Outputs
              |                 |
              +--------+--------+
                       |
                       v
                API RESPONSE
                       |
                       v
               REACT DASHBOARD
                       |
                       v
                BUSINESS INSIGHTS
```

---

## 6. Core Project Modules

### 6.1 Demand Forecasting

**Business Question:** How much product demand can be expected in the coming days?

Implemented functionalities:

- Historical sales data processing.
- Product-store-level time series analysis.
- Lag-based features.
- Rolling mean features.
- Calendar, event, SNAP, and price-related features.
- Seasonal Naive baseline.
- Moving Average baseline.
- Random Forest models.
- XGBoost forecasting model.
- Rolling one-day-ahead evaluation.
- Fixed-origin recursive forecasting.
- Forecast model comparison.

**Outcome:** Comparative demand forecasting results that help evaluate alternative forecasting approaches.

### 6.2 Customer Intelligence

**Business Question:** What different purchasing behaviors can be identified among customers?

Implemented functionalities:

- Customer purchasing behavior analysis.
- Order frequency analysis.
- Average basket size analysis.
- Product diversity analysis.
- Reorder behavior analysis.
- K-Means customer segmentation.
- Customer segment profiling.
- Segment distribution visualization.

**Outcome:** Customer segments and purchasing behavior insights that help understand different customer groups.

### 6.3 Product Analytics and Recommendations

**Business Question:** Which products perform well, are frequently reordered, or are associated with other products?

Implemented functionalities:

- Top-selling product analysis.
- Most-reordered product analysis.
- Department-level product analysis.
- Market basket analysis.
- Association rule mining.
- Popularity-based recommendations.
- Hybrid recommendations.
- Personalized recommendations.
- Collaborative filtering.
- Recommendation model evaluation and comparison.

**Outcome:** Product performance insights and recommendation results based on observed purchasing relationships.

### 6.4 Inventory Optimization

**Business Question:** Which products require replenishment, and where is stockout risk high?

Implemented functionalities:

- Historical demand-based inventory analysis.
- Lead-time demand estimation.
- Safety stock calculation.
- Reorder point calculation.
- Stockout risk classification.
- Target stock estimation.
- Reorder quantity calculation.
- Department-level inventory summaries.
- Store-level inventory summaries.
- Inventory validation checks.

**Outcome:** Inventory replenishment indicators and stockout-risk insights that support inventory planning.

*Note: Supplier details, stock quantities, lead times, and minimum order quantities used in this module include synthetic operational data.*

### 6.5 Anomaly Detection

**Business Question:** Which products demonstrate unusual demand increases or decreases?

Implemented functionalities:

- Historical demand baseline calculation.
- Rolling statistical analysis.
- Z-score-based anomaly detection.
- Demand spike identification.
- Demand drop identification.
- Department-level anomaly analysis.
- Store-level anomaly analysis.
- Daily anomaly trend visualization.
- Detection validation checks.

**Outcome:** Identification of unusual historical demand patterns for further investigation.

### 6.6 Model Explainability

**Business Question:** Why did the machine learning model generate a particular prediction?

Implemented functionalities:

- XGBoost feature importance.
- SHAP-based feature contribution analysis.
- Global feature importance.
- Sample-level explanations.
- Local prediction explanations.
- Positive and negative feature contributions.
- Prediction reconstruction validation.

**Outcome:** Greater transparency into the features influencing model predictions.

*SHAP explanations describe model behavior and do not establish causal relationships.*

### 6.7 Business Reporting

**Business Question:** How can analytical findings be shared and reviewed outside the application?

Implemented functionalities:

- Executive PDF report generation.
- Multi-sheet Excel analytics workbook.
- Backend report download endpoints.
- Frontend report download integration.

**Outcome:** Downloadable business reports containing analytical results and supporting information.

---

## 7. Dataset Information

MarketMind AI uses separate datasets for different analytical purposes.

### Walmart M5 Forecasting Dataset

Used for:

- Historical product demand analysis.
- Store and department sales analysis.
- Demand forecasting.
- Inventory demand calculations.
- Demand anomaly detection.

Dataset characteristics:

- 3,049 products.
- 10 stores.
- 3 states.
- 30,490 product-store time series.
- Historical daily sales covering 2011–2016.

### Instacart Market Basket Dataset

Used for:

- Customer purchasing behavior.
- Customer segmentation.
- Product reorder analysis.
- Market basket analysis.
- Product recommendation experiments.

Dataset characteristics:

- 206,209 customers.
- 49,688 products.
- Historical order and product interaction records.

### Synthetic Operational Data

Used for:

- Inventory stock quantities.
- Supplier identifiers.
- Lead-time assumptions.
- Minimum order quantities.
- Inventory optimization demonstrations.

These fields are synthetic and are not actual retailer or supplier operational records.

---

## 8. Results and Evaluation

The project includes multiple analytical experiments and implemented outputs.

| Module | Implemented Result |
|---|---|
| Demand Forecasting | Compared Seasonal Naive, Moving Average, Random Forest, and XGBoost |
| Customer Intelligence | Segmented 206,209 customers into 3 groups |
| Product Analytics | Implemented association, popularity, hybrid, and collaborative filtering recommendations |
| Inventory Optimization | Analyzed 30,490 product-store records |
| Anomaly Detection | Identified 59,232 anomalies in the analyzed historical window |
| Explainability | Validated 2,000 SHAP sample explanations |
| Business Reporting | Generated executive PDF and 76-worksheet Excel workbook |

### Forecasting Model Comparison

Rolling one-day-ahead evaluation:

| Model | WAPE |
|---|---:|
| Seasonal Naive | 86.94% |
| Moving Average (28-day) | 72.49% |
| Random Forest V1 | 70.58% |
| Random Forest V2 | 70.261% |
| XGBoost | 70.157% |

Lower WAPE indicates lower forecast error.

These are experimental historical evaluation results, not guaranteed future forecasting accuracy.

---

## 9. Repository Structure

```text
MarketMind-AI/
|
+-- backend/
|   +-- app/
|       +-- api/
|       |   +-- routes/
|       |       +-- overview.py
|       |       +-- forecasting.py
|       |       +-- customer_intelligence.py
|       |       +-- product_analytics.py
|       |       +-- inventory.py
|       |       +-- anomaly_detection.py
|       |       +-- explainability.py
|       |       +-- reports.py
|       |
|       +-- core/
|       +-- schemas/
|       +-- services/
|       +-- main.py
|
+-- frontend/
|   +-- src/
|       +-- pages/
|       +-- components/
|       +-- services/
|       +-- App.jsx
|       +-- index.css
|       +-- main.jsx
|   +-- package.json
|
+-- src/
|   +-- marketmind/
|       +-- data/
|       +-- features/
|       +-- forecasting/
|       +-- segmentation/
|       +-- recommendations/
|       +-- inventory/
|       +-- anomaly_detection/
|       +-- explainability/
|       +-- reporting/
|       +-- utils/
|
+-- data/
|   +-- raw/
|   +-- processed/
|   +-- external/
|
+-- models/
|
+-- reports/
|   +-- generated/
|   +-- figures/
|
+-- notebooks/
|
+-- tests/
|
+-- docs/
|
+-- requirements.txt
+-- README.md
+-- .gitignore
```

---

## 10. Installation and Execution

### Prerequisites

- Python 3.10 or a compatible version required by the project dependencies.
- Node.js and npm.
- Git.
- Required datasets and generated analytical artifacts for the relevant modules.

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd MarketMind-AI
```

### Step 2: Create a Python Environment

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install Python dependencies:

```powershell
pip install -r requirements.txt
```

### Step 3: Start the Backend

From the project root:

```powershell
uvicorn app.main:app --reload --reload-dir backend --app-dir backend
```

Backend:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### Step 4: Start the Frontend

Open a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Frontend:

`http://localhost:5173`

The frontend communicates with the backend using Axios.

Default API base URL:

`http://127.0.0.1:8000/api/v1`

---

## 11. Important Data and Methodological Limitations

Transparency is essential when interpreting analytical results.

- Walmart M5 and Instacart are separate datasets, not one combined retailer.
- Walmart M5 does not contain customer identifiers.
- Instacart does not provide actual product prices, revenue, or absolute calendar dates.
- Synthetic inventory and supplier fields are illustrative.
- Historical datasets do not represent live retail transactions.
- Forecasting metrics represent historical evaluation results, not guaranteed future performance.
- SHAP explains model behavior, not causality.
- Recommendation evaluation results are experimental and do not establish production performance.

---

## 12. Project Objective

MarketMind AI demonstrates how data engineering, machine learning, statistical analysis, explainable AI, backend development, and frontend visualization can be integrated into a unified retail intelligence application.

The project focuses on transforming historical retail data into understandable analytical outputs that support:

- Better demand planning.
- Improved customer understanding.
- Product discovery and recommendations.
- Inventory replenishment decisions.
- Detection of unusual demand patterns.
- Transparent interpretation of machine learning predictions.
- Business reporting and decision support.

---

## 13. Future Scope

Potential future improvements include:

- Integration with live retail data sources.
- More extensive multi-origin forecasting validation.
- Additional inventory scenario simulations.
- Automated periodic report generation.
- Deployment with production-grade monitoring and security.
- Integration with real inventory management systems.

---

**MarketMind AI — From Retail Data to Business Intelligence.**