
# MarketMind AI - Frontend

The frontend application for MarketMind AI, an AI-powered retail intelligence and inventory optimization platform.

## Technology Stack

- React
- Vite
- JavaScript
- Axios
- React Router
- Recharts
- Lucide React
- Tailwind CSS

## Features

The frontend provides interactive dashboards for:

- Retail demand forecasting
- Customer intelligence and segmentation
- Product analytics and recommendations
- Inventory optimization
- Demand anomaly detection
- Machine learning explainability
- Executive business reporting

## Project Structure

```text
frontend/
├── public/
├── src/
│   ├── pages/
│   │   ├── AnomalyDetectionDashboard.jsx
│   │   ├── CustomerIntelligenceDashboard.jsx
│   │   ├── ExplainabilityDashboard.jsx
│   │   ├── ForecastingDashboard.jsx
│   │   ├── InventoryDashboard.jsx
│   │   ├── ProductAnalyticsDashboard.jsx
│   │   └── ReportsDashboard.jsx
│   ├── services/
│   │   └── api.js
│   ├── App.jsx
│   ├── index.css
│   └── main.jsx
├── package.json
└── vite.config.js
```

## Prerequisites

- Node.js
- npm
- MarketMind AI FastAPI backend

## Installation

From the `frontend` directory:

```bash
npm install
```

## Development

Start the Vite development server:

```bash
npm run dev
```

The frontend normally runs at:

```text
http://localhost:5173
```

## Production Build

Create an optimized production build:

```bash
npm run build
```

Preview the production build:

```bash
npm run preview
```

## Backend Connection

The frontend communicates with the FastAPI backend through Axios.

Default API base URL:

```text
http://127.0.0.1:8000/api/v1
```

To configure another backend URL, create an appropriate local environment configuration using:

```text
VITE_API_BASE_URL
```

Do not commit environment files containing private credentials.

## Data Disclaimer

MarketMind AI uses historical retail datasets and synthetic operational inventory data. Dashboard results are analytical outputs and should not be interpreted as live retail transactions.
