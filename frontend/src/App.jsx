
import { useEffect, useState } from 'react'

import ForecastingDashboard from './pages/ForecastingDashboard'
import CustomerIntelligenceDashboard from './pages/CustomerIntelligenceDashboard'
import ProductAnalyticsDashboard from './pages/ProductAnalyticsDashboard'
import InventoryDashboard from './pages/InventoryDashboard'
import AnomalyDetectionDashboard from './pages/AnomalyDetectionDashboard'
import ExplainabilityDashboard from './pages/ExplainabilityDashboard'
import ReportsDashboard from './pages/ReportsDashboard'

import {
  LayoutDashboard,
  TrendingUp,
  Users,
  Package,
  Warehouse,
  AlertTriangle,
  BrainCircuit,
  FileText,
  RefreshCw,
  Activity,
  Menu,
  X,
  Database,
  ArrowUpRight,
  BarChart3,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'

import api from './services/api'

const sections = [
  { id: 'overview', label: 'Executive Overview', icon: LayoutDashboard },
  { id: 'forecasting', label: 'Demand Forecasting', icon: TrendingUp },
  { id: 'customers', label: 'Customer Intelligence', icon: Users },
  { id: 'products', label: 'Product Analytics', icon: Package },
  { id: 'inventory', label: 'Inventory Optimization', icon: Warehouse },
  { id: 'anomalies', label: 'Anomaly Detection', icon: AlertTriangle },
  { id: 'explainability', label: 'Model Explainability', icon: BrainCircuit },
  { id: 'reports', label: 'Business Reports', icon: FileText },
]

const endpoints = {
  products: '/products/top-selling',
  inventory: '/inventory/department-summary',
  anomalies: '/anomalies/department-summary',
  explainability: '/explainability/feature-importance',
}

const dedicatedDashboards = [
  'forecasting',
  'customers',
  'products',
  'inventory',
  'anomalies',
  'explainability',
  'reports',
]

const capabilityDetails = {
  forecasting: {
    title: 'Demand Forecasting',
    description:
      'Explore historical demand patterns, forecast horizons, model comparisons and forecast evaluation.',
    source: 'Walmart M5 historical data',
    section: 'forecasting',
    icon: TrendingUp,
  },
  customer_behavior: {
    title: 'Customer Intelligence',
    description:
      'Understand customer purchasing patterns, behavioral segments, reorder activity and basket insights.',
    source: 'Instacart purchase data',
    section: 'customers',
    icon: Users,
  },
  recommendations: {
    title: 'Product Analytics',
    description:
      'Explore product performance, frequently purchased combinations and recommendation model results.',
    source: 'Instacart purchase data',
    section: 'products',
    icon: Package,
  },
  inventory: {
    title: 'Inventory Optimization',
    description:
      'Review replenishment requirements, reorder quantities, stockout risk and inventory scenarios.',
    source: 'Historical demand + synthetic inputs',
    section: 'inventory',
    icon: Warehouse,
  },
  anomalies: {
    title: 'Anomaly Detection',
    description:
      'Identify unusual historical demand movements, spikes, drops and affected product groups.',
    source: 'Walmart M5 historical data',
    section: 'anomalies',
    icon: AlertTriangle,
  },
  explainability: {
    title: 'Model Explainability',
    description:
      'Inspect feature importance and individual prediction contributions to understand model behavior.',
    source: 'Forecast model explanations',
    section: 'explainability',
    icon: BrainCircuit,
  },
}

function extractRows(payload) {
  if (Array.isArray(payload)) return payload
  if (Array.isArray(payload?.data)) return payload.data
  if (Array.isArray(payload?.records)) return payload.records
  return []
}

function formatValue(value) {
  if (value === null || value === undefined) return '—'
  if (typeof value === 'object') return JSON.stringify(value)
  return String(value)
}

function Sidebar({ active, setActive, mobileOpen, setMobileOpen }) {
  return (
    <>
      {mobileOpen && (
        <button
          type="button"
          className="mobile-overlay"
          onClick={() => setMobileOpen(false)}
          aria-label="Close navigation overlay"
          tabIndex={-1}
        />
      )}

      <aside
        className={`sidebar ${mobileOpen ? 'sidebar-open' : ''}`}
        aria-label="Main sidebar"
      >
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <Activity size={23} />
          </div>

          <div>
            <h1>
              MarketMind<span> AI</span>
            </h1>
            <p>RETAIL INTELLIGENCE</p>
          </div>

          <button
            type="button"
            className="mobile-close"
            onClick={() => setMobileOpen(false)}
            aria-label="Close navigation menu"
          >
            <X size={19} />
          </button>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav className="navigation" aria-label="Workspace navigation">
          {sections.map((section) => {
            const Icon = section.icon
            const isActive = active === section.id

            return (
              <button
                type="button"
                key={section.id}
                className={`nav-item ${isActive ? 'active' : ''}`}
                onClick={() => {
                  setActive(section.id)
                  setMobileOpen(false)
                }}
                aria-current={isActive ? 'page' : undefined}
              >
                <Icon size={18} aria-hidden="true" />
                <span>{section.label}</span>
              </button>
            )
          })}
        </nav>

        <div className="sidebar-bottom">
          <div className="connection-indicator">
            <Database size={17} aria-hidden="true" />
            <div>
              <strong>DATA PROVENANCE</strong>
              <small>Historical + synthetic sources</small>
            </div>
          </div>

          <p className="sidebar-version">MarketMind AI · v1.0.0</p>
        </div>
      </aside>
    </>
  )
}

function MetricCard({ label, value, description, icon: Icon }) {
  return (
    <div className="metric-card">
      <div className="metric-top">
        <span>{label}</span>
        <div className="metric-icon" aria-hidden="true">
          <Icon size={19} />
        </div>
      </div>

      <div className="metric-value">{value}</div>
      <div className="metric-description">{description}</div>
    </div>
  )
}

function CapabilityCard({ capability, available, onNavigate }) {
  const Icon = capability.icon

  return (
    <article className="module-card">
      <div className="module-card-top">
        <div className="metric-icon" aria-hidden="true">
          <Icon size={19} />
        </div>

        <span
          className={`availability ${
            available ? 'available' : 'unavailable'
          }`}
        >
          {available ? 'Available' : 'Unavailable'}
        </span>
      </div>

      <h4 className="module-name">{capability.title}</h4>

      <p className="module-description">
        {capability.description}
      </p>

      <p className="module-source">
        <Database size={13} aria-hidden="true" />
        {capability.source}
      </p>

      <button
        type="button"
        className="refresh-button"
        onClick={() => onNavigate(capability.section)}
        disabled={!available}
        aria-label={`Open ${capability.title}`}
      >
        Explore module
        <ArrowUpRight size={15} aria-hidden="true" />
      </button>
    </article>
  )
}

function Overview({ overview, loading, error, onNavigate }) {
  if (loading) {
    return (
      <div className="state-message" role="status" aria-live="polite">
        Loading executive overview...
      </div>
    )
  }

  if (error) {
    return (
      <div className="error-message" role="alert">
        {error}
      </div>
    )
  }

  if (!overview) return null

  const analytics = overview.analytics || {}
  const availableModules = Number(overview.available_modules) || 0
  const totalModules = Number(overview.total_modules) || 0

  const capabilities = Object.entries(capabilityDetails).map(
    ([key, details]) => ({
      ...details,
      available: Boolean(analytics[key]?.available),
    })
  )

  const forecastingReady = Boolean(analytics.forecasting?.available)
  const customersReady = Boolean(analytics.customer_behavior?.available)
  const inventoryReady = Boolean(analytics.inventory?.available)

  return (
    <>
      <section className="welcome-section">
        <div>
          <div className="eyebrow">
            RETAIL INTELLIGENCE · EXECUTIVE WORKSPACE
          </div>

          <h2>Executive Overview</h2>

          <p>
            A unified view of retail demand, customer purchasing behavior,
            product recommendations and inventory intelligence.
            Explore the analytics capabilities supporting better-informed
            retail decisions.
          </p>
        </div>

        <span className="panel-tag">HISTORICAL DATA</span>
      </section>

      <section className="metrics-grid" aria-label="Platform readiness">
        <MetricCard
          label="Platform Readiness"
          value={`${availableModules}/${totalModules}`}
          description="Analytics data sources available"
          icon={ShieldCheck}
        />

        <MetricCard
          label="Demand Forecasting"
          value={forecastingReady ? 'Ready' : 'Unavailable'}
          description="Historical demand analysis"
          icon={TrendingUp}
        />

        <MetricCard
          label="Customer Intelligence"
          value={customersReady ? 'Ready' : 'Unavailable'}
          description="Instacart purchase behavior"
          icon={Users}
        />

        <MetricCard
          label="Inventory Optimization"
          value={inventoryReady ? 'Ready' : 'Unavailable'}
          description="Inventory analysis with synthetic inputs"
          icon={Warehouse}
        />
      </section>

      <section className="panel">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">ANALYTICS WORKSPACE</div>
            <h3>Explore Intelligence Modules</h3>
            <p>
              Six connected capabilities covering the retail analytics
              workflow. Select a module to explore its dashboards.
            </p>
          </div>

          <span className="panel-tag">
            {availableModules} OF {totalModules} AVAILABLE
          </span>
        </div>

        <div className="module-grid">
          {capabilities.map((capability) => (
            <CapabilityCard
              key={capability.section}
              capability={capability}
              available={capability.available}
              onNavigate={onNavigate}
            />
          ))}
        </div>
      </section>

      <section className="panel">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">DATA & METHODOLOGY</div>
            <h3>Understand the Data Behind the Insights</h3>
            <p>
              Each analytics area uses its appropriate dataset and
              documented assumptions.
            </p>
          </div>

          <span className="panel-tag">DATA PROVENANCE</span>
        </div>

        <div className="module-grid">
          <article className="module-card">
            <div className="module-card-top">
              <div className="metric-icon" aria-hidden="true">
                <BarChart3 size={19} />
              </div>
              <span className="availability available">Historical</span>
            </div>

            <h4 className="module-name">Walmart M5</h4>
            <p className="module-description">
              Historical daily product-store sales used for demand
              forecasting, inventory analysis, anomaly detection and
              model explainability.
            </p>
          </article>

          <article className="module-card">
            <div className="module-card-top">
              <div className="metric-icon" aria-hidden="true">
                <Users size={19} />
              </div>
              <span className="availability available">Historical</span>
            </div>

            <h4 className="module-name">Instacart</h4>
            <p className="module-description">
              Historical order and product relationships used for
              customer behavior, product analytics and recommendations.
              It is a separate dataset from Walmart M5.
            </p>
          </article>

          <article className="module-card">
            <div className="module-card-top">
              <div className="metric-icon" aria-hidden="true">
                <Sparkles size={19} />
              </div>
              <span className="availability">Synthetic</span>
            </div>

            <h4 className="module-name">Operational Inputs</h4>
            <p className="module-description">
              Synthetic inventory and supplier attributes support
              replenishment calculations and stockout-risk scenarios.
              They are not live supplier or warehouse records.
            </p>
          </article>
        </div>
      </section>

      <section className="panel">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">INTERPRETATION</div>
            <h3>How to Use This Workspace</h3>
          </div>
        </div>

        <div className="module-grid">
          <article className="module-card">
            <h4 className="module-name">Explore patterns</h4>
            <p className="module-description">
              Start with historical demand and customer purchasing
              behavior to understand patterns in the available data.
            </p>
          </article>

          <article className="module-card">
            <h4 className="module-name">Evaluate decisions</h4>
            <p className="module-description">
              Review recommendations, replenishment calculations and
              detected demand anomalies with their methodology.
            </p>
          </article>

          <article className="module-card">
            <h4 className="module-name">Understand predictions</h4>
            <p className="module-description">
              Use model explainability to inspect the features
              contributing to forecasting predictions.
            </p>
          </article>
        </div>
      </section>
    </>
  )
}

function DataTable({ rows }) {
  if (!rows.length) {
    return (
      <div className="empty-state">
        No records available for this endpoint.
      </div>
    )
  }

  const columns = Object.keys(rows[0])

  return (
    <div className="table-wrapper">
      <table>
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column}>
                {column.replaceAll('_', ' ')}
              </th>
            ))}
          </tr>
        </thead>

        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>
              {columns.map((column) => (
                <td key={column}>
                  {formatValue(row[column])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function AnalyticsPage({ section, payload, loading, error }) {
  const rows = extractRows(payload)

  const titles = {
    products: 'Product Analytics',
    inventory: 'Inventory Optimization',
    anomalies: 'Anomaly Detection',
    explainability: 'Model Explainability',
  }

  if (loading) {
    return (
      <div className="state-message" role="status" aria-live="polite">
        Loading analytics data...
      </div>
    )
  }

  if (error) {
    return (
      <div className="error-message" role="alert">
        {error}
      </div>
    )
  }

  return (
    <>
      <div className="welcome-section">
        <div>
          <div className="eyebrow">ANALYTICS MODULE</div>
          <h2>{titles[section] || 'Analytics'}</h2>
          <p>
            Analytics retrieved from the MarketMind AI backend.
          </p>
        </div>

        <span className="panel-tag">CONNECTED API</span>
      </div>

      <section className="panel">
        <div className="panel-heading">
          <div>
            <h3>{payload?.module || titles[section] || 'Analytics'}</h3>
            <p>{rows.length} records returned by the API</p>
          </div>

          <span className="availability available">
            Data loaded
          </span>
        </div>

        <DataTable rows={rows} />
      </section>
    </>
  )
}

function App() {
  const [active, setActive] = useState('overview')
  const [overview, setOverview] = useState(null)
  const [payload, setPayload] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [mobileOpen, setMobileOpen] = useState(false)
  const [refreshKey, setRefreshKey] = useState(0)

  useEffect(() => {
    let cancelled = false

    async function loadData() {
      if (dedicatedDashboards.includes(active)) {
        setLoading(false)
        setError('')
        return
      }

      setLoading(true)
      setError('')

      try {
        if (active === 'overview') {
          const response = await api.get('/overview/')

          if (!cancelled) {
            setOverview(response.data)
          }
        } else if (endpoints[active]) {
          const response = await api.get(endpoints[active])

          if (!cancelled) {
            setPayload(response.data)
          }
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err.response?.data?.detail ||
              'Unable to load analytics. Check that the FastAPI backend is running.'
          )
        }
      } finally {
        if (!cancelled) {
          setLoading(false)
        }
      }
    }

    loadData()

    return () => {
      cancelled = true
    }
  }, [active, refreshKey])

  const currentSection = sections.find(
    (item) => item.id === active
  )

  function navigateTo(sectionId) {
    setActive(sectionId)
    setMobileOpen(false)
  }

  return (
    <div className="app-shell">
      <Sidebar
        active={active}
        setActive={setActive}
        mobileOpen={mobileOpen}
        setMobileOpen={setMobileOpen}
      />

      <main className="main-content">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="menu-button"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
              aria-expanded={mobileOpen}
            >
              <Menu size={21} />
            </button>

            <div className="breadcrumb" aria-label="Current page">
              Workspace <span>/</span> {currentSection?.label}
            </div>
          </div>

          <button
            type="button"
            className="refresh-button"
            onClick={() => setRefreshKey((value) => value + 1)}
            aria-label="Refresh current dashboard data"
            title="Refresh current dashboard data"
          >
            <RefreshCw size={15} aria-hidden="true" />
            Refresh data
          </button>
        </header>

        <div className="page-content">
          {active === 'overview' ? (
            <Overview
              overview={overview}
              loading={loading}
              error={error}
              onNavigate={navigateTo}
            />
          ) : active === 'forecasting' ? (
            <ForecastingDashboard key={refreshKey} />
          ) : active === 'customers' ? (
            <CustomerIntelligenceDashboard key={refreshKey} />
          ) : active === 'products' ? (
            <ProductAnalyticsDashboard key={refreshKey} />
          ) : active === 'inventory' ? (
            <InventoryDashboard key={refreshKey} />
          ) : active === 'anomalies' ? (
            <AnomalyDetectionDashboard key={refreshKey} />
          ) : active === 'explainability' ? (
            <ExplainabilityDashboard key={refreshKey} />
          ) : active === 'reports' ? (
            <ReportsDashboard key={refreshKey} />
          ) : (
            <AnalyticsPage
              section={active}
              payload={payload}
              loading={loading}
              error={error}
            />
          )}

          <footer className="page-footer">
            <span>
              MarketMind AI · Retail Intelligence Platform
            </span>
            <span>Powered by FastAPI & React</span>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App
