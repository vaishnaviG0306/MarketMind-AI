
import { useEffect, useMemo, useState } from 'react'
import {
  Package,
  ShoppingCart,
  Repeat2,
  Layers3,
  RefreshCw,
  TrendingUp,
  Sparkles,
} from 'lucide-react'

import api from '../services/api'
import './ProductAnalyticsDashboard.css'

const extractRows = (response) =>
  response?.data?.data ??
  response?.data?.records ??
  response?.data ??
  []

const number = (value) => {
  const parsed = Number(value)
  return Number.isFinite(parsed) ? parsed : 0
}

const formatNumber = (value) =>
  number(value).toLocaleString('en-IN', {
    maximumFractionDigits: 0,
  })

const formatPercent = (value) =>
  `${(number(value) * 100).toFixed(1)}%`

const formatDecimal = (value) =>
  number(value).toFixed(2)

// Fetch all product analytics without updating React state.
async function fetchProductAnalyticsData() {
  const [
    topResponse,
    reorderResponse,
    departmentResponse,
    modelResponse,
    hybridResponse,
    associationResponse,
    priorResponse,
  ] = await Promise.all([
    api.get('/products/top-selling', { params: { limit: 20 } }),
    api.get('/products/most-reordered', { params: { limit: 20 } }),
    api.get('/products/department-top-products', { params: { limit: 50 } }),
    api.get('/products/recommendations/model-comparison'),
    api.get('/products/recommendations/hybrid', { params: { limit: 20 } }),
    api.get('/products/recommendations/association'),
    api.get('/products/recommendations/prior'),
  ])

  return {
    topProducts: extractRows(topResponse),
    reorderedProducts: extractRows(reorderResponse),
    departmentProducts: extractRows(departmentResponse),
    modelComparison: extractRows(modelResponse),
    hybridRecommendations: extractRows(hybridResponse),
    associationRecommendations: extractRows(associationResponse),
    priorRecommendations: extractRows(priorResponse),
  }
}

function MetricCard({ title, value, subtitle, icon: Icon }) {
  return (
    <div className="pa-metric-card">
      <div className="pa-metric-top">
        <span>{title}</span>
        <Icon size={19} />
      </div>
      <div className="pa-metric-value">{value}</div>
      <div className="pa-metric-subtitle">{subtitle}</div>
    </div>
  )
}

function DataTable({ columns, rows, emptyMessage = 'No records available.' }) {
  if (!rows?.length) {
    return <div className="pa-empty">{emptyMessage}</div>
  }

  return (
    <div className="pa-table-wrap">
      <table className="pa-table">
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column.key}>{column.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr
              key={`${row.product_id ?? row.product_name ?? row.input_product ?? 'row'}-${index}`}
            >
              {columns.map((column) => (
                <td key={column.key}>
                  {column.render
                    ? column.render(row[column.key], row)
                    : row[column.key] ?? '—'}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function DepartmentBarChart({ data }) {
  const maximum = Math.max(
    ...data.map((item) => number(item.purchases)),
    0
  )

  if (!data.length || maximum <= 0) {
    return (
      <div className="pa-empty">
        No department purchase totals available.
      </div>
    )
  }

  return (
    <div
      style={{
        width: '100%',
        display: 'flex',
        flexDirection: 'column',
        gap: '19px',
        padding: '12px 2px',
      }}
    >
      {data.map((item) => {
        const percentage = (number(item.purchases) / maximum) * 100

        return (
          <div
            key={item.department}
            style={{
              display: 'grid',
              gridTemplateColumns: '100px minmax(0, 1fr)',
              alignItems: 'center',
              gap: '12px',
            }}
          >
            <div
              style={{
                color: '#b7c6d8',
                fontSize: '11px',
                textTransform: 'capitalize',
                overflowWrap: 'anywhere',
              }}
            >
              {item.department}
            </div>

            <div style={{ minWidth: 0 }}>
              <div
                style={{
                  width: '100%',
                  height: '17px',
                  background: '#1c2c3e',
                  borderRadius: '5px',
                  overflow: 'hidden',
                }}
              >
                <div
                  style={{
                    width: `${percentage}%`,
                    minWidth: number(item.purchases) > 0 ? '4px' : '0',
                    height: '100%',
                    background: 'linear-gradient(90deg, #168f9a, #27c6c1)',
                    borderRadius: '5px',
                    transition: 'width 0.5s ease',
                  }}
                />
              </div>

              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  marginTop: '5px',
                  color: '#8294aa',
                  fontSize: '10px',
                  gap: '8px',
                }}
              >
                <span>{formatNumber(item.purchases)} purchases</span>
                <span>{percentage.toFixed(1)}%</span>
              </div>
            </div>
          </div>
        )
      })}
    </div>
  )
}

export default function ProductAnalyticsDashboard() {
  const [topProducts, setTopProducts] = useState([])
  const [reorderedProducts, setReorderedProducts] = useState([])
  const [departmentProducts, setDepartmentProducts] = useState([])
  const [modelComparison, setModelComparison] = useState([])
  const [hybridRecommendations, setHybridRecommendations] = useState([])
  const [associationRecommendations, setAssociationRecommendations] = useState([])
  const [priorRecommendations, setPriorRecommendations] = useState([])
  const [selectedProduct, setSelectedProduct] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  // Used by the Refresh button.
  const loadDashboard = async () => {
    try {
      const result = await fetchProductAnalyticsData()

      setTopProducts(result.topProducts)
      setReorderedProducts(result.reorderedProducts)
      setDepartmentProducts(result.departmentProducts)
      setModelComparison(result.modelComparison)
      setHybridRecommendations(result.hybridRecommendations)
      setAssociationRecommendations(result.associationRecommendations)
      setPriorRecommendations(result.priorRecommendations)
      setError('')
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        err.message ||
        'Unable to load Product Analytics.'
      )
    } finally {
      setLoading(false)
    }
  }

  // Initial loading: update state after asynchronous API requests resolve.
  useEffect(() => {
    let cancelled = false

    fetchProductAnalyticsData()
      .then((result) => {
        if (cancelled) return

        setTopProducts(result.topProducts)
        setReorderedProducts(result.reorderedProducts)
        setDepartmentProducts(result.departmentProducts)
        setModelComparison(result.modelComparison)
        setHybridRecommendations(result.hybridRecommendations)
        setAssociationRecommendations(result.associationRecommendations)
        setPriorRecommendations(result.priorRecommendations)
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err.response?.data?.detail ||
            err.message ||
            'Unable to load Product Analytics.'
          )
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false)
        }
      })

    return () => {
      cancelled = true
    }
  }, [])

  const handleRefresh = () => {
    setLoading(true)
    setError('')
    loadDashboard()
  }

  const totalPurchases = useMemo(
    () =>
      topProducts.reduce(
        (sum, item) => sum + number(item.total_purchases),
        0
      ),
    [topProducts]
  )

  const averageReorderRate = useMemo(() => {
    if (!topProducts.length) return 0

    const purchases = topProducts.reduce(
      (sum, item) => sum + number(item.total_purchases),
      0
    )

    const reorders = topProducts.reduce(
      (sum, item) => sum + number(item.reorder_count),
      0
    )

    return purchases ? reorders / purchases : 0
  }, [topProducts])

  const departmentChart = useMemo(() => {
    const totals = {}

    departmentProducts.forEach((item) => {
      const department = String(item.department || 'Unknown').trim()
      const purchases = number(item.purchase_count)

      if (!totals[department]) {
        totals[department] = 0
      }

      totals[department] += purchases
    })

    return Object.entries(totals)
      .map(([department, purchases]) => ({
        department,
        purchases,
      }))
      .sort((a, b) => b.purchases - a.purchases)
      .slice(0, 10)
  }, [departmentProducts])

  const availableProducts = useMemo(() => {
    const names = new Set()

    ;[
      ...topProducts.map((item) => item.product_name),
      ...hybridRecommendations.map((item) => item.input_product),
      ...associationRecommendations.map((item) => item.input_product),
      ...priorRecommendations.map((item) => item.input_product),
    ]
      .filter(Boolean)
      .forEach((name) => names.add(name))

    return [...names].sort()
  }, [
    topProducts,
    hybridRecommendations,
    associationRecommendations,
    priorRecommendations,
  ])

  const filteredHybrid = useMemo(
    () =>
      selectedProduct
        ? hybridRecommendations.filter(
            (item) => item.input_product === selectedProduct
          )
        : hybridRecommendations,
    [hybridRecommendations, selectedProduct]
  )

  const filteredAssociation = useMemo(
    () =>
      selectedProduct
        ? associationRecommendations.filter(
            (item) => item.input_product === selectedProduct
          )
        : associationRecommendations,
    [associationRecommendations, selectedProduct]
  )

  const filteredPrior = useMemo(
    () =>
      selectedProduct
        ? priorRecommendations.filter(
            (item) => item.input_product === selectedProduct
          )
        : priorRecommendations,
    [priorRecommendations, selectedProduct]
  )

  if (loading) {
    return (
      <div className="pa-loading">
        <RefreshCw className="pa-spin" size={24} />
        <span>Loading Product Analytics...</span>
      </div>
    )
  }

  if (error) {
    return (
      <div className="pa-error">
        <h3>Product Analytics could not be loaded</h3>
        <p>{error}</p>
        <button onClick={handleRefresh}>
          <RefreshCw size={16} /> Retry
        </button>
      </div>
    )
  }

  return (
    <div className="product-analytics">
      <div className="pa-page-header">
        <div>
          <div className="pa-eyebrow">MARKETMIND AI / ANALYTICS</div>
          <h1>Product Analytics</h1>
          <p>
            Product performance, reorder patterns, department trends and
            intelligent product recommendations.
          </p>
        </div>

        <button className="pa-refresh-button" onClick={handleRefresh}>
          <RefreshCw size={16} /> Refresh
        </button>
      </div>

      <section className="pa-metrics-grid">
        <MetricCard
          title="Products in Top 20"
          value={formatNumber(topProducts.length)}
          subtitle="Products in the top-selling report"
          icon={Package}
        />

        <MetricCard
          title="Purchases in Top 20"
          value={formatNumber(totalPurchases)}
          subtitle="Combined purchases of displayed products"
          icon={ShoppingCart}
        />

        <MetricCard
          title="Weighted Reorder Rate"
          value={formatPercent(averageReorderRate)}
          subtitle="Across the displayed top-selling products"
          icon={Repeat2}
        />

        <MetricCard
          title="Departments Represented"
          value={formatNumber(departmentChart.length)}
          subtitle="Departments in the top-product report"
          icon={Layers3}
        />
      </section>

      <section className="pa-panel">
        <div className="pa-section-heading">
          <div>
            <h2><TrendingUp size={19} /> Top Selling Products</h2>
            <p>Products ranked by total purchase volume.</p>
          </div>
        </div>

        <DataTable
          columns={[
            { key: 'product_name', label: 'Product' },
            { key: 'department', label: 'Department' },
            {
              key: 'total_purchases',
              label: 'Purchases',
              render: (value) => formatNumber(value),
            },
            {
              key: 'unique_customers',
              label: 'Customers',
              render: (value) => formatNumber(value),
            },
            {
              key: 'reorder_rate',
              label: 'Reorder Rate',
              render: (value) => formatPercent(value),
            },
          ]}
          rows={topProducts}
        />
      </section>

      <section className="pa-two-column">
        <div className="pa-panel">
          <div className="pa-section-heading">
            <div>
              <h2><Repeat2 size={19} /> Most Reordered Products</h2>
              <p>Products with high observed reorder rates.</p>
            </div>
          </div>

          <DataTable
            columns={[
              { key: 'product_name', label: 'Product' },
              {
                key: 'purchase_count',
                label: 'Purchases',
                render: (value) => formatNumber(value),
              },
              {
                key: 'reorder_rate',
                label: 'Reorder Rate',
                render: (value) => formatPercent(value),
              },
            ]}
            rows={reorderedProducts.slice(0, 10)}
          />
        </div>

        <div className="pa-panel">
          <div className="pa-section-heading">
            <div>
              <h2><Layers3 size={19} /> Department Trends</h2>
              <p>
                Purchases represented by the listed top products, grouped by
                department.
              </p>
            </div>
          </div>

          <div
            className="pa-chart"
            style={{
              height: 'auto',
              minHeight: '310px',
              padding: '8px 0',
            }}
          >
            <DepartmentBarChart data={departmentChart} />
          </div>

          <p className="pa-note">
            Bar lengths are relative to the department with the highest
            purchase total in this report.
          </p>
        </div>
      </section>

      <section className="pa-panel">
        <div className="pa-section-heading">
          <div>
            <h2><Sparkles size={19} /> Recommendation Model Comparison</h2>
            <p>Offline evaluation metrics from the recommendation experiment.</p>
          </div>
        </div>

        <DataTable
          columns={[
            { key: 'method', label: 'Recommendation Model' },
            {
              key: 'precision_at_5',
              label: 'Precision @ 5',
              render: (value) => formatPercent(value),
            },
            {
              key: 'recall_at_5',
              label: 'Recall @ 5',
              render: (value) => formatPercent(value),
            },
            {
              key: 'recommendation_coverage',
              label: 'Coverage',
              render: (value) => formatPercent(value),
            },
          ]}
          rows={modelComparison}
        />
      </section>

      <section className="pa-panel">
        <div className="pa-section-heading">
          <div>
            <h2><Sparkles size={19} /> Product Recommendations</h2>
            <p>
              Compare hybrid, association-based and prior recommendation
              results.
            </p>
          </div>
        </div>

        <div className="pa-filter">
          <label htmlFor="pa-product-select">Filter by input product</label>

          <select
            id="pa-product-select"
            value={selectedProduct}
            onChange={(event) => setSelectedProduct(event.target.value)}
          >
            <option value="">All available products</option>
            {availableProducts.map((product) => (
              <option key={product} value={product}>
                {product}
              </option>
            ))}
          </select>

          {selectedProduct && (
            <button onClick={() => setSelectedProduct('')}>
              Clear filter
            </button>
          )}
        </div>

        <div className="pa-recommendation-grid">
          <div className="pa-recommendation-card">
            <h3>Hybrid Recommendations</h3>
            <p>Combined recommendation score.</p>

            <DataTable
              columns={[
                { key: 'input_product', label: 'Input' },
                { key: 'recommended_product', label: 'Recommended' },
                { key: 'recommendation_rank', label: 'Rank' },
                {
                  key: 'hybrid_score',
                  label: 'Score',
                  render: (value) => formatDecimal(value),
                },
              ]}
              rows={filteredHybrid.slice(0, 10)}
            />
          </div>

          <div className="pa-recommendation-card">
            <h3>Association Recommendations</h3>
            <p>Products associated in the same order.</p>

            <DataTable
              columns={[
                { key: 'input_product', label: 'Input' },
                { key: 'recommended_product', label: 'Recommended' },
                {
                  key: 'pair_order_count',
                  label: 'Orders',
                  render: (value) => formatNumber(value),
                },
                {
                  key: 'lift',
                  label: 'Lift',
                  render: (value) => formatDecimal(value),
                },
              ]}
              rows={filteredAssociation.slice(0, 10)}
            />
          </div>

          <div className="pa-recommendation-card">
            <h3>Prior Recommendations</h3>
            <p>Recommendations from the prior-product model.</p>

            <DataTable
              columns={[
                { key: 'input_product', label: 'Input' },
                { key: 'recommended_product', label: 'Recommended' },
                {
                  key: 'pair_order_count',
                  label: 'Orders',
                  render: (value) => formatNumber(value),
                },
                {
                  key: 'lift',
                  label: 'Lift',
                  render: (value) => formatDecimal(value),
                },
              ]}
              rows={filteredPrior.slice(0, 10)}
            />
          </div>
        </div>

        <p className="pa-note">
          Product filters apply to the recommendation records currently
          returned by the API. The department chart aggregates the listed top
          products, not all purchases in each department.
        </p>
      </section>
    </div>
  )
}
