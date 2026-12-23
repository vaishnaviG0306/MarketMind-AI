
import { useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle,
  Boxes,
  CheckCircle2,
  PackageCheck,
  RefreshCw,
  Truck,
} from 'lucide-react'

import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import api from '../services/api'
import './InventoryDashboard.css'

const numberFormat = new Intl.NumberFormat('en-IN')

const formatNumber = (value) =>
  numberFormat.format(Number(value) || 0)

const formatDecimal = (value) =>
  Number(value || 0).toFixed(2)

// Fetch inventory data without updating React state.
async function fetchInventoryData() {
  const [departmentResponse, storeResponse, validationResponse] =
    await Promise.all([
      api.get('/inventory/department-summary'),
      api.get('/inventory/store-summary'),
      api.get('/inventory/validation'),
    ])

  return {
    departments: departmentResponse.data?.data || [],
    stores: storeResponse.data?.data || [],
    validation: validationResponse.data || null,
  }
}

function MetricCard({ label, value, description, icon: Icon, tone }) {
  return (
    <article className="inventory-metric-card">
      <div className="inventory-metric-top">
        <span>{label}</span>
        <div className={`inventory-metric-icon ${tone}`}>
          <Icon size={19} />
        </div>
      </div>

      <div className="inventory-metric-value">{value}</div>
      <p>{description}</p>
    </article>
  )
}

function ChartPanel({ title, subtitle, children, className = '' }) {
  return (
    <section className={`inventory-panel ${className}`}>
      <div className="inventory-panel-heading">
        <div>
          <h3>{title}</h3>
          <p>{subtitle}</p>
        </div>
      </div>
      {children}
    </section>
  )
}

function EmptyChart() {
  return (
    <div className="inventory-empty">
      No data available for this chart.
    </div>
  )
}

function InventoryDashboard() {
  const [departments, setDepartments] = useState([])
  const [stores, setStores] = useState([])
  const [validation, setValidation] = useState(null)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState('')

  // Used by the Refresh and Retry buttons.
  const loadInventory = async () => {
    try {
      const result = await fetchInventoryData()

      setDepartments(result.departments)
      setStores(result.stores)
      setValidation(result.validation)
      setError('')
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        err.message ||
        'Unable to load inventory analytics.'
      )
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }

  // Initial loading with asynchronous state updates and cleanup.
  useEffect(() => {
    let cancelled = false

    fetchInventoryData()
      .then((result) => {
        if (cancelled) return

        setDepartments(result.departments)
        setStores(result.stores)
        setValidation(result.validation)
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err.response?.data?.detail ||
            err.message ||
            'Unable to load inventory analytics.'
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
    setRefreshing(true)
    setError('')
    loadInventory()
  }

  const totals = useMemo(() => {
    return departments.reduce(
      (result, row) => ({
        records: result.records + Number(row.product_store_records || 0),
        reorderRecords:
          result.reorderRecords + Number(row.reorder_records || 0),
        reorderUnits:
          result.reorderUnits + Number(row.total_reorder_units || 0),
        highRisk:
          result.highRisk + Number(row.high_stockout_records || 0),
        mediumRisk:
          result.mediumRisk + Number(row.medium_stockout_records || 0),
      }),
      {
        records: 0,
        reorderRecords: 0,
        reorderUnits: 0,
        highRisk: 0,
        mediumRisk: 0,
      }
    )
  }, [departments])

  const departmentChart = useMemo(
    () =>
      departments.map((row) => ({
        department:
          row.cat_id || row.department || row.category || 'Unknown',
        reorderUnits: Number(row.total_reorder_units || 0),
      })),
    [departments]
  )

  const riskChart = useMemo(
    () =>
      departments.map((row) => ({
        department:
          row.cat_id || row.department || row.category || 'Unknown',
        highRisk: Number(row.high_stockout_records || 0),
        mediumRisk: Number(row.medium_stockout_records || 0),
      })),
    [departments]
  )

  const stockChart = useMemo(
    () =>
      departments.map((row) => ({
        department:
          row.cat_id || row.department || row.category || 'Unknown',
        currentStock: Number(row.avg_current_stock || 0),
        reorderPoint: Number(row.avg_reorder_point || 0),
      })),
    [departments]
  )

  const storeChart = useMemo(
    () =>
      [...stores]
        .map((row) => ({
          store: row.store_id || row.store || row.id || 'Unknown',
          reorderUnits: Number(row.total_reorder_units || 0),
        }))
        .sort((a, b) => b.reorderUnits - a.reorderUnits),
    [stores]
  )

  const validationRows = validation?.data || []

  if (loading) {
    return (
      <div className="inventory-loading">
        <RefreshCw size={22} className="inventory-spin" />
        <span>Loading inventory intelligence...</span>
      </div>
    )
  }

  return (
    <main className="inventory-dashboard">
      <header className="inventory-page-header">
        <div>
          <div className="inventory-eyebrow">OPERATIONS INTELLIGENCE</div>
          <h2>Inventory Optimization</h2>
          <p>
            Stock health, replenishment requirements and store-level inventory
            analysis.
          </p>
        </div>

        <button
          className="inventory-refresh-button"
          onClick={handleRefresh}
          disabled={refreshing}
        >
          <RefreshCw
            size={16}
            className={refreshing ? 'inventory-spin' : ''}
          />
          {refreshing ? 'Refreshing...' : 'Refresh data'}
        </button>
      </header>

      {error && (
        <div className="inventory-error" role="alert">
          <AlertTriangle size={18} />
          <span>{error}</span>
          <button onClick={handleRefresh} disabled={refreshing}>
            Retry
          </button>
        </div>
      )}

      <section className="inventory-metrics-grid">
        <MetricCard
          label="Product-store records"
          value={formatNumber(totals.records)}
          description="Inventory analysis records"
          icon={Boxes}
          tone="blue"
        />

        <MetricCard
          label="Records requiring reorder"
          value={formatNumber(totals.reorderRecords)}
          description="Records flagged for replenishment"
          icon={PackageCheck}
          tone="purple"
        />

        <MetricCard
          label="Total reorder units"
          value={formatNumber(totals.reorderUnits)}
          description="Calculated replenishment quantity"
          icon={Truck}
          tone="cyan"
        />

        <MetricCard
          label="High stockout risk"
          value={formatNumber(totals.highRisk)}
          description="High-risk product-store records"
          icon={AlertTriangle}
          tone="red"
        />
      </section>

      <section className="inventory-chart-grid">
        <ChartPanel
          title="Replenishment by department"
          subtitle="Total calculated reorder units"
        >
          {departmentChart.length ? (
            <ResponsiveContainer width="100%" height={280}>
              <BarChart
                data={departmentChart}
                margin={{ top: 12, right: 12, left: 8, bottom: 5 }}
              >
                <CartesianGrid stroke="#263449" strokeDasharray="3 3" />
                <XAxis
                  dataKey="department"
                  stroke="#8190a5"
                  tick={{ fontSize: 11 }}
                />
                <YAxis
                  stroke="#8190a5"
                  tick={{ fontSize: 10 }}
                  tickFormatter={formatNumber}
                />
                <Tooltip
                  contentStyle={{
                    background: '#111e2c',
                    border: '1px solid #2b4058',
                    borderRadius: 8,
                    color: '#e5eaf3',
                  }}
                  formatter={(value) => [
                    formatNumber(value),
                    'Reorder units',
                  ]}
                />
                <Bar
                  dataKey="reorderUnits"
                  name="Reorder units"
                  fill="#38bdf8"
                  radius={[5, 5, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <EmptyChart />
          )}
        </ChartPanel>

        <ChartPanel
          title="Stockout risk by department"
          subtitle="High and medium risk record counts"
        >
          {riskChart.length ? (
            <ResponsiveContainer width="100%" height={280}>
              <BarChart
                data={riskChart}
                margin={{ top: 12, right: 12, left: 8, bottom: 5 }}
              >
                <CartesianGrid stroke="#263449" strokeDasharray="3 3" />
                <XAxis
                  dataKey="department"
                  stroke="#8190a5"
                  tick={{ fontSize: 11 }}
                />
                <YAxis stroke="#8190a5" tick={{ fontSize: 10 }} />
                <Tooltip
                  contentStyle={{
                    background: '#111e2c',
                    border: '1px solid #2b4058',
                    borderRadius: 8,
                    color: '#e5eaf3',
                  }}
                />
                <Legend />
                <Bar
                  dataKey="highRisk"
                  name="High risk"
                  fill="#fb7185"
                  radius={[4, 4, 0, 0]}
                />
                <Bar
                  dataKey="mediumRisk"
                  name="Medium risk"
                  fill="#fbbf24"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <EmptyChart />
          )}
        </ChartPanel>

        <ChartPanel
          title="Current stock vs reorder point"
          subtitle="Average units per product-store record"
        >
          {stockChart.length ? (
            <ResponsiveContainer width="100%" height={280}>
              <BarChart
                data={stockChart}
                margin={{ top: 12, right: 12, left: 8, bottom: 5 }}
              >
                <CartesianGrid stroke="#263449" strokeDasharray="3 3" />
                <XAxis
                  dataKey="department"
                  stroke="#8190a5"
                  tick={{ fontSize: 11 }}
                />
                <YAxis stroke="#8190a5" tick={{ fontSize: 10 }} />
                <Tooltip
                  contentStyle={{
                    background: '#111e2c',
                    border: '1px solid #2b4058',
                    borderRadius: 8,
                    color: '#e5eaf3',
                  }}
                  formatter={(value) => [formatDecimal(value), '']}
                />
                <Legend />
                <Bar
                  dataKey="currentStock"
                  name="Current stock"
                  fill="#38bdf8"
                  radius={[4, 4, 0, 0]}
                />
                <Bar
                  dataKey="reorderPoint"
                  name="Reorder point"
                  fill="#a78bfa"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <EmptyChart />
          )}
        </ChartPanel>

        <ChartPanel
          title="Store-level replenishment"
          subtitle="Reorder units across the ten stores"
        >
          {storeChart.length ? (
            <ResponsiveContainer width="100%" height={280}>
              <BarChart
                data={storeChart}
                layout="vertical"
                margin={{ top: 5, right: 20, left: 10, bottom: 5 }}
              >
                <CartesianGrid stroke="#263449" strokeDasharray="3 3" />
                <XAxis
                  type="number"
                  stroke="#8190a5"
                  tick={{ fontSize: 10 }}
                  tickFormatter={formatNumber}
                />
                <YAxis
                  type="category"
                  dataKey="store"
                  stroke="#8190a5"
                  tick={{ fontSize: 11 }}
                  width={55}
                />
                <Tooltip
                  contentStyle={{
                    background: '#111e2c',
                    border: '1px solid #2b4058',
                    borderRadius: 8,
                    color: '#e5eaf3',
                  }}
                  formatter={(value) => [
                    formatNumber(value),
                    'Reorder units',
                  ]}
                />
                <Bar
                  dataKey="reorderUnits"
                  name="Reorder units"
                  fill="#2dd4bf"
                  radius={[0, 5, 5, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <EmptyChart />
          )}
        </ChartPanel>
      </section>

      <section className="inventory-bottom-grid">
        <ChartPanel
          title="Department inventory summary"
          subtitle="Demand, stock levels and replenishment metrics"
          className="inventory-table-panel"
        >
          {departments.length ? (
            <div className="inventory-table-wrapper">
              <table className="inventory-table">
                <thead>
                  <tr>
                    <th>Department</th>
                    <th>Records</th>
                    <th>Avg. demand</th>
                    <th>Avg. stock</th>
                    <th>Avg. reorder point</th>
                    <th>Reorder units</th>
                  </tr>
                </thead>
                <tbody>
                  {departments.map((row) => (
                    <tr
                      key={
                        row.cat_id ||
                        row.department ||
                        row.category ||
                        'unknown'
                      }
                    >
                      <td>
                        {row.cat_id ||
                          row.department ||
                          row.category ||
                          'Unknown'}
                      </td>
                      <td>{formatNumber(row.product_store_records)}</td>
                      <td>{formatDecimal(row.avg_daily_demand)}</td>
                      <td>{formatDecimal(row.avg_current_stock)}</td>
                      <td>{formatDecimal(row.avg_reorder_point)}</td>
                      <td className="inventory-table-highlight">
                        {formatNumber(row.total_reorder_units)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <EmptyChart />
          )}
        </ChartPanel>

        <section className="inventory-panel inventory-validation-panel">
          <div className="inventory-panel-heading">
            <div>
              <h3>Data validation</h3>
              <p>Inventory calculation and provenance checks</p>
            </div>
            <CheckCircle2
              size={21}
              className="inventory-validation-icon"
            />
          </div>

          <div className="inventory-validation-summary">
            <div>
              <strong>{formatNumber(validation?.passed)}</strong>
              <span>Passed</span>
            </div>
            <div>
              <strong>{formatNumber(validation?.failed)}</strong>
              <span>Failed</span>
            </div>
            <div>
              <strong>{formatNumber(validation?.total_checks)}</strong>
              <span>Total checks</span>
            </div>
          </div>

          <div className="inventory-validation-list">
            {validationRows.length ? (
              validationRows.map((item, index) => {
                const label =
                  item.check ||
                  item.name ||
                  item.validation ||
                  item.description ||
                  `Validation check ${index + 1}`

                const passed =
                  item.passed === true ||
                  String(item.status || '').toLowerCase() === 'passed'

                return (
                  <div className="inventory-validation-row" key={index}>
                    <CheckCircle2
                      size={15}
                      className={
                        passed
                          ? 'validation-pass'
                          : 'validation-neutral'
                      }
                    />
                    <span>{label}</span>
                  </div>
                )
              })
            ) : (
              <p className="inventory-validation-empty">
                No validation details returned by the API.
              </p>
            )}
          </div>
        </section>
      </section>

      <section className="inventory-methodology">
        <div className="inventory-methodology-icon">
          <AlertTriangle size={18} />
        </div>
        <div>
          <h3>How inventory optimization works</h3>
          <p>
            Historical demand is used to estimate lead-time demand and safety
            stock. These values determine the reorder point, stockout risk,
            target stock and suggested reorder quantity.
          </p>
          <p>
            <strong>Data provenance:</strong> Demand history comes from the
            Walmart M5 dataset. Current stock, supplier lead time and minimum
            order quantities are synthetic scenario inputs, not live retailer
            inventory data.
          </p>
        </div>
      </section>
    </main>
  )
}

export default InventoryDashboard
