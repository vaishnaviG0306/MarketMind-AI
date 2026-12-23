
import { useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle,
  TrendingUp,
  TrendingDown,
  Database,
  RefreshCw,
  Activity,
  ShieldCheck,
  Package,
  Store,
} from 'lucide-react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
} from 'recharts'
import api from '../services/api'
import './AnomalyDetectionDashboard.css'

const endpoints = {
  departments: '/anomalies/department-summary',
  stores: '/anomalies/store-summary',
  trends: '/anomalies/daily-trends?limit=30',
  spikes: '/anomalies/largest-spikes?limit=20',
  drops: '/anomalies/largest-drops?limit=20',
  products: '/anomalies/top-products?limit=20',
  validation: '/anomalies/validation',
}

const numberFormat = new Intl.NumberFormat('en-IN')

const formatNumber = (value) =>
  numberFormat.format(Number(value) || 0)

const formatDecimal = (value, digits = 2) =>
  Number(value || 0).toLocaleString('en-IN', {
    maximumFractionDigits: digits,
  })

const formatScore = (value) => {
  const number = Number(value)
  if (!Number.isFinite(number)) return '—'
  return number.toLocaleString('en-IN', {
    maximumFractionDigits: 2,
  })
}

function extractAnalyzedRecords(validationRows) {
  for (const row of validationRows) {
    const details = String(row.details || '')
    const match = details.match(/([\d,]+)\s+records/i)

    if (match) {
      return Number(match[1].replaceAll(',', ''))
    }
  }

  return null
}

function MetricCard({ icon: Icon, label, value, description, tone }) {
  return (
    <article className="anomaly-metric-card">
      <div className={`anomaly-metric-icon ${tone}`}>
        <Icon size={19} />
      </div>
      <div className="anomaly-metric-label">{label}</div>
      <div className="anomaly-metric-value">{value}</div>
      <div className="anomaly-metric-description">{description}</div>
    </article>
  )
}

function PanelHeading({ eyebrow, title, description, count }) {
  return (
    <div className="anomaly-panel-heading">
      <div>
        {eyebrow && <div className="anomaly-eyebrow">{eyebrow}</div>}
        <h3>{title}</h3>
        {description && <p>{description}</p>}
      </div>
      {count !== undefined && (
        <span className="anomaly-count">{count}</span>
      )}
    </div>
  )
}

function EmptyState({ message }) {
  return (
    <div className="anomaly-empty-state">
      <Activity size={22} />
      <span>{message}</span>
    </div>
  )
}

function SectionError({ message }) {
  return (
    <div className="anomaly-section-error">
      <AlertTriangle size={16} />
      <span>{message}</span>
    </div>
  )
}

function AnomalyTable({ rows, type }) {
  if (!rows.length) {
    return <EmptyState message="No records available for this section." />
  }

  return (
    <div className="anomaly-table-wrap">
      <table className="anomaly-table">
        <thead>
          <tr>
            <th>Product</th>
            <th>Department</th>
            <th>Store</th>
            <th>Date</th>
            <th>Units sold</th>
            <th>Baseline</th>
            <th>Demand difference</th>
            <th>Anomaly score</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={`${row.item_id}-${row.store_id}-${row.d}-${index}`}>
              <td className="anomaly-product-id">{row.item_id || '—'}</td>
              <td>{row.cat_id || row.dept_id || '—'}</td>
              <td>{row.store_id || '—'}</td>
              <td>{row.date || '—'}</td>
              <td>{formatNumber(row.units_sold)}</td>
              <td>{formatDecimal(row.baseline_mean)}</td>
              <td className={type === 'spike' ? 'anomaly-positive' : 'anomaly-negative'}>
                {formatDecimal(row.demand_difference)}
              </td>
              <td>{formatScore(row.anomaly_score)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function AnomalyDetectionDashboard() {
  const [data, setData] = useState({
    departments: [],
    stores: [],
    trends: [],
    spikes: [],
    drops: [],
    products: [],
    validation: [],
  })
  const [errors, setErrors] = useState({})
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let cancelled = false

    async function loadDashboard() {
      setLoading(true)

      const results = await Promise.allSettled(
        Object.entries(endpoints).map(async ([key, url]) => {
          const response = await api.get(url)
          return [key, response.data]
        })
      )

      if (cancelled) return

      const nextData = {}
      const nextErrors = {}

      results.forEach((result, index) => {
        const key = Object.keys(endpoints)[index]

        if (result.status === 'fulfilled') {
          const [responseKey, payload] = result.value
          nextData[responseKey] = Array.isArray(payload.data)
            ? payload.data
            : []
        } else {
          nextData[key] = []
          nextErrors[key] =
            result.reason?.response?.data?.detail ||
            result.reason?.message ||
            'Unable to load this section.'
        }
      })

      setData((previous) => ({ ...previous, ...nextData }))
      setErrors(nextErrors)
      setLoading(false)
    }

    loadDashboard()

    return () => {
      cancelled = true
    }
  }, [])

  const departmentTotals = useMemo(() => {
    return data.departments.reduce(
      (totals, row) => ({
        spikes: totals.spikes + Number(row.DEMAND_SPIKE || 0),
        drops: totals.drops + Number(row.DEMAND_DROP || 0),
        anomalies: totals.anomalies + Number(row.total_anomalies || 0),
      }),
      { spikes: 0, drops: 0, anomalies: 0 }
    )
  }, [data.departments])

  const validationSummary = useMemo(() => {
    return {
      passed: data.validation.filter(
        (row) => String(row.status).toUpperCase() === 'PASS'
      ).length,
      failed: data.validation.filter(
        (row) => String(row.status).toUpperCase() === 'FAIL'
      ).length,
    }
  }, [data.validation])

  const analyzedRecords = useMemo(
    () => extractAnalyzedRecords(data.validation),
    [data.validation]
  )

  const departmentChart = useMemo(
    () =>
      data.departments.map((row) => ({
        department: row.cat_id || 'Unknown',
        spikes: Number(row.DEMAND_SPIKE || 0),
        drops: Number(row.DEMAND_DROP || 0),
      })),
    [data.departments]
  )

  const storeChart = useMemo(
    () =>
      [...data.stores]
        .sort(
          (a, b) =>
            Number(b.total_anomalies || 0) -
            Number(a.total_anomalies || 0)
        )
        .map((row) => ({
          store: row.store_id || 'Unknown',
          spikes: Number(row.DEMAND_SPIKE || 0),
          drops: Number(row.DEMAND_DROP || 0),
          total: Number(row.total_anomalies || 0),
        })),
    [data.stores]
  )

  const trendChart = useMemo(
    () =>
      [...data.trends]
        .sort((a, b) => String(a.date).localeCompare(String(b.date)))
        .map((row) => ({
          ...row,
          date: row.date
            ? new Date(`${row.date}T00:00:00`).toLocaleDateString('en-IN', {
                day: '2-digit',
                month: 'short',
              })
            : '—',
          spikes: Number(row.DEMAND_SPIKE || 0),
          drops: Number(row.DEMAND_DROP || 0),
        })),
    [data.trends]
  )

  if (loading) {
    return (
      <div className="anomaly-state">
        <RefreshCw size={20} className="anomaly-spin" />
        Loading anomaly analytics...
      </div>
    )
  }

  if (
    Object.keys(errors).length === Object.keys(endpoints).length
  ) {
    return (
      <div className="anomaly-page">
        <SectionError message="All anomaly endpoints failed to load. Check the FastAPI backend and try refreshing the page." />
      </div>
    )
  }

  return (
    <div className="anomaly-page">
      <section className="anomaly-welcome">
        <div>
          <div className="anomaly-eyebrow">RETAIL OPERATIONS INTELLIGENCE</div>
          <h2>Anomaly Detection</h2>
          <p>
            Identify unusual demand patterns across departments, stores,
            products and historical sales dates.
          </p>
        </div>
        <div className="anomaly-connected">
          <span className="anomaly-connected-dot" />
          CONNECTED API
        </div>
      </section>

      {Object.keys(errors).length > 0 && (
        <div className="anomaly-partial-warning">
          <AlertTriangle size={16} />
          Some sections could not be loaded. Available analytics are still displayed.
        </div>
      )}

      <section className="anomaly-metrics-grid">
        <MetricCard
          icon={AlertTriangle}
          label="Total anomalies"
          value={formatNumber(departmentTotals.anomalies)}
          description="Detected product-store-day records"
          tone="violet"
        />
        <MetricCard
          icon={TrendingUp}
          label="Demand spikes"
          value={formatNumber(departmentTotals.spikes)}
          description="Unusually high demand observations"
          tone="orange"
        />
        <MetricCard
          icon={TrendingDown}
          label="Demand drops"
          value={formatNumber(departmentTotals.drops)}
          description="Unusually low demand observations"
          tone="blue"
        />
        <MetricCard
          icon={Database}
          label="Records analyzed"
          value={analyzedRecords === null ? '—' : formatNumber(analyzedRecords)}
          description="Historical demand records checked"
          tone="teal"
        />
      </section>

      <section className="anomaly-panel">
        <PanelHeading
          eyebrow="CATEGORY BREAKDOWN"
          title="Anomalies by department"
          description="Demand spikes and drops across product categories"
          count={`${data.departments.length} departments`}
        />
        {errors.departments ? (
          <SectionError message={errors.departments} />
        ) : departmentChart.length ? (
          <div className="anomaly-chart">
            <ResponsiveContainer width="100%" height={300}>
              <BarChart
                data={departmentChart}
                margin={{ top: 10, right: 20, left: 8, bottom: 8 }}
              >
                <CartesianGrid stroke="#263247" strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="department" tick={{ fill: '#aab6c8', fontSize: 12 }} />
                <YAxis tick={{ fill: '#aab6c8', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    background: '#151e2e',
                    border: '1px solid #334155',
                    borderRadius: 8,
                    color: '#fff',
                  }}
                />
                <Legend />
                <Bar dataKey="spikes" name="Demand spikes" fill="#f59e0b" radius={[5, 5, 0, 0]} />
                <Bar dataKey="drops" name="Demand drops" fill="#38bdf8" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <EmptyState message="No department anomaly data available." />
        )}
      </section>

      <section className="anomaly-two-column">
        <div className="anomaly-panel">
          <PanelHeading
            eyebrow="LOCATION ANALYSIS"
            title="Store-level anomalies"
            description="Stores ranked by total detected anomalies"
            count={`${data.stores.length} stores`}
          />
          {errors.stores ? (
            <SectionError message={errors.stores} />
          ) : storeChart.length ? (
            <div className="anomaly-chart">
              <ResponsiveContainer width="100%" height={330}>
                <BarChart
                  data={storeChart}
                  layout="vertical"
                  margin={{ top: 5, right: 22, left: 8, bottom: 5 }}
                >
                  <CartesianGrid stroke="#263247" strokeDasharray="3 3" horizontal={false} />
                  <XAxis type="number" tick={{ fill: '#aab6c8', fontSize: 10 }} />
                  <YAxis
                    type="category"
                    dataKey="store"
                    width={55}
                    tick={{ fill: '#aab6c8', fontSize: 11 }}
                  />
                  <Tooltip
                    contentStyle={{
                      background: '#151e2e',
                      border: '1px solid #334155',
                      borderRadius: 8,
                      color: '#fff',
                    }}
                  />
                  <Legend />
                  <Bar dataKey="spikes" name="Spikes" stackId="a" fill="#f59e0b" />
                  <Bar dataKey="drops" name="Drops" stackId="a" fill="#38bdf8" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState message="No store anomaly data available." />
          )}
        </div>

        <div className="anomaly-panel">
          <PanelHeading
            eyebrow="TIME SERIES"
            title="Daily anomaly trends"
            description="Daily spike and drop counts in the returned date window"
            count={`${data.trends.length} dates`}
          />
          {errors.trends ? (
            <SectionError message={errors.trends} />
          ) : trendChart.length ? (
            <div className="anomaly-chart">
              <ResponsiveContainer width="100%" height={330}>
                <LineChart
                  data={trendChart}
                  margin={{ top: 10, right: 15, left: 0, bottom: 5 }}
                >
                  <CartesianGrid stroke="#263247" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="date"
                    tick={{ fill: '#aab6c8', fontSize: 10 }}
                    minTickGap={18}
                  />
                  <YAxis tick={{ fill: '#aab6c8', fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{
                      background: '#151e2e',
                      border: '1px solid #334155',
                      borderRadius: 8,
                      color: '#fff',
                    }}
                  />
                  <Legend />
                  <Line
                    type="monotone"
                    dataKey="spikes"
                    name="Demand spikes"
                    stroke="#f59e0b"
                    strokeWidth={2}
                    dot={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="drops"
                    name="Demand drops"
                    stroke="#38bdf8"
                    strokeWidth={2}
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState message="No daily trend data available." />
          )}
          <p className="anomaly-chart-note">
            The trend chart uses the latest records returned by the API, not the full historical series.
          </p>
        </div>
      </section>

      <section className="anomaly-panel">
        <PanelHeading
          eyebrow="PRODUCT RISK"
          title="Top anomalous products"
          description="Products with the highest number of detected anomaly observations"
          count={`${data.products.length} products`}
        />
        {errors.products ? (
          <SectionError message={errors.products} />
        ) : data.products.length ? (
          <div className="anomaly-table-wrap">
            <table className="anomaly-table">
              <thead>
                <tr>
                  <th>Product</th>
                  <th>Department</th>
                  <th>Total anomalies</th>
                  <th>Spikes</th>
                  <th>Drops</th>
                  <th>Average score</th>
                  <th>Maximum score</th>
                </tr>
              </thead>
              <tbody>
                {data.products.map((row) => (
                  <tr key={row.item_id}>
                    <td className="anomaly-product-id">{row.item_id}</td>
                    <td>{row.cat_id || '—'}</td>
                    <td>{formatNumber(row.total_anomalies)}</td>
                    <td className="anomaly-positive">{formatNumber(row.spike_count)}</td>
                    <td className="anomaly-negative">{formatNumber(row.drop_count)}</td>
                    <td>{formatScore(row.avg_anomaly_score)}</td>
                    <td>{formatScore(row.max_anomaly_score)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState message="No anomalous product data available." />
        )}
      </section>

      <section className="anomaly-panel">
        <PanelHeading
          eyebrow="EXTREME OBSERVATIONS"
          title="Largest demand spikes"
          description="Highest positive anomaly scores returned by the backend"
          count={`${data.spikes.length} records`}
        />
        {errors.spikes ? (
          <SectionError message={errors.spikes} />
        ) : (
          <AnomalyTable rows={data.spikes} type="spike" />
        )}
      </section>

      <section className="anomaly-panel">
        <PanelHeading
          eyebrow="EXTREME OBSERVATIONS"
          title="Largest demand drops"
          description="Most negative anomaly scores returned by the backend"
          count={`${data.drops.length} records`}
        />
        {errors.drops ? (
          <SectionError message={errors.drops} />
        ) : (
          <AnomalyTable rows={data.drops} type="drop" />
        )}
      </section>

      <section className="anomaly-panel">
        <PanelHeading
          eyebrow="QUALITY ASSURANCE"
          title="Anomaly detection validation"
          description="Backend checks for dataset integrity and anomaly calculations"
          count={`${data.validation.length} checks`}
        />
        {errors.validation ? (
          <SectionError message={errors.validation} />
        ) : (
          <>
            <div className="anomaly-validation-summary">
              <div>
                <ShieldCheck size={18} />
                <strong>{formatNumber(validationSummary.passed)}</strong>
                <span>Passed</span>
              </div>
              <div>
                <AlertTriangle size={18} />
                <strong>{formatNumber(validationSummary.failed)}</strong>
                <span>Failed</span>
              </div>
              <div>
                <Package size={18} />
                <strong>{formatNumber(data.validation.length)}</strong>
                <span>Total checks</span>
              </div>
            </div>
            <div className="anomaly-validation-list">
              {data.validation.map((row, index) => {
                const passed = String(row.status).toUpperCase() === 'PASS'

                return (
                  <div className="anomaly-validation-row" key={`${row.check}-${index}`}>
                    <span className={passed ? 'anomaly-status-pass' : 'anomaly-status-fail'}>
                      {passed ? 'PASS' : row.status || 'UNKNOWN'}
                    </span>
                    <div>
                      <strong>{row.check || 'Validation check'}</strong>
                      {row.details && <p>{row.details}</p>}
                    </div>
                  </div>
                )
              })}
            </div>
          </>
        )}
      </section>

      <section className="anomaly-methodology">
        <div className="anomaly-method-icon">
          <Store size={21} />
        </div>
        <div>
          <div className="anomaly-eyebrow">DETECTION METHODOLOGY</div>
          <h3>How anomaly detection works</h3>
          <p>
            Each product-store series is compared against a rolling 28-day
            historical baseline. The baseline is shifted to exclude the
            current observation. A z-score at or above +3 is classified as
            a demand spike, while a z-score at or below −3 is classified as
            a demand drop.
          </p>
          <p>
            Observations without sufficient historical baseline data are
            classified separately. An anomaly indicates an unusual deviation
            from the historical baseline; it does not by itself establish
            the cause of the demand change.
          </p>
          <div className="anomaly-provenance">
            Data provenance: historical sales observations come from the
            Walmart M5 dataset. These are historical analytics, not live
            retailer transactions or real-time alerts.
          </div>
        </div>
      </section>
    </div>
  )
}

export default AnomalyDetectionDashboard
