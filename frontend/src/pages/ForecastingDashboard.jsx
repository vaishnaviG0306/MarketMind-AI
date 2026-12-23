
import { useEffect, useMemo, useState } from 'react'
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
import { Activity, Target, TrendingDown, Layers3 } from 'lucide-react'
import api from '../services/api'
import './ForecastingDashboard.css'

const HORIZONS = [7, 14, 28]
const MODEL_COLORS = {
  'Moving Average': '#38bdf8',
  'Seasonal Naive': '#a78bfa',
  'Random Forest V2': '#fbbf24',
  XGBoost: '#34d399',
}

const number = (value, digits = 2) =>
  Number.isFinite(Number(value))
    ? Number(value).toLocaleString('en-US', {
        maximumFractionDigits: digits,
      })
    : '—'

const compact = (value) =>
  Number(value).toLocaleString('en-US', {
    notation: 'compact',
    maximumFractionDigits: 1,
  })

function StatCard({ title, value, subtitle, icon: Icon }) {
  return (
    <div className="forecast-stat">
      <div className="forecast-stat-top">
        <span>{title}</span>
        <Icon size={19} />
      </div>
      <strong>{value}</strong>
      <small>{subtitle}</small>
    </div>
  )
}

function ChartTooltip({ active, payload, label, suffix = '' }) {
  if (!active || !payload?.length) return null

  return (
    <div className="forecast-tooltip">
      <strong>{label}</strong>
      {payload.map((item) => (
        <div key={item.dataKey} className="forecast-tooltip-row">
          <span style={{ color: item.color }}>{item.name}</span>
          <b>{number(item.value)}{suffix}</b>
        </div>
      ))}
    </div>
  )
}

function ForecastingDashboard() {
  const [overall, setOverall] = useState([])
  const [segments, setSegments] = useState([])
  const [horizon, setHorizon] = useState(7)
  const [model, setModel] = useState('All models')
  const [segmentType, setSegmentType] = useState('CATEGORY')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false

    async function loadForecasting() {
      setLoading(true)
      setError('')

      try {
        const [overallResponse, segmentResponse] = await Promise.all([
          api.get('/forecasting/', { params: { limit: 100 } }),
          api.get('/forecasting/segments', { params: { limit: 100 } }),
        ])

        if (!cancelled) {
          setOverall(overallResponse.data?.data || [])
          setSegments(segmentResponse.data?.data || [])
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err.response?.data?.detail ||
            'Unable to load forecasting analytics. Check the backend connection.'
          )
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    }

    loadForecasting()

    return () => {
      cancelled = true
    }
  }, [])

  const models = useMemo(
    () => [...new Set(overall.map((row) => row.model))],
    [overall]
  )

  const overallForHorizon = useMemo(
    () => overall.filter((row) => Number(row.horizon_days) === horizon),
    [overall, horizon]
  )

  const bestModel = useMemo(() => {
    if (!overallForHorizon.length) return null
    return [...overallForHorizon].sort(
      (a, b) => Number(a.wape) - Number(b.wape)
    )[0]
  }, [overallForHorizon])

  const averageWape = useMemo(() => {
    if (!overallForHorizon.length) return null
    return overallForHorizon.reduce(
      (sum, row) => sum + Number(row.wape), 0
    ) / overallForHorizon.length
  }, [overallForHorizon])

  const overallChart = useMemo(() => {
    return HORIZONS.map((days) => {
      const point = { horizon: `${days} days` }

      overall
        .filter((row) => Number(row.horizon_days) === days)
        .forEach((row) => {
          point[row.model] = Number(row.wape)
        })

      return point
    })
  }, [overall])

  const salesChart = useMemo(() => {
    return overallForHorizon.map((row) => ({
      model: row.model,
      actual: Number(row.actual_sales),
      forecast: Number(row.forecast_sales),
    }))
  }, [overallForHorizon])

  const filteredSegments = useMemo(() => {
    return segments.filter((row) => {
      const matchesHorizon = Number(row.horizon_days) === horizon
      const matchesType = row.segment_type === segmentType
      const matchesModel = model === 'All models' || row.model === model

      return matchesHorizon && matchesType && matchesModel
    })
  }, [segments, horizon, segmentType, model])

  const segmentChart = useMemo(() => {
    return filteredSegments
      .filter((row) => Number.isFinite(Number(row.wape)))
      .sort((a, b) => Number(a.wape) - Number(b.wape))
      .map((row) => ({
        segment: row.segment,
        wape: Number(row.wape),
        mae: Number(row.mae),
        rmse: Number(row.rmse),
      }))
  }, [filteredSegments])

  if (loading) {
    return <div className="forecast-state">Loading demand forecasting dashboard...</div>
  }

  if (error) {
    return <div className="forecast-error">{error}</div>
  }

  return (
    <div className="forecast-page">
      <div className="welcome-section">
        <div>
          <div className="eyebrow">PREDICTIVE ANALYTICS</div>
          <h2>Demand Forecasting</h2>
          <p>
            Compare forecasting models, evaluate prediction errors, and
            explore demand performance across product categories and stores.
          </p>
        </div>
        <span className="panel-tag">FIXED-ORIGIN EVALUATION</span>
      </div>

      <div className="forecast-filter-bar">
        <div className="forecast-filter">
          <label htmlFor="forecast-horizon">Forecast horizon</label>
          <select
            id="forecast-horizon"
            value={horizon}
            onChange={(event) => setHorizon(Number(event.target.value))}
          >
            {HORIZONS.map((days) => (
              <option key={days} value={days}>{days} days</option>
            ))}
          </select>
        </div>
        <div className="forecast-filter">
          <label htmlFor="forecast-model">Segment model</label>
          <select
            id="forecast-model"
            value={model}
            onChange={(event) => setModel(event.target.value)}
          >
            <option>All models</option>
            {models.map((name) => (
              <option key={name}>{name}</option>
            ))}
          </select>
        </div>
      </div>

      <div className="forecast-stats-grid">
        <StatCard
          title="Best overall model"
          value={bestModel?.model || '—'}
          subtitle={`At ${horizon}-day horizon`}
          icon={Target}
        />
        <StatCard
          title="Best overall WAPE"
          value={bestModel ? `${number(bestModel.wape)}%` : '—'}
          subtitle="Lower WAPE indicates lower error"
          icon={TrendingDown}
        />
        <StatCard
          title="Average model WAPE"
          value={averageWape !== null ? `${number(averageWape)}%` : '—'}
          subtitle="Mean across available models"
          icon={Activity}
        />
        <StatCard
          title="Segment records"
          value={filteredSegments.length.toLocaleString('en-US')}
          subtitle={`${segmentType.toLowerCase()} results for selected filters`}
          icon={Layers3}
        />
      </div>

      <section className="panel forecast-panel">
        <div className="panel-heading">
          <div>
            <h3>Overall model comparison</h3>
            <p>Weighted absolute percentage error by forecast horizon</p>
          </div>
          <span className="panel-tag">WAPE · LOWER IS BETTER</span>
        </div>

        <div className="forecast-chart">
          <ResponsiveContainer width="100%" height={320}>
            <LineChart data={overallChart} margin={{ top: 10, right: 15, left: 5, bottom: 5 }}>
              <CartesianGrid stroke="#263247" strokeDasharray="3 3" />
              <XAxis dataKey="horizon" tick={{ fill: '#9ca9bd', fontSize: 12 }} />
              <YAxis
                tick={{ fill: '#9ca9bd', fontSize: 11 }}
                tickFormatter={(value) => `${value}%`}
              />
              <Tooltip content={<ChartTooltip suffix="%" />} />
              <Legend />
              {models.map((name) => (
                <Line
                  key={name}
                  type="monotone"
                  dataKey={name}
                  name={name}
                  stroke={MODEL_COLORS[name] || '#38bdf8'}
                  strokeWidth={2.5}
                  connectNulls
                  activeDot={{ r: 5 }}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>

      <div className="forecast-two-column">
        <section className="panel forecast-panel">
          <div className="panel-heading">
            <div>
              <h3>Actual vs forecast sales</h3>
              <p>{horizon}-day evaluation horizon · units</p>
            </div>
          </div>
          <div className="forecast-chart">
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={salesChart} margin={{ top: 10, right: 10, left: 0, bottom: 35 }}>
                <CartesianGrid stroke="#263247" strokeDasharray="3 3" />
                <XAxis
                  dataKey="model"
                  tick={{ fill: '#9ca9bd', fontSize: 10 }}
                  angle={-18}
                  textAnchor="end"
                  interval={0}
                />
                <YAxis tick={{ fill: '#9ca9bd', fontSize: 11 }} tickFormatter={compact} />
                <Tooltip content={<ChartTooltip />} />
                <Legend />
                <Bar dataKey="actual" name="Actual sales" fill="#64748b" radius={[4, 4, 0, 0]} />
                <Bar dataKey="forecast" name="Forecast sales" fill="#38bdf8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel forecast-panel">
          <div className="panel-heading">
            <div>
              <h3>Model evaluation metrics</h3>
              <p>Overall performance at {horizon} days</p>
            </div>
          </div>
          <div className="table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>WAPE</th>
                  <th>MAE</th>
                  <th>RMSE</th>
                  <th>Rank</th>
                </tr>
              </thead>
              <tbody>
                {overallForHorizon.map((row) => (
                  <tr key={row.model}>
                    <td>{row.model}</td>
                    <td>{number(row.wape)}%</td>
                    <td>{number(row.mae)}</td>
                    <td>{number(row.rmse)}</td>
                    <td>{row.wape_rank}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      <section className="panel forecast-panel">
        <div className="panel-heading forecast-segment-heading">
          <div>
            <h3>Category and store performance</h3>
            <p>
              Segment-level WAPE, MAE, and RMSE using the selected horizon
              and model filter.
            </p>
          </div>
          <div className="forecast-segment-tabs">
            <button
              className={segmentType === 'CATEGORY' ? 'selected' : ''}
              onClick={() => setSegmentType('CATEGORY')}
            >
              Categories
            </button>
            <button
              className={segmentType === 'STORE' ? 'selected' : ''}
              onClick={() => setSegmentType('STORE')}
            >
              Stores
            </button>
          </div>
        </div>

        {segmentChart.length > 0 ? (
          <div className="forecast-chart">
            <ResponsiveContainer width="100%" height={Math.max(280, segmentChart.length * 34)}>
              <BarChart
                data={segmentChart}
                layout="vertical"
                margin={{ top: 5, right: 25, left: 25, bottom: 5 }}
              >
                <CartesianGrid stroke="#263247" strokeDasharray="3 3" />
                <XAxis
                  type="number"
                  tick={{ fill: '#9ca9bd', fontSize: 11 }}
                  tickFormatter={(value) => `${value}%`}
                />
                <YAxis
                  type="category"
                  dataKey="segment"
                  tick={{ fill: '#cbd5e1', fontSize: 11 }}
                  width={85}
                />
                <Tooltip content={<ChartTooltip suffix="%" />} />
                <Bar dataKey="wape" name="WAPE" fill="#38bdf8" radius={[0, 5, 5, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="empty-state">
            No segment results are available for this combination of filters.
          </div>
        )}

        <div className="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Segment</th>
                <th>Model</th>
                <th>Records</th>
                <th>WAPE</th>
                <th>MAE</th>
                <th>RMSE</th>
                <th>Actual units</th>
                <th>Forecast units</th>
                <th>Rank</th>
              </tr>
            </thead>
            <tbody>
              {filteredSegments.map((row, index) => (
                <tr key={`${row.model}-${row.segment}-${row.horizon_days}-${index}`}>
                  <td>{row.segment}</td>
                  <td>{row.model}</td>
                  <td>{number(row.records, 0)}</td>
                  <td>{number(row.wape)}%</td>
                  <td>{number(row.mae)}</td>
                  <td>{number(row.rmse)}</td>
                  <td>{number(row.actual_sales, 0)}</td>
                  <td>{number(row.forecast_sales, 0)}</td>
                  <td>{row.wape_rank ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <p className="forecast-note">
        Evaluation note: results are from a fixed-origin experiment, not a
        live production forecast. WAPE above 100% means absolute forecast
        error exceeds actual sales. Segment comparisons are shown only where
        the API provides results; missing combinations are not estimated.
      </p>
    </div>
  )
}

export default ForecastingDashboard
