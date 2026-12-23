
import { useEffect, useMemo, useState } from 'react'
import {
  AlertCircle,
  BrainCircuit,
  CheckCircle2,
  RefreshCw,
  TrendingUp,
  Target,
  Layers3,
  Info,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import api from '../services/api'
import './ExplainabilityDashboard.css'

const COLORS = {
  positive: '#22c55e',
  negative: '#f87171',
  primary: '#22d3ee',
}

const number = (value, digits = 3) => {
  const parsed = Number(value)
  return Number.isFinite(parsed)
    ? parsed.toLocaleString('en-US', {
        maximumFractionDigits: digits,
      })
    : '—'
}

const signed = (value, digits = 4) => {
  const parsed = Number(value)
  if (!Number.isFinite(parsed)) return '—'
  return `${parsed > 0 ? '+' : ''}${parsed.toFixed(digits)}`
}

const firstValue = (record, keys, fallback = null) => {
  for (const key of keys) {
    if (record?.[key] !== undefined && record?.[key] !== null) {
      return record[key]
    }
  }
  return fallback
}

const getRecords = (response) => {
  const body = response?.data
  if (Array.isArray(body)) return body
  if (Array.isArray(body?.data)) return body.data
  if (Array.isArray(body?.records)) return body.records
  return []
}

const getFeatureName = (record) =>
  String(
    firstValue(
      record,
      ['feature', 'feature_name', 'feature_column', 'name'],
      'Unknown feature'
    )
  )

const getImportance = (record) =>
  Number(
    firstValue(
      record,
      [
        'mean_abs_shap',
        'mean_absolute_shap',
        'mean_abs_shap_value',
        'importance',
        'mean_abs_value',
      ],
      0
    )
  )

const getMeanShap = (record) =>
  Number(
    firstValue(
      record,
      ['mean_shap', 'mean_shap_value', 'average_shap', 'mean_impact'],
      0
    )
  )

const getLocalFeature = (record) =>
  String(
    firstValue(
      record,
      ['feature', 'feature_name', 'feature_column'],
      'Unknown feature'
    )
  )

const getLocalShap = (record) =>
  Number(
    firstValue(
      record,
      ['shap_value', 'shap', 'shap_contribution', 'contribution'],
      0
    )
  )

const getSampleId = (record) =>
  String(
    firstValue(
      record,
      ['sample_index', 'sample_id', 'product_store_id'],
      'Sample'
    )
  )

const getPrediction = (record) =>
  firstValue(
    record,
    ['predicted_units_sold', 'prediction', 'predicted_sales', 'predicted_value', 'y_pred']
  )

const getActual = (record) =>
  firstValue(record, ['actual_units_sold', 'actual', 'actual_sales', 'actual_value', 'y_true'])

const getBaseValue = (record) =>
  firstValue(
    record,
    ['base_value', 'expected_value', 'baseline_prediction', 'shap_base_value']
  )

function MetricCard({ icon: Icon, label, value, description }) {
  return (
    <div className="exp-metric-card">
      <div className="exp-metric-top">
        <span>{label}</span>
        <Icon size={19} />
      </div>
      <div className="exp-metric-value">{value}</div>
      <div className="exp-metric-description">{description}</div>
    </div>
  )
}

function StateMessage({ type = 'info', title, message, onRetry }) {
  return (
    <div className={`exp-state exp-state-${type}`}>
      {type === 'error' ? (
        <AlertCircle size={24} />
      ) : (
        <Info size={24} />
      )}
      <div className="exp-state-content">
        <strong>{title}</strong>
        <p>{message}</p>
        {onRetry && (
          <button className="exp-button" onClick={onRetry}>
            <RefreshCw size={15} />
            Retry
          </button>
        )}
      </div>
    </div>
  )
}

function ChartTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null

  return (
    <div className="exp-tooltip">
      <strong>{label}</strong>
      {payload.map((item, index) => (
        <div key={`${item.dataKey}-${index}`}>
          {item.name}: {number(item.value, 5)}
        </div>
      ))}
    </div>
  )
}

export default function ExplainabilityDashboard() {
  const [importance, setImportance] = useState([])
  const [samples, setSamples] = useState([])
  const [localRows, setLocalRows] = useState([])

  const [selectedSample, setSelectedSample] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [retryKey, setRetryKey] = useState(0)

  useEffect(() => {
    let cancelled = false

    async function loadDashboard() {
      setLoading(true)
      setError('')

      try {
        const [importanceResponse, samplesResponse, localResponse] =
          await Promise.all([
            api.get('/explainability/feature-importance'),
            api.get('/explainability/sample-explanations', {
              params: { limit: 500, offset: 0 },
            }),
            api.get('/explainability/local-explanations', {
              params: { limit: 500, offset: 0 },
            }),
          ])

        if (cancelled) return

        const importanceData = getRecords(importanceResponse)
        const sampleData = getRecords(samplesResponse)
        const localData = getRecords(localResponse)

        setImportance(importanceData)
        setSamples(sampleData)
        setLocalRows(localData)

        if (localData.length > 0) {
          setSelectedSample(getSampleId(localData[0]))
        } else {
          setSelectedSample('')
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err?.response?.data?.detail ||
              err?.message ||
              'Unable to load explainability data. Check that the backend is running and the SHAP output files are available.'
          )
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    }

    loadDashboard()

    return () => {
      cancelled = true
    }
  }, [retryKey])

  const featureImportance = useMemo(() => {
    return importance
      .map((record) => ({
        feature: getFeatureName(record),
        importance: Math.max(0, getImportance(record)),
        meanShap: getMeanShap(record),
      }))
      .filter((record) => Number.isFinite(record.importance))
      .sort((a, b) => b.importance - a.importance)
  }, [importance])

  const topFeatures = useMemo(
    () => featureImportance.slice(0, 15),
    [featureImportance]
  )

  const impactFeatures = useMemo(() => {
    return [...featureImportance]
      .sort((a, b) => Math.abs(b.meanShap) - Math.abs(a.meanShap))
      .slice(0, 12)
      .map((record) => ({
        ...record,
        fill:
          record.meanShap >= 0
            ? COLORS.positive
            : COLORS.negative,
      }))
  }, [featureImportance])

  const availableSamples = useMemo(() => {
    const unique = new Map()

    localRows.forEach((record) => {
      const id = getSampleId(record)
      if (!unique.has(id)) unique.set(id, record)
    })

    return Array.from(unique.entries()).map(([id, record]) => ({
      id,
      label: `${id} — ${firstValue(
        record,
        ['product_store_id'],
        'Prediction sample'
      )}`,
    }))
  }, [localRows])

  const selectedLocalRows = useMemo(() => {
    if (!localRows.length) return []

    return localRows
      .filter((record) => getSampleId(record) === selectedSample)
      .map((record) => ({
        feature: getLocalFeature(record),
        value: firstValue(
          record,
          ['feature_value', 'value', 'feature_value_numeric'],
          '—'
        ),
        shap: getLocalShap(record),
      }))
      .sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap))
  }, [localRows, selectedSample])

  const selectedSampleSummary = useMemo(() => {
    if (!selectedSample) return null

    const localRecord = localRows.find(
      (record) => getSampleId(record) === selectedSample
    )

    const sampleRecord =
      samples.find(
        (record) =>
          String(
            firstValue(
              record,
              ['sample_index', 'sample_id', 'product_store_id'],
              ''
            )
          ) === selectedSample
      ) || localRecord

    return sampleRecord || null
  }, [samples, localRows, selectedSample])

  const positiveCount = selectedLocalRows.filter(
    (record) => record.shap > 0
  ).length

  const negativeCount = selectedLocalRows.filter(
    (record) => record.shap < 0
  ).length

  const averageImportance =
    featureImportance.length > 0
      ? featureImportance.reduce(
          (total, record) => total + record.importance,
          0
        ) / featureImportance.length
      : 0

  if (loading) {
    return (
      <div className="exp-dashboard">
        <div className="exp-loading">
          <div className="exp-spinner" />
          <strong>Loading model explainability...</strong>
          <span>Retrieving SHAP analysis and prediction explanations.</span>
        </div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="exp-dashboard">
        <div className="exp-page-heading">
          <div>
            <span className="exp-eyebrow">MODEL INTELLIGENCE</span>
            <h1>Model Explainability</h1>
            <p>Understand the factors influencing model predictions.</p>
          </div>
        </div>
        <StateMessage
          type="error"
          title="Explainability data could not be loaded"
          message={error}
          onRetry={() => setRetryKey((value) => value + 1)}
        />
      </div>
    )
  }

  if (!importance.length && !samples.length && !localRows.length) {
    return (
      <div className="exp-dashboard">
        <div className="exp-page-heading">
          <div>
            <span className="exp-eyebrow">MODEL INTELLIGENCE</span>
            <h1>Model Explainability</h1>
            <p>Understand the factors influencing model predictions.</p>
          </div>
        </div>
        <StateMessage
          title="No SHAP results available"
          message="The API responded successfully, but no explainability records were returned. Generate the SHAP output files and try again."
          onRetry={() => setRetryKey((value) => value + 1)}
        />
      </div>
    )
  }

  return (
    <div className="exp-dashboard">
      <div className="exp-page-heading">
        <div>
          <span className="exp-eyebrow">MODEL INTELLIGENCE</span>
          <h1>Model Explainability</h1>
          <p>
            Explore global feature importance and understand individual
            XGBoost demand predictions using SHAP values.
          </p>
        </div>

        <button
          className="exp-button exp-refresh-button"
          onClick={() => setRetryKey((value) => value + 1)}
        >
          <RefreshCw size={16} />
          Refresh data
        </button>
      </div>

      <div className="exp-info-banner">
        <BrainCircuit size={20} />
        <div>
          <strong>SHAP-based model interpretation</strong>
          <p>
            Global SHAP values summarize feature influence across analyzed
            predictions. Local SHAP values explain contributions for an
            individual prediction. These explanations describe model
            behavior, not causal relationships.
          </p>
        </div>
      </div>

      <div className="exp-metrics-grid">
        <MetricCard
          icon={Layers3}
          label="Analyzed features"
          value={number(featureImportance.length, 0)}
          description="Features in the global importance output"
        />
        <MetricCard
          icon={Target}
          label="Sample explanations"
          value={number(samples.length, 0)}
          description="Prediction records returned by the API"
        />
        <MetricCard
          icon={TrendingUp}
          label="Local SHAP records"
          value={number(localRows.length, 0)}
          description="Individual feature contribution records"
        />
        <MetricCard
          icon={CheckCircle2}
          label="Average importance"
          value={number(averageImportance, 5)}
          description="Mean of the available global importance values"
        />
      </div>

      <section className="exp-section">
        <div className="exp-section-heading">
          <div>
            <span className="exp-section-kicker">GLOBAL EXPLANATION</span>
            <h2>Feature importance</h2>
            <p>
              Features with larger mean absolute SHAP values have greater
              average influence on model output.
            </p>
          </div>
        </div>

        {topFeatures.length ? (
          <div className="exp-chart-card">
            <ResponsiveContainer width="100%" height={430}>
              <BarChart
                data={topFeatures}
                layout="vertical"
                margin={{ top: 8, right: 25, left: 30, bottom: 8 }}
              >
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="#26364a"
                  horizontal={false}
                />
                <XAxis
                  type="number"
                  tick={{ fill: '#9aabc0', fontSize: 11 }}
                  axisLine={{ stroke: '#34445a' }}
                  tickLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={145}
                  tick={{ fill: '#cbd5e1', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip content={<ChartTooltip />} />
                <Bar
                  dataKey="importance"
                  name="Mean absolute SHAP"
                  fill={COLORS.primary}
                  radius={[0, 5, 5, 0]}
                  barSize={17}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <StateMessage
            title="Feature importance is unavailable"
            message="No usable feature importance values were found in the API response."
          />
        )}
      </section>

      <section className="exp-section">
        <div className="exp-section-heading">
          <div>
            <span className="exp-section-kicker">DIRECTIONAL IMPACT</span>
            <h2>Mean SHAP impact by feature</h2>
            <p>
              Positive mean SHAP values increase the model output on
              average; negative values decrease it on average.
            </p>
          </div>
        </div>

        {impactFeatures.length ? (
          <div className="exp-chart-card">
            <ResponsiveContainer width="100%" height={390}>
              <BarChart
                data={impactFeatures}
                layout="vertical"
                margin={{ top: 8, right: 25, left: 30, bottom: 8 }}
              >
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="#26364a"
                  horizontal={false}
                />
                <XAxis
                  type="number"
                  tick={{ fill: '#9aabc0', fontSize: 11 }}
                  axisLine={{ stroke: '#34445a' }}
                  tickLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={145}
                  tick={{ fill: '#cbd5e1', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip content={<ChartTooltip />} />
                <Legend />
                <Bar
                  dataKey="meanShap"
                  name="Mean SHAP value"
                  radius={[0, 4, 4, 0]}
                  barSize={16}
                >
                  {impactFeatures.map((record, index) => (
                    <Cell key={index} fill={record.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
            <div className="exp-chart-legend">
              <span>
                <i className="exp-dot exp-positive" />
                Positive average impact
              </span>
              <span>
                <i className="exp-dot exp-negative" />
                Negative average impact
              </span>
            </div>
          </div>
        ) : (
          <StateMessage
            title="Directional impact is unavailable"
            message="Mean SHAP values were not found in the global feature importance output."
          />
        )}
      </section>

      <section className="exp-section">
        <div className="exp-section-heading">
          <div>
            <span className="exp-section-kicker">LOCAL EXPLANATION</span>
            <h2>Individual prediction explorer</h2>
            <p>
              Select an available sample to inspect its feature-level SHAP
              contributions.
            </p>
          </div>
        </div>

        <div className="exp-sample-card">
          <label htmlFor="exp-sample-select">Prediction sample</label>
          <select
            id="exp-sample-select"
            value={selectedSample}
            onChange={(event) => setSelectedSample(event.target.value)}
          >
            {availableSamples.map((sample) => (
              <option key={sample.id} value={sample.id}>
                {sample.label}
              </option>
            ))}
          </select>

          {selectedSampleSummary && (
            <div className="exp-prediction-summary">
              <div>
                <span>Product / Store</span>
                <strong>
                  {firstValue(
                    selectedSampleSummary,
                    ['product_store_id'],
                    selectedSample
                  )}
                </strong>
              </div>
              <div>
                <span>Predicted value</span>
                <strong>
                  {number(getPrediction(selectedSampleSummary), 4)}
                </strong>
              </div>
              <div>
                <span>Actual value</span>
                <strong>
                  {number(getActual(selectedSampleSummary), 4)}
                </strong>
              </div>
              <div>
                <span>Base value</span>
                <strong>
                  {number(getBaseValue(selectedSampleSummary), 4)}
                </strong>
              </div>
            </div>
          )}

          <div className="exp-impact-counts">
            <span className="exp-positive-text">
              {positiveCount} positive contributions
            </span>
            <span className="exp-negative-text">
              {negativeCount} negative contributions
            </span>
          </div>
        </div>

        {selectedLocalRows.length ? (
          <div className="exp-chart-card">
            <h3>Feature contributions for selected sample</h3>
            <ResponsiveContainer width="100%" height={390}>
              <BarChart
                data={selectedLocalRows.slice(0, 20)}
                layout="vertical"
                margin={{ top: 8, right: 25, left: 30, bottom: 8 }}
              >
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="#26364a"
                  horizontal={false}
                />
                <XAxis
                  type="number"
                  tick={{ fill: '#9aabc0', fontSize: 11 }}
                  axisLine={{ stroke: '#34445a' }}
                  tickLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={145}
                  tick={{ fill: '#cbd5e1', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip content={<ChartTooltip />} />
                <Bar
                  dataKey="shap"
                  name="SHAP contribution"
                  radius={[0, 4, 4, 0]}
                  barSize={16}
                >
                  {selectedLocalRows.slice(0, 20).map((record, index) => (
                    <Cell
                      key={index}
                      fill={
                        record.shap >= 0
                          ? COLORS.positive
                          : COLORS.negative
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>

            <div className="exp-table-wrapper">
              <table className="exp-table">
                <thead>
                  <tr>
                    <th>Feature</th>
                    <th>Feature value</th>
                    <th>SHAP contribution</th>
                    <th>Direction</th>
                  </tr>
                </thead>
                <tbody>
                  {selectedLocalRows.slice(0, 20).map((record, index) => (
                    <tr key={`${record.feature}-${index}`}>
                      <td>{record.feature}</td>
                      <td>{number(record.value, 5)}</td>
                      <td
                        className={
                          record.shap >= 0
                            ? 'exp-positive-text'
                            : 'exp-negative-text'
                        }
                      >
                        {signed(record.shap)}
                      </td>
                      <td>
                        <span
                          className={`exp-direction ${
                            record.shap >= 0
                              ? 'exp-direction-positive'
                              : 'exp-direction-negative'
                          }`}
                        >
                          {record.shap >= 0 ? 'Increases' : 'Decreases'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <StateMessage
            title="No local explanation for this sample"
            message="No feature contribution rows were returned for the selected sample."
          />
        )}
      </section>

      <section className="exp-section exp-methodology">
        <div className="exp-section-heading">
          <div>
            <span className="exp-section-kicker">INTERPRETATION GUIDE</span>
            <h2>How to read these explanations</h2>
          </div>
        </div>

        <div className="exp-method-grid">
          <div>
            <strong>Global feature importance</strong>
            <p>
              Mean absolute SHAP summarizes the magnitude of a feature's
              contribution across the analyzed predictions. It does not
              indicate whether the feature increases or decreases demand.
            </p>
          </div>
          <div>
            <strong>Local SHAP contribution</strong>
            <p>
              A positive SHAP value pushes the prediction above the model's
              baseline output. A negative value pushes it below the baseline.
            </p>
          </div>
          <div>
            <strong>Model limitations</strong>
            <p>
              SHAP explains the fitted model's behavior, not real-world
              causality. Explanations depend on the selected model, data,
              and SHAP background assumptions.
            </p>
          </div>
        </div>

        <div className="exp-provenance">
          <Info size={17} />
          <span>
            Historical Walmart M5 demand data. These are model explanations
            for analyzed historical predictions, not live retail
            transactions or live forecasts.
          </span>
        </div>
      </section>
    </div>
  )
}
