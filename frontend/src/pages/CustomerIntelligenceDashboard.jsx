
import { useEffect, useMemo, useState } from 'react'
import {
  Users, ShoppingBasket, Package, Repeat2, Layers3,
  RefreshCw, Target, TrendingUp, Database,
} from 'lucide-react'

import {
  ResponsiveContainer, BarChart, Bar, PieChart, Pie,
  Cell, CartesianGrid, XAxis, YAxis, Tooltip, Legend,
} from 'recharts'

import api from '../services/api'
import './CustomerIntelligenceDashboard.css'

const COLORS = ['#38bdf8', '#818cf8', '#34d399', '#f59e0b', '#f472b6']

const number = (value, digits = 0) => {
  if (value === null || value === undefined || value === '') return 'â€”'

  const parsed = Number(value)

  if (!Number.isFinite(parsed)) return 'â€”'

  return parsed.toLocaleString('en-IN', {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  })
}

const compact = (value) => {
  if (value === null || value === undefined || value === '') return 'â€”'

  const parsed = Number(value)

  if (!Number.isFinite(parsed)) return 'â€”'

  return new Intl.NumberFormat('en-IN', {
    notation: 'compact',
    maximumFractionDigits: 2,
  }).format(parsed)
}

const percentage = (value) => {
  if (value === null || value === undefined || value === '') return 'â€”'

  const parsed = Number(value)

  if (!Number.isFinite(parsed)) return 'â€”'

  return `${(parsed * 100).toFixed(2)}%`
}

// Extracts the API response data.
const getData = (response) =>
  response?.data?.data ?? response?.data ?? null

// Normalizes single-record API responses into objects.
const normalizeSingleRecord = (value) => {
  if (Array.isArray(value)) {
    return value[0] ?? {}
  }

  return value ?? {}
}

// Ensures collection responses are always arrays.
const normalizeArray = (value) => {
  if (Array.isArray(value)) return value
  return []
}

function StatCard({ label, value, description, icon: Icon }) {
  return (
    <div className="ci-stat-card">
      <div className="ci-stat-top">
        <span>{label}</span>
        <div className="ci-stat-icon">
          <Icon size={19} />
        </div>
      </div>

      <div className="ci-stat-value">{value}</div>
      <div className="ci-stat-description">{description}</div>
    </div>
  )
}

function SectionHeading({ eyebrow, title, description, tag }) {
  return (
    <div className="ci-section-heading">
      <div>
        <div className="ci-eyebrow">{eyebrow}</div>
        <h3>{title}</h3>
        {description && <p>{description}</p>}
      </div>

      {tag && <span className="ci-tag">{tag}</span>}
    </div>
  )
}

function ChartTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null

  return (
    <div className="ci-chart-tooltip">
      <strong>{label}</strong>

      {payload.map((item) => (
        <div key={item.dataKey || item.name}>
          <span>{item.name}:</span> {number(item.value, 3)}
        </div>
      ))}
    </div>
  )
}

function CustomerIntelligenceDashboard() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [refreshKey, setRefreshKey] = useState(0)

  useEffect(() => {
    let cancelled = false

    async function loadCustomerData() {
      setLoading(true)
      setError('')

      try {
        const responses = await Promise.all([
          api.get('/customer-intelligence/segmentation/profiles'),
          api.get('/customer-intelligence/segmentation/assignments?limit=100'),
          api.get('/customer-intelligence/purchase-behavior'),
          api.get('/customer-intelligence/products/summary'),
          api.get('/customer-intelligence/products/department-performance'),
          api.get('/customer-intelligence/products/affinity'),
          api.get('/customer-intelligence/market-basket/rules?limit=100'),
        ])

        if (cancelled) return

        const [
          segmentationResponse,
          assignmentsResponse,
          behaviorResponse,
          productSummaryResponse,
          departmentsResponse,
          affinityResponse,
          basketResponse,
        ] = responses.map(getData)

        // Collection endpoints return arrays.
        const segmentation = normalizeArray(segmentationResponse)
        const assignments = normalizeArray(assignmentsResponse)
        const departments = normalizeArray(departmentsResponse)
        const basket = normalizeArray(basketResponse)

        // These three endpoints return arrays containing one object.
        const behavior = normalizeSingleRecord(behaviorResponse)
        const productSummary = normalizeSingleRecord(productSummaryResponse)
        const affinity = normalizeSingleRecord(affinityResponse)

        setData({
          segmentation,
          assignments,
          behavior,
          productSummary,
          departments,
          affinity,
          basket,
        })

      } catch (err) {
        if (!cancelled) {
          setError(
            err.response?.data?.detail ||
            err.message ||
            'Unable to load Customer Intelligence analytics.'
          )
        }
      } finally {
        if (!cancelled) {
          setLoading(false)
        }
      }
    }

    loadCustomerData()

    return () => {
      cancelled = true
    }
  }, [refreshKey])

  const profiles = useMemo(() => data?.segmentation || [], [data?.segmentation])
  const departments = useMemo(() => data?.departments || [], [data?.departments])
  const assignments = data?.assignments || []
  const basketRules = data?.basket || []

  const behavior = data?.behavior || {}
  const productSummary = data?.productSummary || {}
  const affinity = data?.affinity || {}

  const segmentChartData = useMemo(
    () =>
      profiles.map((item) => ({
        name: `Segment ${item.segment_id}`,
        customers: Number(item.customer_count) || 0,
        segment_id: item.segment_id,
      })),
    [profiles]
  )

  const departmentChartData = useMemo(
    () =>
      [...departments]
        .sort(
          (a, b) =>
            Number(b.total_purchases || 0) -
            Number(a.total_purchases || 0)
        )
        .slice(0, 10)
        .map((item) => ({
          department: item.department,
          purchases: Number(item.total_purchases) || 0,
        })),
    [departments]
  )

  const totalSegmentCustomers = profiles.reduce(
    (sum, item) => sum + (Number(item.customer_count) || 0),
    0
  )

  const topDepartment = departmentChartData[0]

  if (loading) {
    return (
      <div className="ci-state">
        <div className="ci-loader" />
        <p>Loading Customer Intelligence analytics...</p>
      </div>
    )
  }

  if (error) {
    return (
      <div className="ci-error">
        <h3>Unable to load Customer Intelligence</h3>
        <p>{error}</p>

        <button onClick={() => setRefreshKey((v) => v + 1)}>
          <RefreshCw size={15} /> Retry
        </button>
      </div>
    )
  }

  if (!data) return null

  return (
    <div className="ci-dashboard">

      {/* Welcome */}
      <div className="ci-welcome">
        <div>
          <div className="ci-eyebrow">
            CUSTOMER ANALYTICS & INTELLIGENCE
          </div>

          <h2>Customer Intelligence</h2>

          <p>
            Understand customer segments, purchasing patterns,
            product preferences and frequently associated products.
          </p>
        </div>

        <button
          className="ci-refresh-button"
          onClick={() => setRefreshKey((v) => v + 1)}
        >
          <RefreshCw size={15} /> Refresh analytics
        </button>
      </div>

      {/* Dataset label */}
      <div className="ci-data-label">
        <span className="ci-live-dot" />
        INSTACART DATASET
        <span className="ci-data-divider">|</span>
        {number(behavior.total_customers)} customers analyzed
      </div>

      {/* KPI cards */}
      <div className="ci-stats-grid">
        <StatCard
          label="Total Customers"
          value={compact(behavior.total_customers)}
          description="Unique customers analyzed"
          icon={Users}
        />

        <StatCard
          label="Average Orders"
          value={number(behavior.avg_orders_per_customer, 2)}
          description="Orders per customer"
          icon={ShoppingBasket}
        />

        <StatCard
          label="Average Basket Size"
          value={number(behavior.avg_basket_size, 2)}
          description="Items per order"
          icon={Package}
        />

        <StatCard
          label="Overall Reorder Rate"
          value={percentage(productSummary.overall_reorder_rate)}
          description="Product-level reorder rate"
          icon={Repeat2}
        />

        <StatCard
          label="Unique Products"
          value={compact(productSummary.unique_products)}
          description="Products with observed purchases"
          icon={Database}
        />

        <StatCard
          label="Customer Segments"
          value={number(profiles.length)}
          description="K-means customer clusters"
          icon={Layers3}
        />
      </div>

      {/* Customer Segmentation */}
      <section className="ci-panel">
        <SectionHeading
          eyebrow="CUSTOMER GROUPING"
          title="Customer Segmentation"
          description="Customer distribution and behavioral characteristics across the three clusters."
          tag="K-MEANS Â· K=3"
        />

        <div className="ci-two-column">

          <div className="ci-chart-box">
            <h4>Customer Distribution</h4>
            <p>Number of customers in each segment</p>

            <ResponsiveContainer width="100%" height={300}>
              <PieChart>
                <Pie
                  data={segmentChartData}
                  dataKey="customers"
                  nameKey="name"
                  cx="50%"
                  cy="48%"
                  outerRadius={105}
                  innerRadius={62}
                  paddingAngle={4}
                  label={({ name, percent }) =>
                    `${name} ${(percent * 100).toFixed(1)}%`
                  }
                >
                  {segmentChartData.map((item, index) => (
                    <Cell
                      key={item.segment_id}
                      fill={COLORS[index % COLORS.length]}
                    />
                  ))}
                </Pie>

                <Tooltip formatter={(value) => number(value)} />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>

          <div className="ci-segment-list">
            <h4>Segment Profiles</h4>
            <p>Behavioral averages for each customer group</p>

            {profiles.map((item, index) => (
              <div
                className="ci-segment-card"
                key={item.segment_id}
              >
                <div className="ci-segment-header">
                  <span
                    className="ci-segment-dot"
                    style={{
                      background: COLORS[index % COLORS.length],
                    }}
                  />

                  <strong>Segment {item.segment_id}</strong>

                  <span className="ci-segment-count">
                    {number(item.customer_count)} customers
                  </span>
                </div>

                <div className="ci-segment-metrics">
                  <div>
                    <span>Avg. orders</span>
                    <strong>{number(item.total_orders, 2)}</strong>
                  </div>

                  <div>
                    <span>Basket size</span>
                    <strong>{number(item.avg_basket_size, 2)}</strong>
                  </div>

                  <div>
                    <span>Reorder ratio</span>
                    <strong>{percentage(item.avg_reorder_ratio)}</strong>
                  </div>

                  <div>
                    <span>Days between orders</span>
                    <strong>
                      {number(item.avg_days_between_orders, 2)}
                    </strong>
                  </div>
                </div>
              </div>
            ))}
          </div>

        </div>

        <div className="ci-table-wrapper">
          <table className="ci-table">
            <thead>
              <tr>
                <th>Segment</th>
                <th>Customers</th>
                <th>Avg. orders</th>
                <th>Items purchased</th>
                <th>Basket size</th>
                <th>Reorder ratio</th>
                <th>Avg. order hour</th>
              </tr>
            </thead>

            <tbody>
              {profiles.map((item) => (
                <tr key={item.segment_id}>
                  <td>Segment {item.segment_id}</td>
                  <td>{number(item.customer_count)}</td>
                  <td>{number(item.total_orders, 2)}</td>
                  <td>{number(item.total_items_purchased, 2)}</td>
                  <td>{number(item.avg_basket_size, 2)}</td>
                  <td>{percentage(item.avg_reorder_ratio)}</td>
                  <td>{number(item.avg_order_hour, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Purchase Behavior */}
      <section className="ci-panel">
        <SectionHeading
          eyebrow="CUSTOMER ACTIVITY"
          title="Purchase Behavior"
          description="Overall customer ordering and product reorder patterns."
          tag="206K+ CUSTOMERS"
        />

        <div className="ci-behavior-grid">
          <div className="ci-behavior-card">
            <div className="ci-behavior-icon">
              <ShoppingBasket size={20} />
            </div>

            <span>Average orders per customer</span>
            <strong>
              {number(behavior.avg_orders_per_customer, 2)}
            </strong>
          </div>

          <div className="ci-behavior-card">
            <div className="ci-behavior-icon">
              <Package size={20} />
            </div>

            <span>Average basket size</span>
            <strong>{number(behavior.avg_basket_size, 2)}</strong>
          </div>

          <div className="ci-behavior-card">
            <div className="ci-behavior-icon">
              <Repeat2 size={20} />
            </div>

            <span>Customer reorder ratio</span>
            <strong>{percentage(behavior.avg_reorder_ratio)}</strong>
          </div>
        </div>

        <div className="ci-info-note">
          <Target size={18} />

          <p>
            Customer reorder ratio and overall product reorder rate are
            different measures. They are displayed separately to avoid
            mixing customer-level and product-level metrics.
          </p>
        </div>
      </section>

      {/* Product Intelligence */}
      <section className="ci-panel">
        <SectionHeading
          eyebrow="PRODUCT PERFORMANCE"
          title="Product Intelligence"
          description="Product purchase volume, reorder activity and department performance."
          tag={`${number(productSummary.unique_products)} PRODUCTS`}
        />

        <div className="ci-product-summary">
          <div>
            <span>Total product purchases</span>
            <strong>{compact(productSummary.total_product_purchases)}</strong>
          </div>

          <div>
            <span>Total reorders</span>
            <strong>{compact(productSummary.total_reorders)}</strong>
          </div>

          <div>
            <span>Product reorder rate</span>
            <strong>
              {percentage(productSummary.overall_reorder_rate)}
            </strong>
          </div>

          <div>
            <span>Departments analyzed</span>
            <strong>{number(affinity.departments_analyzed)}</strong>
          </div>
        </div>

        <div className="ci-chart-box ci-department-chart">
          <h4>Top Departments by Purchase Volume</h4>
          <p>Ten departments with the highest total product purchases</p>

          <ResponsiveContainer width="100%" height={360}>
            <BarChart
              data={departmentChartData}
              layout="vertical"
              margin={{ top: 5, right: 25, left: 85, bottom: 5 }}
            >
              <CartesianGrid
                stroke="#263247"
                strokeDasharray="3 3"
                horizontal={false}
              />

              <XAxis
                type="number"
                tick={{ fill: '#9ca9bd', fontSize: 11 }}
                tickFormatter={compact}
              />

              <YAxis
                type="category"
                dataKey="department"
                width={100}
                tick={{ fill: '#cbd5e1', fontSize: 11 }}
              />

              <Tooltip content={<ChartTooltip />} />

              <Bar
                dataKey="purchases"
                name="Purchases"
                fill="#38bdf8"
                radius={[0, 5, 5, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="ci-highlight">
          <TrendingUp size={19} />

          <div>
            <strong>
              Leading department: {topDepartment?.department || 'â€”'}
            </strong>

            <p>
              {topDepartment
                ? `${number(topDepartment.purchases)} product purchases in this department.`
                : 'Department purchase data is unavailable.'}
            </p>
          </div>
        </div>

        <div className="ci-table-wrapper">
          <table className="ci-table">
            <thead>
              <tr>
                <th>Department</th>
                <th>Total purchases</th>
                <th>Unique products</th>
                <th>Product-customer counts*</th>
                <th>Avg. reorder rate</th>
              </tr>
            </thead>

            <tbody>
              {departments.map((item) => (
                <tr key={item.department}>
                  <td className="ci-capitalize">{item.department}</td>
                  <td>{number(item.total_purchases)}</td>
                  <td>{number(item.unique_products)}</td>
                  <td>{number(item.summed_product_customer_counts)}</td>
                  <td>{percentage(item.avg_product_reorder_rate)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <p className="ci-footnote">
          * Summed product-customer counts are product-level counts summed
          within each department; they are not unique department customers.
        </p>
      </section>

      {/* Customer Product Affinity */}
      <section className="ci-panel">
        <SectionHeading
          eyebrow="CUSTOMER PREFERENCES"
          title="Customer Product Affinity"
          description="Coverage of the product preference analysis."
          tag="PRODUCT AFFINITY"
        />

        <div className="ci-affinity-grid">
          <div>
            <span>Customers analyzed</span>
            <strong>{number(affinity.customers_analyzed)}</strong>
          </div>

          <div>
            <span>Unique products</span>
            <strong>{number(affinity.unique_products)}</strong>
          </div>

          <div>
            <span>Total purchases</span>
            <strong>{compact(affinity.total_product_purchases)}</strong>
          </div>

          <div>
            <span>Departments</span>
            <strong>{number(affinity.departments_analyzed)}</strong>
          </div>
        </div>

        <div className="ci-info-note">
          <Database size={18} />

          <p>
            These figures describe the coverage of customer-product
            preference analysis. Product affinity is not the same as
            products purchased together in one order; that relationship
            is analyzed separately below.
          </p>
        </div>
      </section>

      {/* Market Basket Analysis */}
      <section className="ci-panel">
        <SectionHeading
          eyebrow="PRODUCT ASSOCIATIONS"
          title="Market Basket Analysis"
          description="Products frequently purchased together in the same order."
          tag={`${number(basketRules.length)} RULES`}
        />

        <div className="ci-basket-intro">
          <div>
            <strong>{number(basketRules.length)}</strong>
            <span>Association rules loaded</span>
          </div>

          <div>
            <strong>{number(basketRules.length)}</strong>
            <span>Rules displayed</span>
          </div>

          <div>
            <strong>
              {basketRules.length
                ? number(
                    Math.max(
                      ...basketRules.map(
                        (item) => Number(item.lift) || 0
                      )
                    ),
                    2
                  )
                : 'â€”'}
            </strong>

            <span>Highest lift in displayed rules</span>
          </div>
        </div>

        <div className="ci-table-wrapper">
          {basketRules.length ? (
            <table className="ci-table ci-basket-table">
              <thead>
                <tr>
                  <th>Product A</th>
                  <th>Product B</th>
                  <th>Pair orders</th>
                  <th>Support</th>
                  <th>Confidence A â†’ B</th>
                  <th>Confidence B â†’ A</th>
                  <th>Lift</th>
                </tr>
              </thead>

              <tbody>
                {basketRules.map((item, index) => (
                  <tr
                    key={`${item.product_a_id}-${item.product_b_id}-${index}`}
                  >
                    <td>{item.product_a}</td>
                    <td>{item.product_b}</td>
                    <td>{number(item.pair_order_count)}</td>
                    <td>{percentage(item.support)}</td>
                    <td>{percentage(item.confidence_a_to_b)}</td>
                    <td>{percentage(item.confidence_b_to_a)}</td>
                    <td>
                      <span className="ci-lift-value">
                        {number(item.lift, 2)}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div className="ci-empty">
              No market basket rules are currently available.
            </div>
          )}
        </div>

        <div className="ci-info-note">
          <Target size={18} />

          <p>
            Lift measures how much more often two products occur together
            than expected if they were independent. Very high lift values
            can occur for rare pairs, so always consider pair order counts
            and support alongside lift.
          </p>
        </div>
      </section>

      {/* Customer Segment Assignments */}
      <section className="ci-panel">
        <SectionHeading
          eyebrow="SEGMENT MEMBERSHIP"
          title="Customer Segment Assignments"
          description="Sample customer IDs and their assigned K-means segments."
          tag="SAMPLE RECORDS"
        />

        <div className="ci-assignment-summary">
          <span>
            Showing {number(assignments.length)} assignment records
          </span>

          <span>
            Total customers across profiles: {number(totalSegmentCustomers)}
          </span>
        </div>

        <div className="ci-table-wrapper">
          <table className="ci-table">
            <thead>
              <tr>
                <th>Customer ID</th>
                <th>Assigned Segment</th>
              </tr>
            </thead>

            <tbody>
              {assignments.slice(0, 20).map((item, index) => (
                <tr key={`${item.user_id}-${index}`}>
                  <td>{number(item.user_id)}</td>
                  <td>
                    <span className="ci-segment-badge">
                      Segment {item.segment_id}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Footer */}
      <div className="ci-footer-note">
        <Database size={15} />

        Analytics sourced from the Instacart dataset. No actual customer
        spending, product prices, or revenue values are inferred.
      </div>

    </div>
  )
}

export default CustomerIntelligenceDashboard
