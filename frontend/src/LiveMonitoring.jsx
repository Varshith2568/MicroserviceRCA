import { useCallback, useEffect, useState } from 'react'
import {
  ResponsiveContainer, AreaChart, Area, XAxis, YAxis,
  Tooltip, CartesianGrid,
} from 'recharts'
import {
  getDashboardMetrics, queryPrometheusRange,
} from './services/prometheusService'

const SERVICE_NAMES = {
  order: 'Order Service',
  payment: 'Payment Service',
  inventory: 'Inventory Service',
}

function metricValue(results, job) {
  const item = results?.find((entry) => entry.metric.job === job)
  return item ? Number(item.value[1]) : null
}

function formatLatency(value) {
  if (value == null || !Number.isFinite(value)) return 'N/A'
  return value >= 1 ? `${value.toFixed(2)} s` : `${(value * 1000).toFixed(1)} ms`
}

function formatRate(value) {
  return value == null || !Number.isFinite(value)
    ? 'N/A'
    : `${value.toFixed(2)} req/s`
}

function formatPercent(value) {
  return value == null || !Number.isFinite(value)
    ? 'N/A'
    : `${value.toFixed(2)}%`
}

function formatBytes(value) {
  if (value == null || !Number.isFinite(value)) return 'N/A'
  return value >= 1024 ** 3
    ? `${(value / 1024 ** 3).toFixed(2)} GB`
    : `${(value / 1024 ** 2).toFixed(1)} MB`
}

export default function LiveMonitoring() {
  const [data, setData] = useState(null)
  const [trend, setTrend] = useState([])
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [lastUpdated, setLastUpdated] = useState(null)

  const refresh = useCallback(async () => {
    try {
      const now = Math.floor(Date.now() / 1000)
      const [dashboard, history] = await Promise.all([
        getDashboardMetrics(),
        queryPrometheusRange(
          'sum by (job) (rate(http_requests_total{handler!="/metrics",handler!="/health"}[5m]))',
          now - 1800,
          now,
          '30s',
        ),
      ])

      setData(dashboard)
      setTrend(history)
      setLastUpdated(new Date())
      setError('')
    } catch (err) {
      setError(err.message || 'Unable to retrieve Prometheus metrics')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    const initialFetch = setTimeout(refresh, 0)
    const timer = setInterval(refresh, 15000)

    return () => {
      clearTimeout(initialFetch)
      clearInterval(timer)
    }
  }, [refresh])

  const metrics = data?.metrics
  const targets = data?.targets || []

  const chartData = (() => {
    if (!trend.length) return []
    const points = new Map()

    trend.forEach((series) => {
      const job = series.metric.job
      series.values.forEach(([timestamp, value]) => {
        const key = Number(timestamp)
        if (!points.has(key)) {
          points.set(key, {
            time: new Date(key * 1000).toLocaleTimeString(),
          })
        }
        points.get(key)[job] = Number(value)
      })
    })

    return [...points.values()]
  })()

  return (
    <section className="live-monitor">
      <div className="live-monitor-heading">
        <div>
          <div className="live-monitor-eyebrow">
            <span className="live-monitor-dot" />
            LIVE PROMETHEUS TELEMETRY
          </div>
          <h2>Real-time Service Monitoring</h2>
          <p>Prometheus measurements · 15-second dashboard refresh</p>
        </div>
        <button className="refresh-button" onClick={refresh} disabled={loading}>
          {loading ? 'Loading...' : 'Refresh metrics'}
        </button>
      </div>

      {error && (
        <div className="live-monitor-error">
          Prometheus query error: {error}
        </div>
      )}

      <div className="live-service-grid">
        {Object.entries(SERVICE_NAMES).map(([job, name]) => {
          const target = targets.find((item) => item.labels?.job === job)
          const online = target?.health === 'up'

          return (
            <article className="live-service-card" key={job}>
              <div className="live-service-top">
                <strong>{name}</strong>
                <span className={online ? 'live-status up' : 'live-status down'}>
                  {target ? target.health.toUpperCase() : 'UNKNOWN'}
                </span>
              </div>
              <div className="live-service-metrics">
                <div>
                  <span>P95 latency</span>
                  <strong>{formatLatency(metricValue(metrics?.p95Latency, job))}</strong>
                </div>
                <div>
                  <span>Throughput</span>
                  <strong>{formatRate(metricValue(metrics?.throughput, job))}</strong>
                </div>
                <div>
                  <span>HTTP 5xx rate</span>
                  <strong>{formatPercent(metricValue(metrics?.errorRate, job))}</strong>
                </div>
                <div>
                  <span>CPU cores used</span>
                  <strong>{metricValue(metrics?.cpuUsage, job)?.toFixed(3) ?? 'N/A'}</strong>
                </div>
                <div>
                  <span>Resident memory</span>
                  <strong>{formatBytes(metricValue(metrics?.memoryUsage, job))}</strong>
                </div>
              </div>
            </article>
          )
        })}
      </div>

      <div className="live-monitor-panel">
        <div className="live-monitor-panel-heading">
          <div>
            <h3>Request Throughput</h3>
            <p>Requests per second · Last 30 minutes</p>
          </div>
          <span className="live-monitor-tag">LIVE DATA</span>
        </div>
        <div className="live-monitor-chart">
          {chartData.length ? (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData}>
                <CartesianGrid stroke="#252b3a" strokeDasharray="3 4" vertical={false} />
                <XAxis dataKey="time" stroke="#697386" tickLine={false} axisLine={false} />
                <YAxis stroke="#697386" tickLine={false} axisLine={false} />
                <Tooltip contentStyle={{
                  background: '#171d2b',
                  border: '1px solid #30394b',
                  borderRadius: 8,
                }} />
                <Area type="monotone" dataKey="order" name="Order" stroke="#8795ff" fill="#8795ff" fillOpacity={0.12} connectNulls />
                <Area type="monotone" dataKey="payment" name="Payment" stroke="#e9a34b" fill="#e9a34b" fillOpacity={0.10} connectNulls />
                <Area type="monotone" dataKey="inventory" name="Inventory" stroke="#45c69a" fill="#45c69a" fillOpacity={0.10} connectNulls />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <p className="live-monitor-empty">
              {loading ? 'Loading telemetry...' : 'No historical samples available yet.'}
            </p>
          )}
        </div>
      </div>

      <div className="live-monitor-footer">
        <span>
          Prometheus targets: {targets.filter((target) => target.health === 'up').length} / 3 UP
        </span>
        <span>
          Last updated: {lastUpdated ? lastUpdated.toLocaleTimeString() : 'Not yet updated'}
        </span>
      </div>
    </section>
  )
}
